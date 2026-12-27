"""The manager app: who is in the pool, which model runs, and on which machines."""
import asyncio
import logging
import platform
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp

from pool import ca, catalog, gguf, manager_api, planner, screen, tunnel
from pool.catalog import ModelFile
from pool.desk import Desk
from pool.door import Door, read_hardware
from pool.engine_client import EngineClient
from pool.gateway import Gateway
from pool.lines import Lines, Model, Station
from pool.screen import Problem
from pool.store import Store

log = logging.getLogger("pool")
KEEP_CHATS = 24 * 3600
KEEP_MODELS = 2
CERTIFICATE_HOURS = 7 * 24
RENEW_BELOW = 6 * 24 * 3600  # seconds left


async def _keep_going(work: Callable[[], Awaitable]) -> None:
    """Starts endless work again if something unforeseen ends it. The manager app should run for weeks."""
    while True:
        try:
            await work()
        except Exception:
            log.exception("something went wrong, trying again")
            await asyncio.sleep(5)


@dataclass
class Fetching:
    """A model on its way here."""

    name: str
    file: str
    quant: str
    size: int
    progress: float = 0.0
    error: str | None = None
    failed: bool = False


class Manager:
    def __init__(self, folder: Path, name: str, address: str, port: int, ui_port: int):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.folder, self.name, self.port, self.ui_port = folder, name, port, ui_port
        self.store = Store(folder)
        self.authority = ca.Authority.load_or_create(folder, name)
        self.join_link = ca.make_link(address, port, self.authority.fingerprint)
        self._key, self._certificate = folder / "manager.key", folder / "manager.pem"
        ca.load_or_create_key(self._key)
        self._renew()
        self.contexts = [
            ca.server_context(self.authority.ca_pem, self._certificate, self._key, require_client=False),
            ca.client_context(self.authority.ca_pem, self._certificate, self._key),
        ]
        self.links = self.contexts[1]
        self.stations: dict[str, Station] = {}
        chosen = self.store.get("model")
        self.gateway = Gateway(self.store, Desk(None if chosen else ""))
        self.lines = Lines(self.gateway.desk, self.stations, self._open_engine, self.store.log)
        self.door = Door(self)
        self.model: Model | None = None
        self.fetching: Fetching | None = None
        self._fetch: asyncio.Task | None = None
        self._files: dict[tuple[str, str], ModelFile] = {}
        self._told: dict[Station, dict] = {}

    def _renew(self) -> None:
        request = ca.make_csr(ca.load_or_create_key(self._key))
        ca.write_private(self._certificate, self.authority.issue(request, ca.MANAGER_ID, CERTIFICATE_HOURS))

    async def run(self) -> None:
        self.internet = aiohttp.ClientSession()
        self.engines = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), read_bufsize=1 << 20)
        door = await screen.listen(self.door.app, "0.0.0.0", self.port, self.contexts[0])
        ui_app, token = manager_api.app(self)
        ui = await screen.listen(ui_app, "127.0.0.1", self.ui_port)
        print(f"Manager screen: http://127.0.0.1:{self.ui_port}/#{token}", flush=True)
        print(f"Join link for the machines: {self.join_link}", flush=True)
        print(f"Other machines must be able to reach port {self.port} on this computer.", flush=True)
        bring_back = asyncio.create_task(self._bring_back())
        try:
            await asyncio.gather(self.lines.run(), _keep_going(self._tell_machines), _keep_going(self._keep_house))
        finally:
            bring_back.cancel()
            if self._fetch:
                self._fetch.cancel()
            await self.lines.stop()
            await asyncio.gather(door.cleanup(), ui.cleanup())
            await self.engines.close()
            await self.internet.close()
            self.store.close()

    async def _keep_house(self) -> None:
        while True:
            self.store.purge(KEEP_CHATS)
            # Looked at often, because this computer may have slept through the last days.
            if ca.expires_in(self._certificate.read_bytes()) < RENEW_BELOW:
                self._renew()
                for context in self.contexts:
                    context.load_cert_chain(self._certificate, self._key)
            await asyncio.sleep(60)

    # Machines

    def arrived(self, station: Station) -> None:
        self.stations[station.id] = station
        self.store.touch(station.id, station.hardware.to_dict())
        self.store.log("online", f"{station.name} is online.", station.id)
        self.lines.poke()

    def left(self, station: Station) -> None:
        self._told.pop(station, None)
        if self.stations.get(station.id) is station:
            del self.stations[station.id]
            self.store.touch(station.id, station.hardware.to_dict())
            self.store.log("offline", f"{station.name} went offline.", station.id)
        self.lines.lost(station)

    def heard(self, station: Station, news: str, details: dict) -> None:
        if news == "line_failed":
            self.lines.failed(station, int(details["line"]), str(details["reason"])[:300])
        elif news == "progress":
            running = self.lines.running.get(int(details["line"]))
            if running and station in running.stations:
                running.progress = min(1.0, max(0.0, float(details["value"])))
        elif news == "peers":
            self.lines.peers(station, dict(details["times"]))

    async def decide(self, member_id: str, status: str) -> None:
        """Accepts, refuses or removes a machine."""
        member = self.store.member(member_id)
        if not member or member.status != ("accepted" if status == "removed" else "pending"):
            raise Problem("This was already decided.", 409)
        self.store.set_status(member_id, status)
        self.store.log(status, f"{member.name} was {status}.", member_id)
        if status != "accepted":
            if station := self.stations.get(member_id):
                self.left(station)
            await self.door.drop(member_id)

    def trust(self, member_id: str, trusted: bool) -> None:
        if not self.store.member(member_id):
            raise Problem("This machine is not on record any more.", 404)
        self.store.set_trusted(member_id, trusted)
        if station := self.stations.get(member_id):
            station.trusted = trusted
        self.lines.retrust()

    async def _open_engine(self, station: Station, line: int, key: str) -> tuple[EngineClient, tunnel.Forward]:
        forward = tunnel.Forward(self.links, station.address, station.port, station.id, f"llama.{line}")
        return EngineClient(self.engines, await forward.start(), key), forward

    async def _tell_machines(self) -> None:
        """Keeps each machine's own screen up to date."""
        while True:
            model = self.model_state()
            short = model and {"name": model["name"], "state": model["state"]}
            for station in list(self.stations.values()):
                role, line = self.role_of(station.id)
                ready = line is not None and self.lines.running[line].state == "ready"
                news = {"name": self.name, "role": role, "line": line, "ready": ready, "model": short}
                if self._told.get(station) != news:
                    self._told[station] = news
                    try:
                        await asyncio.wait_for(station.link.tell("pool", **news), 2)
                    except asyncio.TimeoutError:  # it takes nothing in any more
                        asyncio.create_task(station.link.close())
            await asyncio.sleep(0.5)

    def role_of(self, member_id: str) -> tuple[str | None, int | None]:
        for r in self.lines.running.values():
            if any(s.id == member_id for s in r.stations):
                return "lead" if r.stations[-1].id == member_id else "helper", r.id
        return ("spare" if member_id in self.stations else None), None

    # Models

    async def files(self, repo: str, ctx: int, slots: int) -> list[catalog.Option]:
        """The files of a model, and how each would run on the machines that are here now."""
        try:
            files = await catalog.list_files(self.internet, repo)
            if not files:
                raise Problem("This page has no model file that fits in one piece. Look for a page with GGUF files.")
            info = await catalog.fetch_info(self.internet, files[-1])
        except ValueError as e:
            raise Problem(str(e)) from e
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as e:
            raise Problem("Hugging Face can't be reached. Is this computer online?", 502) from e
        self._files = {(f.repo, f.path): f for f in files}
        machines = [s.machine() for s in self.stations.values() if s.usable]
        sized = [(f, gguf.scale_info(info, f.size)) for f in files]
        return await asyncio.to_thread(catalog.rate, machines, sized, ctx, slots)

    async def choose(self, ctx: int, slots: int, repo: str = "", path: str = "", local: str = "") -> None:
        choice = {"ctx": ctx, "slots": slots}
        if local:
            place = Path(local).expanduser()
            if not place.is_absolute() or not place.is_file():
                raise Problem(f"There is no file at {local} on this computer.")
            choice["local"] = str(place)
        else:
            if (repo, path) not in self._files:
                await self.files(repo, ctx, slots)
            if (repo, path) not in self._files:
                raise Problem("This file is not there any more. Look at the list again.", 404)
            choice["file"] = asdict(self._files[repo, path])
        self.store.put("next_model", choice)  # so that a download goes on after a restart
        self._get(choice)

    async def _bring_back(self) -> None:
        """After a restart: the model that was in use, then the one that was on its way."""
        for key in ("model", "next_model"):
            if choice := self.store.get(key):
                self._get(choice)
                mine = self._fetch
                await asyncio.wait([mine])
                if self._fetch is not mine:  # the manager chose something else
                    return

    def stop_model(self) -> None:
        self.store.put("model", None)
        self.store.put("next_model", None)
        if self._fetch:
            self._fetch.cancel()
        self.model = self.fetching = None
        self.lines.use(None)
        self.store.log("model", "The model was stopped.")

    def _get(self, choice: dict) -> None:
        if self._fetch:
            self._fetch.cancel()
        if "local" in choice:
            place = Path(choice["local"])
            self.fetching = Fetching(place.stem, place.name, "", place.stat().st_size if place.exists() else 0)
        else:
            file = ModelFile(**choice["file"])
            self.fetching = Fetching(file.repo.split("/")[-1].removesuffix("-GGUF"), file.path, file.quant, file.size)
        self._fetch = asyncio.create_task(self._get_ready(choice, self.fetching))

    async def _get_ready(self, choice: dict, fetching: Fetching) -> None:
        """Brings a model here and checks it. The one in use keeps running meanwhile."""
        try:
            if "local" in choice:
                path = Path(choice["local"])
                sha256 = await self._sha256(path)
            else:
                file = ModelFile(**choice["file"])
                sha256, path = file.sha256, await self._download(file, fetching)
            info = await asyncio.to_thread(gguf.read_file, path)
            ctx = min(choice["ctx"], info.context or choice["ctx"])
            name = info.name if "local" in choice and info.name else fetching.name
            model = Model(name, path, sha256, path.stat().st_size, fetching.quant, info, ctx, choice["slots"])
        except (OSError, ValueError, Problem) as e:
            fetching.error, fetching.failed = str(e), True
            if self.store.get("next_model") == choice:
                self.store.put("next_model", None)
            self.store.log("model", f"{fetching.name} can't be used: {e}")
            if not self.model:
                self.gateway.desk.use("")
            return
        self.model, self.fetching = model, None
        self.store.put("model", choice)
        self.store.put("next_model", None)
        self.lines.use(model)
        self.store.log("model", f"{model.name} was chosen.")

    async def _sha256(self, path: Path) -> str:
        """The file's SHA-256, remembered as long as the file does not change."""
        about = path.stat()
        known = self.store.get("hashes", {})
        entry = [about.st_size, about.st_mtime_ns]
        if known.get(str(path), [])[:2] != entry:
            known = {**self.store.get("hashes", {}), str(path): [*entry, await asyncio.to_thread(catalog.sha256_file, path)]}
            self.store.put("hashes", known)
        return known[str(path)][2]

    async def _download(self, file: ModelFile, fetching: Fetching) -> Path:
        folder = self.folder / "models"
        folder.mkdir(exist_ok=True)
        path = folder / f"{file.sha256}.gguf"
        if path.exists() and await self._sha256(path) == file.sha256:
            catalog.mark_used(path)
            return path
        part = path.with_name(path.name + ".part")
        missing = file.size - (part.stat().st_size if part.exists() else 0)
        keep = {self.model.path if self.model else None, part}
        old = sorted((p for p in folder.iterdir() if p not in keep), key=lambda p: p.stat().st_atime, reverse=True)
        for p in old[KEEP_MODELS - 1:]:
            p.unlink()
        if (free := shutil.disk_usage(folder).free) < missing + 2_000_000_000:
            raise Problem(f"The disk has {free / 1e9:.0f} GB free and this model needs {missing / 1e9:.0f} GB.")

        def progress(done: float) -> None:
            fetching.progress, fetching.error = done, None

        pause = 1
        while True:
            try:
                return await catalog.download(self.internet, file, path, progress)
            except ConnectionError:
                fetching.error = "The connection to Hugging Face was lost. Trying again."
                await asyncio.sleep(pause)
                pause = min(60, pause * 2)

    # The manager's screen

    def model_state(self) -> dict | None:
        if f := self.fetching:
            state = "failed" if f.failed else "downloading"
            about = f.name, f.file, f.quant, f.size, state, f.progress, f.error
        elif model := self.model:
            running = [r for r in self.lines.running.values() if r.model is model]
            states, error = {r.state for r in running}, None
            if "ready" in states:
                state, progress = "ready", 1.0
            elif "loading" in states:
                state, progress = "loading", max(r.progress for r in running)
            elif self.lines.error:
                state, progress, error = "failed", 0.0, self.lines.error
            else:
                state, progress, error = "waiting", 0.0, self._why_waiting(model)
            about = model.name, model.path.name, model.quant, model.size, state, progress, error
        else:
            return None
        name, file, quant, size, state, progress, error = about
        return {
            "name": name, "file": file, "quant": quant, "size_gb": round(size / 1e9, 1), "state": state,
            "progress": round(progress, 3), "error": error,
        }

    def _why_waiting(self, model: Model) -> str | None:
        if self.lines.running or not self.stations:
            return None
        need = planner.line_bytes(model.info, model.ctx, model.slots)
        return f"The machines that are online don't have enough free memory. One copy needs {need / 1e9:.1f} GB."

    def state(self) -> dict:
        members = self.store.members()
        names = {m.id: m.name for m in members}
        now = time.time()
        return {
            "pool": {"name": self.name, "link": self.join_link, "host": platform.node(), "now": now},
            "pending": [
                {
                    "id": m.id, "name": m.name, "code": self.authority.pairing_code(m.public_key),
                    "summary": read_hardware(m.hardware).summary(), "os": m.hardware["os"], "since": m.added,
                }
                for m in members if m.status == "pending"
            ],
            "members": [self._member_state(m) for m in members if m.status == "accepted"],
            "model": self.model_state(),
            "lines": [self._line_state(r) for r in self.lines.running.values()],
            "chats": [
                {
                    "member": names.get(c.member_id, "?"), "line": c.line_id, "tokens": c.written,
                    "state": c.state, "moves": c.moves,
                }
                for c in self.gateway.chats.values()
            ],
            "events": self.store.events(50),
        }

    def _member_state(self, member) -> dict:
        station = self.stations.get(member.id)
        hw = station.hardware if station else read_hardware(member.hardware)
        role, line = self.role_of(member.id)
        total = sum(d.total for d in hw.devices)
        return {
            "id": member.id, "name": member.name, "online": station is not None, "trusted": member.trusted,
            "summary": hw.summary(), "os": hw.os, "total_gb": round(total / 1e9, 1),
            "free_gb": round((station.free_now if station else sum(d.free for d in hw.devices)) / 1e9, 1),
            "link": hw.link, "rtt_ms": round(station.rtt_ms, 2) if station and station.rtt_ms else None,
            "line": line, "role": role, "warn": station.warn if station else None,
        }

    @staticmethod
    def _line_state(r) -> dict:
        return {
            "id": r.id, "state": r.state, "progress": round(r.progress, 3),
            "stages": [
                {"member": s.id, "name": s.name, "layers": sum(p.layers), "role": "helper" if i + 1 < len(r.stations) else "lead"}
                for i, (s, p) in enumerate(zip(r.stations, r.plan.placements))
            ],
            "ms_estimate": round(r.plan.ms, 1), "ms_measured": r.desk and r.desk.measured_ms,
            "first_word_ms": r.desk and r.desk.first_word_ms,
            "chats": sum(seat.member_id is not None for seat in r.desk.seats) if r.desk else 0,
        }
