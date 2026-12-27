"""The app on each machine: joins the pool, does its share, and lets people here use the model."""
import asyncio
import contextlib
import json
import logging
import platform
import re
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import aiohttp
import psutil
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import ThreadedResolver

from pool import __version__, ca, catalog, engine, hardware, member_api, screen, tunnel
from pool.awake import Awake
from pool.screen import Problem
from pool.wire import Link
from pool.worker import Worker

log = logging.getLogger("pool")
STATUS_EVERY = 2
RENEW_BELOW = 18 * 3600  # certificates last a day
TIGHT = 200_000_000  # bytes of GPU memory left: someone else needs it
CALM = 60  # seconds without trouble before a machine offers itself again
KEEP_MODELS = 2


class _ManagerAddress(AbstractResolver):
    """Sends the manager's certificate name to its real address, so TLS checks who answers."""

    def __init__(self, host: str):
        self._host, self._inner = host, ThreadedResolver()

    async def resolve(self, host, port=0, family=0):
        return [{**place, "hostname": host} for place in await self._inner.resolve(self._host, port, family)]

    async def close(self):
        await self._inner.close()


@dataclass
class Options:
    folder: Path
    port: int = 7444
    ui_port: int = 7500
    hardware_file: Path | None = None


class Agent:
    def __init__(self, options: Options):
        self.options, self.folder = options, options.folder
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.key = ca.load_or_create_key(self.folder / "machine.key")
        self.settings = self._load_settings()
        self.status = self.settings.get("status", "pending")  # pending, accepted, refused, removed
        self.manager_online = True
        self.sharing = self.settings.get("sharing", True)
        self.pool: dict = {}  # what the manager last told us
        self.warn: str | None = None
        self.hardware: hardware.Hardware | None = None
        self.worker: Worker | None = None
        self.link: Link | None = None
        self.session: aiohttp.ClientSession | None = None
        self.links = None  # TLS settings for links to other machines, once accepted
        self._doors = None
        self._loaded_free: int | None = None  # free GPU memory once the model was in place
        self._trouble_until = 0.0
        self._idle_since = 0.0
        self._awake = Awake()

    # Settings

    def _load_settings(self) -> dict:
        path = self.folder / "machine.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else {}

    def _save(self, **changes) -> None:
        self.settings.update(changes)
        ca.write_private(self.folder / "machine.json", json.dumps(self.settings).encode())

    @property
    def manager_url(self) -> str:
        return f"https://{ca.host_of(ca.MANAGER_ID)}:{self.settings['port']}"

    @property
    def code(self) -> str:
        """Six digits that the manager's screen shows for this machine too."""
        return self.settings.get("code", "")

    # Joining

    async def join(self, link_text: str, name: str) -> None:
        """Remembers a pool from its join link, after checking that the right manager answers."""
        link = ca.parse_link(link_text)
        ca_pem = await self._fetch_authority(link)
        ca.write_private(self.folder / "pool.pem", ca_pem)
        (self.folder / "machine.pem").unlink(missing_ok=True)
        self._save(host=link.host, port=link.port, fingerprint=link.fingerprint, name=name, asked=False, status="pending")
        self.status = "pending"

    async def _fetch_authority(self, link: ca.Link) -> bytes:
        """The pool's certificate, trusted only because its fingerprint is in the join link."""
        host = f"[{link.host}]" if ":" in link.host else link.host
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
                async with session.get(f"https://{host}:{link.port}/ca", ssl=False) as answer:
                    ca_pem = await answer.content.read(20_000)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise Problem(f"No pool manager answered at {link.host}:{link.port}. Is this computer on the same network?") from e
        ca.check_ca(ca_pem, link.fingerprint)
        return ca_pem

    async def run(self) -> None:
        if "fingerprint" not in self.settings:
            raise Problem("This machine has not joined a pool yet. Run: python -m pool join <link>")
        ui = await screen.listen(member_api.app(self), "127.0.0.1", self.options.ui_port)
        print(f"This machine's screen: http://127.0.0.1:{self.options.ui_port}", flush=True)
        # Asking to join and for certificates goes without showing one: ours may have run out while we were off.
        self._asking = self._new_session(ca.client_context((self.folder / "pool.pem").read_bytes(), check_host=True))
        try:
            await self._look_around()
            while True:
                try:
                    if await self._be_accepted():
                        await self._take_part()
                        await asyncio.sleep(1)
                    else:
                        await asyncio.sleep(3)
                except Problem:
                    raise
                except Exception:  # this app should run for weeks, so nothing unforeseen may end it
                    log.exception("something went wrong, trying again")
                    await asyncio.sleep(5)
        finally:
            self._awake.set(False)
            if self.worker:
                await self.worker.stop()
            if self._doors:
                await self._doors.close()
            await self._asking.close()
            if self.session:
                await self.session.close()
            await ui.cleanup()

    async def _look_around(self) -> None:
        """Fetches the engine and finds out what this machine has. The manager wants to see that before accepting."""
        pretend = self.options.hardware_file
        driver = await asyncio.to_thread(hardware.nvidia_driver)
        build = engine.pick_build(platform.system(), platform.machine(), driver, has_gpu=not pretend)
        shown = 0

        def progress(done: float) -> None:
            nonlocal shown
            if done * 10 >= shown + 1:
                shown = int(done * 10)
                print(f"Getting the engine: {done:.0%}", flush=True)

        try:
            async with aiohttp.ClientSession() as internet:
                self.bin_dir = await engine.install(internet, build, self.folder / "engine", progress)
        except (aiohttp.ClientError, engine.EngineError) as e:
            raise Problem(f"The engine could not be fetched from GitHub. Is this computer online? ({e})") from e
        self.hardware = hardware.load_override(pretend) if pretend else await hardware.detect(self.bin_dir)

    def _new_session(self, context: ssl.SSLContext) -> aiohttp.ClientSession:
        connector = aiohttp.TCPConnector(ssl=context, resolver=_ManagerAddress(self.settings["host"]), limit=0)
        return aiohttp.ClientSession(connector=connector, read_bufsize=1 << 20)

    async def _ask_manager(self, path: str, body: dict) -> dict | None:
        """The manager's answer, or None if it can't be reached or turns us down."""
        try:
            async with self._asking.post(
                self.manager_url + path, json=body, timeout=aiohttp.ClientTimeout(total=20), allow_redirects=False
            ) as answer:
                data = await answer.json()
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError, ValueError) as e:
            log.info("the manager does not answer: %s", e)
            self.manager_online = False
            return None
        self.manager_online = True
        if answer.status >= 400:
            log.warning("the manager answered: %s", data.get("error"))
            return None
        return data

    async def _be_accepted(self) -> bool:
        """Asks to join if we have not yet, waits for the answer, and gets a fresh certificate."""
        if not self.settings.get("asked"):
            answer = await self._ask_manager("/join", {
                "request": self._request(), "name": self.settings["name"], "hardware": self.hardware.to_dict(),
            })
            if not answer:
                return False
            self._save(asked=True, code=answer["code"])
            if answer["status"] == "pending":
                print(f"Waiting for the manager to accept this machine. Code: {self.code}", flush=True)
        while answer := await self._ask_manager("/renew", {"request": self._request()}):
            self.pool = {**self.pool, "name": answer["pool"]}
            if answer["status"] == "unknown":  # the manager started afresh
                self._save(asked=False)
                return False
            if answer["status"] != self.status:
                self.status = answer["status"]
                self._save(status=self.status)
                print(f"This machine is {self.status}.", flush=True)
            if self.status == "accepted":
                await self._use_certificate(answer["certificate"].encode())
                return True
            if self.status != "pending":
                return False
            await asyncio.sleep(1)
        return False

    def _request(self) -> str:
        return ca.make_csr(self.key).decode()

    async def _use_certificate(self, certificate: bytes) -> None:
        path, key = self.folder / "machine.pem", self.folder / "machine.key"
        ca.write_private(path, certificate)
        self._certificate = certificate
        if self.links:
            for context in (self.links, self._door_context, self._to_manager):
                context.load_cert_chain(path, key)
            return
        authority = (self.folder / "pool.pem").read_bytes()
        self.links = ca.client_context(authority, path, key)
        self._door_context = ca.server_context(authority, path, key, require_client=True)
        self._to_manager = ca.client_context(authority, path, key, check_host=True)
        self.session = self._new_session(self._to_manager)

    # Taking part

    async def _take_part(self) -> None:
        """Stays connected to the manager and does what it asks, until the connection ends."""
        if not self.worker:
            self.worker = Worker(self.folder, self.bin_dir, self.hardware, self.links, self._tell, self._fetch_model)
            self._doors = tunnel.PeerServer(self._door_context, self.worker.resolve)
            try:
                self.door_port = await self._doors.start(port=self.options.port)
            except OSError as e:
                raise Problem(f"Port {self.options.port} is not free. Choose another with --port.") from e
        handlers = {n: getattr(self.worker, n) for n in ("start_helper", "start_lead", "stop_line")}
        try:
            ws = await self.session.ws_connect(self.manager_url + "/ws", heartbeat=6, max_msg_size=1 << 20)
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as e:
            log.info("cannot connect to the manager: %s", e)
            return
        self.link = Link(ws, handlers, self._heard)
        reports = asyncio.create_task(self._report())
        try:
            await self.link.run()
        finally:
            self.link = None
            reports.cancel()
            await asyncio.gather(reports, return_exceptions=True)
            await self.worker.stop()  # the manager builds new lines when we are back

    def _heard(self, news: str, details: dict) -> None:
        if news == "pool":
            self.pool = details

    async def _tell(self, news: str, **details) -> None:
        if self.link:
            await self.link.tell(news, **details)

    async def _report(self) -> None:
        """Tells the manager every couple of seconds how this machine is doing."""
        turn = 0
        while True:
            try:
                await self._report_once(turn)
            except Exception:
                log.exception("reporting to the manager failed")
            turn += 1
            await asyncio.sleep(STATUS_EVERY)

    async def _report_once(self, turn: int) -> None:
        now = await asyncio.to_thread(self._look, turn % 15 == 0)
        await self._tell("status", port=self.door_port, version=__version__, **now)
        self._awake.set(bool(self.worker.duties))
        if turn % 5 == 1 and (times := await self.worker.peer_times()):
            await self._tell("peers", times=times)
        if turn % 30 == 2 and ca.expires_in(self._certificate) < RENEW_BELOW:
            answer = await self._ask_manager("/renew", {"request": self._request()})
            if answer and answer.get("certificate"):
                await self._use_certificate(answer["certificate"].encode())

    def _look(self, thorough: bool) -> dict:
        """Free memory, power and link now. While our own engine runs, the last idle reading stands for free memory."""
        hw, clock = self.hardware, time.monotonic()
        if self.options.hardware_file:
            free, ram, plugged = {d.name: d.free for d in hw.devices}, hw.ram_free, hw.plugged
        else:
            now = hardware.quick_status(hw)
            free, ram, plugged = now["free"], now["ram_free"], now["plugged"]
            if thorough and (ip := self._local_ip()):
                hw.link, hw.mbps = hardware.link_type(ip)
        busy = bool(self.worker.duties)
        if busy:
            self._idle_since = clock
        elif clock - self._idle_since > 3:
            hw.devices = [replace(d, free=free[d.name]) for d in hw.devices]
            hw.ram_free = ram
        # On shared memory, what counts is how much the whole computer has left.
        left = ram if hw.shared else min(free.values())
        self.warn = self._reason_to_rest(left, 700_000_000 if hw.shared else TIGHT, plugged, clock)
        return {
            "hardware": hw.to_dict(), "available": self.sharing and not self.warn,
            "sharing": self.sharing, "warn": self.warn, "free_now": sum(free.values()),
        }

    def _reason_to_rest(self, left: int, tight: int, plugged: bool | None, clock: float) -> str | None:
        reason = None
        if plugged is False:
            reason = "On battery"
        elif self._squeezed(left, tight):
            reason = "Another program needs the memory"
        if reason:
            self._trouble_until = clock + CALM
        elif clock < self._trouble_until:
            reason = self.warn
        return reason

    def _squeezed(self, left: int, tight: int) -> bool:
        """Whether something else took memory after our model was in place."""
        if not self.pool.get("ready"):
            self._loaded_free = None
            return False
        if self._loaded_free is None:
            self._loaded_free = left
        return left < tight and left < self._loaded_free - TIGHT

    def _local_ip(self) -> str | None:
        for connection in psutil.Process().net_connections("tcp"):
            if connection.raddr and connection.raddr.port == self.settings["port"]:
                return connection.laddr.ip
        return None

    async def set_sharing(self, on: bool) -> None:
        self.sharing = on
        self._save(sharing=on)
        if self.worker and self.link:
            await self._tell("status", port=self.door_port, version=__version__, **await asyncio.to_thread(self._look, False))

    async def _fetch_model(self, model: dict, progress: Callable[[float], None]) -> Path:
        """A checked copy of the pool's model, from the manager and not from the internet."""
        sha, folder = model["sha256"], self.folder / "models"
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("bad model name")
        path = folder / f"{sha}.gguf"
        checked = self.settings.get("checked", {})  # files whose SHA-256 we have seen to be right, and their time of change
        if path.exists() and checked.get(sha) == path.stat().st_mtime_ns:
            catalog.mark_used(path)
            return path
        self._make_room(path, model["size"])
        file = catalog.ModelFile("model", sha, "file.gguf", model["size"], sha, "", 0, "")
        shown = -1.0

        def seldom(done: float) -> None:
            nonlocal shown
            if done - shown > 0.01:
                shown = done
                progress(done)

        for attempt in range(5):
            try:
                await catalog.download(self.session, file, path, seldom, self.manager_url)
                break
            except ConnectionError:
                if attempt == 4:
                    raise
                await asyncio.sleep(1)
        kept = {name: at for name, at in checked.items() if (folder / f"{name}.gguf").exists()}
        self._save(checked={**kept, sha: path.stat().st_mtime_ns})
        return path

    def _make_room(self, path: Path, size: int) -> None:
        """Deletes the models used longest ago, and says so if the disk is still too full."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        part = path.with_name(path.name + ".part")
        others = sorted((p for p in path.parent.iterdir() if p != part), key=lambda p: p.stat().st_atime, reverse=True)
        whole = [p for p in others if p.suffix == ".gguf"]
        for old in set(others) - set(whole[: KEEP_MODELS - 1]):
            with contextlib.suppress(OSError):  # Windows keeps files that are in use
                old.unlink()
        free = psutil.disk_usage(str(path.parent)).free
        missing = size - (part.stat().st_size if part.exists() else 0)
        if free < missing + 1_000_000_000:
            raise OSError(f"The disk has {free / 1e9:.0f} GB free and the model needs {missing / 1e9:.0f} GB more.")

    # For the screen on this computer

    def screen_state(self) -> dict:
        online = self.link is not None if self.status == "accepted" else self.manager_online
        return {
            "pool": self.pool.get("name", ""), "name": self.settings["name"],
            "status": self.status, "code": self.code, "manager_online": online, "sharing": self.sharing,
            "role": self.pool.get("role") if online else None, "line": self.pool.get("line") if online else None,
            "model": self.pool.get("model") if online else None, "summary": self.hardware.summary() if self.hardware else "", "warn": self.warn,
        }
