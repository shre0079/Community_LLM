"""What a machine does for the lines it belongs to: runs the engines and opens the links they need."""
import asyncio
import contextlib
import logging
import ssl
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from pool import gguf, tunnel
from pool.ca import MANAGER_ID
from pool.engine import EngineError, Helper, Lead, lead_args
from pool.hardware import Hardware
from pool.planner import Line, Placement

LOAD_TIMEOUT = 3600
REACH_PAUSES = (0.5, 1, 0)  # seconds to wait after each try to reach a helper


@dataclass(eq=False)
class Duty:
    """This machine's part in one line."""

    line: int
    lead: str  # member id
    engine: Helper | Lead | None = None
    port: int | None = None
    forwards: list[tunnel.Forward] = field(default_factory=list)
    peers: dict[str, tuple[str, int]] = field(default_factory=dict)  # helpers of a lead, by member id
    task: asyncio.Task | None = None
    watcher: asyncio.Task | None = None


class Worker:
    """`tell` sends news to the manager; `fetch` returns the path of a checked model file."""

    def __init__(
        self, folder: Path, bin_dir: Path, hardware: Hardware, links: ssl.SSLContext,
        tell: Callable[..., Awaitable], fetch: Callable[[dict, Callable[[float], None]], Awaitable[Path]],
    ):
        self.folder, self.bin_dir, self.hardware, self.links = folder, bin_dir, hardware, links
        self._tell, self._fetch = tell, fetch
        self.duties: dict[int, Duty] = {}
        self._news: set[asyncio.Task] = set()

    def resolve(self, member_id: str, service: str) -> tuple[str, int] | None:
        """Who may reach which engine: the manager our lead, a line's lead our helper."""
        if service == "ping":
            allowed = member_id == MANAGER_ID or any(member_id in (d.lead, *d.peers) for d in self.duties.values())
            return ("127.0.0.1", 0) if allowed else None
        kind, _, number = service.partition(".")
        duty = self.duties.get(int(number)) if number.isdecimal() else None
        if not duty or not duty.port:
            return None
        if kind == "rpc" and isinstance(duty.engine, Helper) and member_id == duty.lead:
            return "127.0.0.1", duty.port
        if kind == "llama" and isinstance(duty.engine, Lead) and member_id == MANAGER_ID:
            return "127.0.0.1", duty.port
        return None

    async def start_helper(self, line: int, lead: str) -> None:
        duty = self._new_duty(line, lead)
        names = None if self._on_cpu else [d.name for d in self.hardware.devices]
        await self._run(duty, self._start_helper(duty, names))

    async def _start_helper(self, duty: Duty, names: list[str] | None) -> None:
        duty.engine = Helper(self.bin_dir, self.folder / "helper", names)
        duty.port = await duty.engine.start()
        self._watch(duty)

    async def start_lead(
        self, line: int, lead: str, layers: list[int], spill: int, helpers: list[dict], model: dict, ctx: int, slots: int,
    ) -> dict:
        duty = self._new_duty(line, lead)
        duty.peers = {h["id"]: (h["address"], h["port"]) for h in helpers}
        return await self._run(duty, self._start_lead(duty, layers, spill, helpers, model, ctx, slots))

    async def _start_lead(self, duty, layers, spill, helpers, model, ctx, slots) -> dict:
        def progress(what: str, start: float, share: float) -> Callable[[float], None]:
            return lambda done: self._say("progress", line=duty.line, what=what, value=start + share * done)

        path = await self._fetch(model, progress("Fetching the model", 0, 0.5))
        info = await asyncio.to_thread(gguf.read_file, path)
        ports = []
        for h in helpers:
            if not await self._reach(h):
                await self.stop_line(duty.line)
                return {"unreachable": h["id"]}
        for h in helpers:
            forward = tunnel.Forward(self.links, h["address"], h["port"], h["id"], f"rpc.{duty.line}")
            duty.forwards.append(forward)
            ports.append(await forward.start())
        plan = Line(
            tuple(Placement(h["id"], tuple(h["layers"])) for h in helpers) + (Placement(duty.lead, tuple(layers)),),
            spill, 0,
        )
        workdir = self.folder / "lead"
        duty.engine = Lead(self.bin_dir, workdir)
        duty.port = await duty.engine.start(lambda port: lead_args(
            path, plan, [d.name for d in self.hardware.devices], [len(h["layers"]) for h in helpers], ports,
            info, ctx, slots, port, workdir / "saved",
        ))
        await duty.engine.wait_ready(LOAD_TIMEOUT, progress("Loading the model", 0.5, 0.5))
        self._watch(duty)
        return {"key": duty.engine.api_key}

    async def _reach(self, helper: dict) -> bool:
        """Whether this machine can talk to a helper. The manager cannot see that by itself."""
        for pause in REACH_PAUSES:
            try:
                await tunnel.ping(self.links, helper["address"], helper["port"], helper["id"], count=1)
                return True
            except (OSError, asyncio.TimeoutError):
                await asyncio.sleep(pause)
        return False

    async def stop_line(self, line: int) -> None:
        duty = self.duties.get(line)
        if not duty:
            return
        for task in (duty.watcher, duty.task):
            if task and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        for forward in duty.forwards:
            await forward.close()
        if duty.engine:
            await duty.engine.stop()
        self.duties.pop(line, None)

    async def stop(self) -> None:
        await asyncio.gather(*(self.stop_line(line) for line in list(self.duties)))

    async def peer_times(self) -> dict[str, float | None]:
        """Round trips from a lead to its helpers in ms, or None where there was no answer."""
        times = {}
        for duty in list(self.duties.values()):
            for peer, (address, port) in duty.peers.items():
                try:
                    times[peer] = await asyncio.wait_for(tunnel.ping(self.links, address, port, peer), 5)
                except (ConnectionError, asyncio.TimeoutError):
                    times[peer] = None
        return times

    @property
    def _on_cpu(self) -> bool:
        return all(d.kind == "cpu" for d in self.hardware.devices)

    def _new_duty(self, line: int, lead: str) -> Duty:
        if line in self.duties:
            raise EngineError(f"This machine already works for line {line}.")
        duty = self.duties[line] = Duty(line, lead)
        return duty

    async def _run(self, duty: Duty, work) -> object:
        """Runs the start-up as a task that stop_line can cancel, and cleans up if it fails."""
        duty.task = asyncio.create_task(work)
        try:
            return await asyncio.shield(duty.task)
        except asyncio.CancelledError:
            if not duty.task.done():  # our caller went away
                asyncio.create_task(self.stop_line(duty.line))
                raise
            raise EngineError("The line was stopped while it was starting.") from None
        except Exception:
            await self.stop_line(duty.line)
            raise

    def _watch(self, duty: Duty) -> None:
        async def watch() -> None:
            code = await duty.engine.wait_exit()
            logging.getLogger("pool").warning("the engine of line %s stopped (%s)", duty.line, code)
            self._say("line_failed", line=duty.line, reason="The engine stopped unexpectedly.")

        duty.watcher = asyncio.create_task(watch())

    def _say(self, news: str, **details) -> None:
        task = asyncio.create_task(self._tell(news, **details))
        self._news.add(task)
        task.add_done_callback(self._news.discard)
