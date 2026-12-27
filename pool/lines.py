"""Keeps copies of the model running: builds lines, and replaces them as machines come and go."""
import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from pool import planner, tunnel
from pool.desk import Desk, ServingLine
from pool.engine_client import BadRequest, EngineClient, LineLost
from pool.gguf import ModelInfo
from pool.hardware import Hardware
from pool.wire import Link, LinkClosed, RemoteError

log = logging.getLogger("pool")
COPIES = 2
LOAD_LIMIT = 2 * 3600
SETTLE = 1.5  # seconds after a machine arrives, in case others are about to
CROWDED = 10  # seconds someone waits for a seat before another copy is started
STEADY = 300  # seconds a line must work before earlier failures of its machines are forgotten
DOWN_LIMIT = 20  # seconds an engine may fail to answer before its line is replaced
ROUND = 100_000_000  # free memory changes smaller than this are not worth a new plan


@dataclass(frozen=True)
class Model:
    name: str
    path: Path
    sha256: str
    size: int
    quant: str
    info: ModelInfo = field(repr=False)
    ctx: int
    slots: int


@dataclass(eq=False)
class Station:
    """A machine that is connected now."""

    id: str
    name: str
    address: str
    link: Link
    hardware: Hardware
    port: int
    available: bool = True
    trusted: bool = False
    sharing: bool = True
    free_now: int = 0
    rtt_ms: float | None = None  # None until the manager has reached its port
    blocked: bool = False  # the manager tried its port in vain
    trouble: str | None = None  # what the machine itself reports
    since: float = field(default_factory=time.monotonic)

    @property
    def usable(self) -> bool:
        return self.available and self.rtt_ms is not None

    @property
    def warn(self) -> str | None:
        if self.blocked and not self.trouble:
            return f"The manager can't reach port {self.port} on this machine. Allow it through its firewall."
        return self.trouble

    def machine(self) -> planner.Machine:
        return self.hardware.to_machine(self.id, self.name, self.rtt_ms or 0.5)


@dataclass(eq=False)
class Running:
    """A line, from the moment it is planned until its machines are free again."""

    id: int
    plan: planner.Line
    stations: list[Station]  # helpers first, lead last
    model: Model
    state: str = "loading"  # loading, ready, draining
    progress: float = 0.0
    desk: ServingLine | None = None
    forward: tunnel.Forward | None = None
    ready_at: float | None = None
    task: asyncio.Task | None = None
    misses: dict[str, int] = field(default_factory=dict)  # by helper: times in a row that the lead did not reach it


class _Trouble(Exception):
    def __init__(self, station: Station, reason: str):
        super().__init__(reason)
        self.station = station


OpenEngine = Callable[[Station, int, str], Awaitable[tuple[EngineClient, tunnel.Forward]]]


class Lines:
    """`stations` is kept up to date by the manager. `open_engine` connects to a lead's llama-server."""

    drain_limit = 60.0

    def __init__(self, desk: Desk, stations: dict[str, Station], open_engine: OpenEngine, note: Callable[[str, str], None]):
        self.desk, self.stations, self._open_engine, self._note = desk, stations, open_engine, note
        self.running: dict[int, Running] = {}
        self.model: Model | None = None
        self.error: str | None = None  # why the last attempt failed
        self._last = 0
        self._extra = 0
        self._failures: dict[str, int] = {}
        self._rest_until: dict[str, float] = {}
        self._planned = None  # what the last plan was made from
        self._changed = asyncio.Event()

    def use(self, model: Model | None) -> None:
        self.model, self.error, self._extra = model, None, 0
        self.desk.model = model.sha256 if model else ""
        if not model:
            self.desk.send_away("The manager stopped the model.")
        self._failures.clear()
        self._rest_until.clear()
        self.poke()

    def poke(self) -> None:
        self._changed.set()

    async def run(self) -> None:
        while True:
            self._changed.clear()
            try:
                await self.arrange()
            except Exception:
                log.exception("arranging the lines failed")
            try:
                await asyncio.wait_for(self._changed.wait(), 1)
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> None:
        self.use(None)
        for r in list(self.running.values()):
            self._end(r, 0)
        await asyncio.gather(*(r.task for r in list(self.running.values()) if r.task), return_exceptions=True)

    async def arrange(self) -> None:
        """Ends lines that cannot go on and starts new ones where they fit."""
        model, now = self.model, time.monotonic()
        for r in [r for r in self.running.values() if r.state != "draining"]:
            if any(self.stations.get(s.id) is not s for s in r.stations):
                self._end(r, 0)
            elif r.model is not self.model:
                self._end(r, self.drain_limit if self.model else 0)
            elif r.desk and (r.desk.stuck or (r.desk.down and now - r.desk.down_since > DOWN_LIMIT)):
                self._blame(r, r.stations[-1], "The engine stopped answering.")
            elif not all(self._fits(s, r) for s in r.stations):
                self._end(r, self.drain_limit)
        if not model or any(now - s.since < SETTLE for s in self.stations.values()):
            return
        kept = [r for r in self.running.values() if r.state != "draining"]
        taken = {s.id for r in self.running.values() for s in r.stations}
        free = [
            s for s in self.stations.values()
            if s.usable and s.id not in taken and now >= self._rest_until.get(s.id, 0)
        ]
        if self.desk.longest_wait() > CROWDED and all(r.state == "ready" for r in kept) and len(kept) == self._copies:
            self._extra += 1
        machines = [self._careful(s) for s in free]
        shape = self._copies, model, [r.id for r in kept], [_rough(m) for m in machines]
        if not free or len(kept) >= self._copies or shape == self._planned:
            return
        plan = await asyncio.to_thread(
            planner.plan, machines, model.info, model.ctx, model.slots, self._copies, tuple(r.plan for r in kept)
        )
        if self.model is not model:
            return
        self._planned = shape
        by_id = {s.id: s for s in free}
        for line in plan.lines[len(kept):]:
            stations = [by_id[id] for id in line.machines]
            if all(self.stations.get(s.id) is s for s in stations):
                self._start(line, stations, model)

    def _careful(self, station: Station) -> planner.Machine:
        """The machine as the planner should see it. Each failure makes us count on less of its memory."""
        machine, share = station.machine(), 0.9 ** min(5, self._failures.get(station.id, 0))
        return replace(machine, devices=tuple(replace(d, free=int(d.free * share)) for d in machine.devices))

    @property
    def _copies(self) -> int:
        return COPIES + self._extra

    @staticmethod
    def _fits(station: Station, r: Running) -> bool:
        return station.usable and (len(r.stations) == 1 or station.hardware.link == "wired")

    def _start(self, line: planner.Line, stations: list[Station], model: Model) -> None:
        self._last += 1
        r = self.running[self._last] = Running(self._last, line, stations, model)
        r.task = asyncio.create_task(self._build(r))

    async def _build(self, r: Running) -> None:
        *helpers, lead = r.stations
        try:
            await asyncio.gather(*(self._ask(h, "start_helper", 60, line=r.id, lead=lead.id) for h in helpers))
            answer = await self._ask(
                lead, "start_lead", LOAD_LIMIT, line=r.id, lead=lead.id, layers=r.plan.placements[-1].layers,
                spill=r.plan.spill, ctx=r.model.ctx, slots=r.model.slots,
                model={"sha256": r.model.sha256, "size": r.model.size},
                helpers=[
                    {"id": h.id, "address": h.address, "port": h.port, "layers": p.layers}
                    for h, p in zip(helpers, r.plan.placements)
                ],
            )
            if missing := next((h for h in helpers if h.id == answer.get("unreachable")), None):
                raise _Trouble(missing, _unreachable(missing, lead))
            engine, r.forward = await self._open_engine(lead, r.id, answer["key"])
            r.desk = ServingLine(
                r.id, engine, r.model.ctx, r.plan.ms, trusted=all(s.trusted for s in r.stations), model=r.model.sha256,
                read_ms=planner.read_ms(r.plan, [s.machine() for s in r.stations], r.model.info, 1000) / 1000,
            )
            try:
                await asyncio.wait_for(_try_out(r.desk), 300)
            except (LineLost, BadRequest, asyncio.TimeoutError) as e:
                raise _Trouble(lead, f"The model loaded but did not answer. {e}") from e
        except LinkClosed:
            self._end(r, 0)
        except _Trouble as e:
            self._blame(r, e.station, str(e))
        except Exception as e:
            log.exception("line %s could not be built", r.id)
            self._blame(r, lead, str(e) or type(e).__name__)
        else:
            r.state, r.progress, r.ready_at, self.error = "ready", 1.0, time.monotonic(), None
            self.desk.open(r.desk, r.model.slots)
            self._note("line", f"The model is ready on {_names(r)}.")

    @staticmethod
    async def _ask(station: Station, question: str, timeout: float, **details):
        try:
            return await station.link.ask(question, timeout, **details)
        except RemoteError as e:
            raise _Trouble(station, str(e)) from e

    def lost(self, station: Station) -> None:
        """A machine is gone. Its lines end at once, so their chats can move."""
        for r in list(self.running.values()):
            if station in r.stations and r.state != "draining":
                self._end(r, 0)
        self.poke()

    def retrust(self) -> None:
        """Call this when a machine becomes trusted, or stops being so."""
        for r in self.running.values():
            if r.desk:
                r.desk.trusted = all(s.trusted for s in r.stations)
        self.desk.changed()

    def failed(self, station: Station, line_id: int, reason: str) -> None:
        """A machine reports that its engine died."""
        r = self.running.get(line_id)
        if r and r.state != "draining" and station in r.stations:
            self._blame(r, station, reason)

    def peers(self, lead: Station, times: dict[str, float | None]) -> None:
        """A lead reports how fast it reaches its helpers, with None for no answer."""
        for r in list(self.running.values()):
            if r.stations[-1] is not lead or r.state == "draining":
                continue
            for helper in r.stations[:-1]:
                if helper.id in times:
                    r.misses[helper.id] = 0 if times[helper.id] is not None else r.misses.get(helper.id, 0) + 1
                    if r.misses[helper.id] >= 3:
                        self._blame(r, helper, _unreachable(helper, lead))
                        break

    def _blame(self, r: Running, station: Station, reason: str) -> None:
        if r.ready_at and time.monotonic() - r.ready_at > STEADY:
            self._failures.pop(station.id, None)
        count = self._failures[station.id] = self._failures.get(station.id, 0) + 1
        # The first failure is often a helper that vanished, so the next attempt comes at once.
        self._rest_until[station.id] = time.monotonic() + (min(300, 5 * 2 ** (count - 2)) if count > 1 else 0)
        self.error = f"{station.name}: {reason}"
        self._note("line", self.error)
        self._end(r, 0)

    def _end(self, r: Running, patience: float) -> None:
        r.state = "draining"
        if r.desk:
            r.desk.leaving = True
        r.task = asyncio.create_task(self._close(r, r.task, patience))

    async def _close(self, r: Running, building: asyncio.Task | None, patience: float) -> None:
        """Waits for the line's chats to move or finish, then frees its machines."""
        if building and building is not asyncio.current_task() and not building.done():
            building.cancel()
            await asyncio.gather(building, return_exceptions=True)
        end = time.monotonic() + patience
        while time.monotonic() < end and r.desk and any(seat.member_id for seat in r.desk.seats):
            if any(self.stations.get(s.id) is not s for s in r.stations):
                break
            await asyncio.sleep(0.05)
        self.desk.close(r.id)
        if r.forward:
            await r.forward.close()
        there = [s for s in r.stations if self.stations.get(s.id) is s]
        await asyncio.gather(*(s.link.ask("stop_line", 30, line=r.id) for s in there), return_exceptions=True)
        self.running.pop(r.id, None)
        self._planned = None
        self.poke()


def _rough(machine: planner.Machine) -> tuple:
    return machine.id, machine.link, machine.ram_free // ROUND, tuple((d.name, d.free // ROUND) for d in machine.devices)


def _unreachable(helper: Station, lead: Station) -> str:
    return f"{lead.name} can't reach port {helper.port} on this machine. Allow it through its firewall."


def _names(r: Running) -> str:
    return " and ".join(s.name for s in r.stations)


async def _try_out(line: ServingLine) -> None:
    """Writes a few words nobody sees, which warms the engines up and shows how fast they are."""
    prompt = await line.engine.tokens("Hello", start=True)
    request = {"prompt": prompt, "n_predict": 16, "stream": True, "ignore_eos": True, "temperature": 0}
    async for event in line.engine.write(request):
        if event.get("stop"):
            line.measure(event.get("timings", {}))
