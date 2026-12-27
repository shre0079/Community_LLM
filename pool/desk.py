"""Decides which line takes which chat, and shares the lines out fairly."""
import asyncio
import time
from dataclasses import dataclass, field

from pool.engine_client import BadRequest, EngineClient, LineLost

REPLY_GUESS = 200  # tokens a reply is assumed to need when choosing a line
MUCH_SLOWER = 4.0  # a line this many times slower than the best one is used only when the better ones stay full
SLOW_AFTER = 5.0  # seconds to wait for a better one
TRUST_WAIT = 60.0  # seconds a private chat waits for a trusted machine to come back

NO_MODEL = "No model is running. The manager has to choose one first."
OTHER_MODEL = "The manager changed the model while this was being written. Please ask again."
NO_TRUSTED = (
    "None of the machines running the model is marked as trusted. "
    "Ask the manager to trust one, or turn Private chat off."
)


@dataclass(eq=False)
class ServingLine:
    id: int
    engine: EngineClient
    ctx: int
    ms: float  # per written token
    read_ms: float  # per prompt token
    trusted: bool = False
    model: str = ""
    leaving: bool = False
    down: bool = False  # stopped answering, and not checked yet
    down_since: float = 0.0
    stuck: bool = False  # its engine runs but does no work, so it has to be replaced
    seats: list["Seat"] = field(default_factory=list)
    first_word_ms: float | None = None
    measured_ms: float | None = None

    @property
    def open(self) -> bool:
        return not self.leaving and not self.down

    def measure(self, timings: dict) -> None:
        words, new = timings.get("predicted_n"), timings.get("predicted_per_token_ms")
        if all(isinstance(n, (int, float)) for n in (words, new)) and words >= 8 and 0 < new < 1e6:
            self.measured_ms = new if self.measured_ms is None else 0.7 * self.measured_ms + 0.3 * new


@dataclass(eq=False)
class Seat:
    """Room for one chat on a line. It remembers the last chat's tokens, so returning is quick."""

    line: ServingLine
    number: int
    held: list[int] = field(default_factory=list)
    member_id: str | None = None  # who is using it now
    owner: str | None = None  # whose chat it remembers, if that is certain

    def may_build_on(self, member_id: str) -> bool:
        """Call this when the engine gets a chat: may it build on what the seat remembers?

        Only the same member's chats may. Others could find out about it from how fast the first word comes.
        Set the owner again once the engine has written something. Until then, it may remember the old chat or the new.
        """
        same, self.owner = self.owner == member_id, None
        return same


@dataclass(eq=False)
class _Waiter:
    member_id: str
    tokens: list[int]
    trusted_only: bool
    model: str
    seat: asyncio.Future
    since: float = field(default_factory=time.monotonic)


def _common(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


class Desk:
    """Hands out seats: to whoever has the fewest first, on the line that will finish their reply soonest."""

    def __init__(self, model: str | None = ""):
        self.lines: dict[int, ServingLine] = {}
        self.model: str | None = model  # the one that chats use now; "" is none, and None is "not known yet"
        self._waiting: list[_Waiter] = []
        self._opened = asyncio.Event()

    def open(self, line: ServingLine, seats: int) -> None:
        line.seats = [Seat(line, n) for n in range(seats)]
        self.lines[line.id] = line
        self.changed()

    def changed(self) -> None:
        """Call this when a line can take chats again."""
        self._opened.set()
        self._opened = asyncio.Event()
        self._serve()

    def use(self, model: str) -> None:
        """Changes the model. Whoever waits for another one is told so."""
        self.model = model
        self.changed()

    def problem(self, trusted_only: bool, model: str | None = None) -> Exception | None:
        """Why waiting for a line would be pointless, if it is."""
        if self.model is None:
            return None
        if not self.model:
            return LineLost(NO_MODEL)
        if model not in (None, self.model):
            return BadRequest(OTHER_MODEL)
        if trusted_only and self.lines and not any(line.trusted for line in self.lines.values()):
            return BadRequest(NO_TRUSTED)
        return None

    def close(self, line_id: int) -> None:
        self.lines.pop(line_id, None)

    async def any_line(self, trusted_only: bool = False) -> ServingLine:
        """A line for a quick question that needs no seat. Waits until there is one."""
        while True:
            if problem := self.problem(trusted_only):
                raise problem
            fit = [x for x in self.lines.values() if x.model == self.model and not x.down and (x.trusted or not trusted_only)]
            if fit:
                return min(fit, key=lambda x: (x.leaving, x.ms))
            await self._opened.wait()

    def elsewhere(self, line: ServingLine, trusted_only: bool = False) -> bool:
        """Whether a chat on this line could go on another one now."""
        return any(
            x is not line and x.open and x.model == line.model and (x.trusted or not trusted_only)
            and any(seat.member_id is None for seat in x.seats)
            for x in self.lines.values()
        )

    async def take(self, member_id: str, tokens: list[int], trusted_only: bool = False, model: str | None = None) -> Seat:
        """Waits for a seat with the given model, or with the current one."""
        seat = asyncio.get_running_loop().create_future()
        waiter = _Waiter(member_id, tokens, trusted_only, self.model if model is None else model, seat)
        self._waiting.append(waiter)
        self._serve()
        try:
            while not waiter.seat.done():
                await asyncio.wait({waiter.seat}, timeout=1)
                self._serve()  # a slower line may do by now
            return waiter.seat.result()
        except asyncio.CancelledError:
            if waiter in self._waiting:
                self._waiting.remove(waiter)
            elif waiter.seat.done() and not waiter.seat.cancelled() and not waiter.seat.exception():
                self.give_back(waiter.seat.result())
            raise

    def give_back(self, seat: Seat, held: list[int] | None = None) -> None:
        """`held` is what the seat remembers now, if the engine has read it."""
        if held is not None and seat.owner == seat.member_id:
            seat.held = held
        seat.member_id = None
        self._serve()

    def longest_wait(self) -> float:
        """How many seconds the first in the queue has waited."""
        return max((time.monotonic() - w.since for w in self._waiting), default=0.0)

    def _using(self, member_id: str) -> int:
        return sum(seat.member_id == member_id for line in self.lines.values() for seat in line.seats)

    def _serve(self) -> None:
        for waiter in list(self._waiting):
            problem = self.problem(waiter.trusted_only, waiter.model)
            if problem and (problem.args[0] != NO_TRUSTED or time.monotonic() - waiter.since > TRUST_WAIT):
                self._waiting.remove(waiter)
                waiter.seat.set_exception(problem)
        served = True
        while served:
            served = False
            for waiter in sorted((w for w in self._waiting if not w.seat.done()), key=lambda w: self._using(w.member_id)):
                if seat := self._best(waiter):
                    seat.member_id = waiter.member_id
                    self._waiting.remove(waiter)
                    waiter.seat.set_result(seat)
                    served = True
                    break

    def _best(self, waiter: _Waiter) -> Seat | None:
        def cost(seat: Seat) -> float:
            line = seat.line
            busy = sum(s.member_id is not None for s in line.seats)
            unread = len(waiter.tokens) - (_common(seat.held, waiter.tokens) if seat.owner == waiter.member_id else 0)
            return unread * line.read_ms + REPLY_GUESS * line.ms * (1 + busy) + 0.001 * len(seat.held)

        lines = [
            line for line in self.lines.values()
            if line.open and line.model == waiter.model and (line.trusted or not waiter.trusted_only)
        ]
        if lines and time.monotonic() - waiter.since < SLOW_AFTER:
            enough = MUCH_SLOWER * min(line.ms for line in lines)
            lines = [line for line in lines if line.ms <= enough]
        return min((seat for line in lines for seat in line.seats if seat.member_id is None), key=cost, default=None)
