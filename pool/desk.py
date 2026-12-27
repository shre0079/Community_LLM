"""Decides which line takes which chat, and shares the lines out fairly."""
import asyncio
from dataclasses import dataclass, field

from pool.engine_client import EngineClient

REPLY_GUESS = 200  # tokens a reply is assumed to need when choosing a line


@dataclass(eq=False)
class ServingLine:
    id: int
    engine: EngineClient
    ctx: int
    ms: float  # per written token
    read_ms: float  # per prompt token
    trusted: bool = False
    leaving: bool = False
    down: bool = False  # stopped answering, and not checked yet
    seats: list["Seat"] = field(default_factory=list)
    first_word_ms: float | None = None
    measured_ms: float | None = None

    @property
    def open(self) -> bool:
        return not self.leaving and not self.down

    def measure(self, timings: dict) -> None:
        if timings.get("predicted_n", 0) >= 8:
            new = timings["predicted_per_token_ms"]
            self.measured_ms = new if self.measured_ms is None else 0.7 * self.measured_ms + 0.3 * new


@dataclass(eq=False)
class Seat:
    """Room for one chat on a line. It remembers the last chat's tokens, so returning is quick."""

    line: ServingLine
    number: int
    held: list[int] = field(default_factory=list)
    member_id: str | None = None  # who is using it now


@dataclass(eq=False)
class _Waiter:
    member_id: str
    tokens: list[int]
    trusted_only: bool
    seat: asyncio.Future


def _common(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


class Desk:
    """Hands out seats: to whoever has the fewest first, on the line that will finish their reply soonest."""

    def __init__(self):
        self.lines: dict[int, ServingLine] = {}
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

    def close(self, line_id: int) -> None:
        self.lines.pop(line_id, None)

    async def any_line(self, trusted_only: bool = False) -> ServingLine:
        """A line for a quick question that needs no seat. Waits until there is one."""
        while True:
            fit = [x for x in self.lines.values() if not x.down and (x.trusted or not trusted_only)]
            if fit:
                return min(fit, key=lambda x: (x.leaving, x.ms))
            await self._opened.wait()

    def elsewhere(self, line: ServingLine) -> bool:
        """Whether a chat on this line could go on another one."""
        return any(x is not line and x.open for x in self.lines.values())

    async def take(self, member_id: str, tokens: list[int], trusted_only: bool = False) -> Seat:
        waiter = _Waiter(member_id, tokens, trusted_only, asyncio.get_running_loop().create_future())
        self._waiting.append(waiter)
        self._serve()
        try:
            return await waiter.seat
        except asyncio.CancelledError:
            if waiter in self._waiting:
                self._waiting.remove(waiter)
            elif waiter.seat.done() and not waiter.seat.cancelled():
                self.give_back(waiter.seat.result())
            raise

    def give_back(self, seat: Seat, held: list[int] | None = None) -> None:
        seat.member_id = None
        seat.held = held if held is not None else []
        self._serve()

    def _using(self, member_id: str) -> int:
        return sum(seat.member_id == member_id for line in self.lines.values() for seat in line.seats)

    def _serve(self) -> None:
        served = True
        while served:
            served = False
            for waiter in sorted(self._waiting, key=lambda w: self._using(w.member_id)):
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
            unread = len(waiter.tokens) - _common(seat.held, waiter.tokens)
            return unread * line.read_ms + REPLY_GUESS * line.ms * (1 + busy) + 0.001 * len(seat.held)

        free = [
            seat for line in self.lines.values() if line.open and (line.trusted or not waiter.trusted_only)
            for seat in line.seats if seat.member_id is None
        ]
        return min(free, key=cost, default=None)
