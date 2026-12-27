import asyncio
import contextlib

import pytest

from pool import desk as module
from pool.desk import Desk, ServingLine
from pool.engine_client import BadRequest, LineLost


def line(number, **kw):
    return ServingLine(number, None, **{"model": "m", "ctx": 1000, "ms": 10, "read_ms": 1, **kw})


async def test_seats_go_back_to_the_line_that_read_the_chat():
    desk = Desk("m")
    desk.open(line(1, read_ms=10), 2)
    desk.open(line(2, ms=11, read_ms=10), 2)
    first = await desk.take("a", [1] * 500)
    first.owner = "a"
    desk.give_back(first, [1] * 500)
    other = await desk.take("b", [2] * 500)
    other.owner = "b"
    desk.give_back(other, [2] * 500)
    assert await desk.take("a", [1] * 600) is first
    assert await desk.take("b", [2] * 600) is other


async def test_seats_are_shared_out_fairly():
    desk = Desk("m")
    desk.open(line(1), 2)
    greedy = [asyncio.create_task(desk.take("greedy", [])) for _ in range(6)]
    await asyncio.sleep(0)
    late = asyncio.create_task(desk.take("late", []))
    await asyncio.sleep(0)
    done = [t for t in greedy if t.done()]
    assert len(done) == 2 and not late.done()
    desk.give_back(done[0].result())
    await asyncio.sleep(0.01)
    assert late.done()
    for t in greedy:
        t.cancel()


async def test_giving_up_waiting_does_not_lose_a_seat():
    desk = Desk("m")
    desk.open(line(1), 1)
    seat = await desk.take("a", [])
    waiting = asyncio.create_task(desk.take("b", []))
    await asyncio.sleep(0)
    desk.give_back(seat)
    waiting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiting
    assert (await asyncio.wait_for(desk.take("c", []), 1)).number == 0


async def test_private_chats_only_use_trusted_lines():
    desk = Desk("m")
    desk.open(line(1), 1)
    desk.open(line(2, ms=99, trusted=True), 1)
    assert (await desk.take("a", [], trusted_only=True)).line.id == 2
    assert (await desk.any_line(trusted_only=True)).id == 2


async def test_only_lines_with_the_chosen_model_take_new_questions():
    desk = Desk("new")
    desk.open(line(1, model="old"), 1)
    asking = asyncio.create_task(desk.any_line())
    await asyncio.sleep(0.01)
    assert not asking.done()
    desk.open(line(2, model="new"), 1)
    assert (await asking).id == 2
    assert not desk.elsewhere(desk.lines[1])


async def test_choosing_another_model_ends_the_wait_for_the_old_one():
    desk = Desk("m")
    waiting = asyncio.create_task(desk.take("a", []))
    await asyncio.sleep(0.05)
    assert desk.longest_wait() > 0.04
    desk.use("new")
    with pytest.raises(BadRequest, match="changed the model"):
        await waiting
    assert desk.longest_wait() == 0


async def test_waiting_ends_when_no_model_is_left():
    desk = Desk("m")
    waiting = [asyncio.create_task(desk.take("a", [])), asyncio.create_task(desk.any_line())]
    await asyncio.sleep(0.01)
    desk.use("")
    for task in waiting:
        with pytest.raises(LineLost, match="No model is running"):
            await task


async def test_after_a_restart_chats_wait_until_the_model_is_known():
    desk = Desk(None)
    asking = asyncio.create_task(desk.any_line())
    await asyncio.sleep(0.01)
    assert not asking.done()
    desk.use("m")
    desk.open(line(1), 1)
    assert (await asking).id == 1


async def test_nobody_builds_on_somebody_elses_chat():
    """Otherwise, a quick first word would tell a member what another one has written."""
    desk = Desk("m")
    desk.open(line(1, read_ms=10), 1)
    desk.open(line(2, ms=11, read_ms=10), 1)
    secret = await desk.take("a", [1] * 500)
    secret.owner = "a"
    desk.give_back(secret, [1] * 500)
    seat = await desk.take("b", [9])
    desk.give_back(seat, [9])  # given up before the engine got it, so the seat still remembers the first chat
    assert seat is secret and secret.owner == "a" and secret.held == [1] * 500
    desk.open(line(2, ms=9, read_ms=10), 1)
    assert (await desk.take("b", [1] * 500)).line.id == 2  # the faster line, although the other one has read it


async def test_a_much_slower_line_is_used_only_after_a_while(monkeypatch):
    desk = Desk("m")
    desk.open(line(1), 1)
    desk.open(line(2, ms=60), 1)
    assert (await desk.take("a", [])).line.id == 1
    waiting = asyncio.create_task(desk.take("b", []))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    monkeypatch.setattr(module, "SLOW_AFTER", 0)
    assert (await asyncio.wait_for(waiting, 2)).line.id == 2


async def test_a_slow_line_is_used_at_once_when_it_is_the_only_one():
    desk = Desk("m")
    desk.open(line(2, ms=60), 1)
    assert (await asyncio.wait_for(desk.take("b", []), 0.1)).line.id == 2


async def test_a_private_chat_gives_a_trusted_machine_time_to_come_back(monkeypatch):
    desk = Desk("m")
    desk.open(line(1), 1)
    waiting = asyncio.create_task(desk.take("a", [], trusted_only=True))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    desk.open(line(2, trusted=True), 1)
    assert (await asyncio.wait_for(waiting, 1)).line.id == 2
    monkeypatch.setattr(module, "TRUST_WAIT", 0)
    desk.close(2)
    with pytest.raises(BadRequest, match="trusted"):
        await asyncio.wait_for(desk.take("a", [], trusted_only=True), 1)


async def test_a_leaving_line_keeps_its_chats_when_the_others_are_full():
    desk = Desk("m")
    desk.open(line(1), 1)
    desk.open(line(2), 1)
    seat = await desk.take("a", [])
    assert desk.elsewhere(seat.line)
    await desk.take("b", [])
    assert not desk.elsewhere(seat.line)


@pytest.mark.parametrize("timings", [
    {}, {"predicted_n": "9", "predicted_per_token_ms": 5}, {"predicted_n": 9, "predicted_per_token_ms": -5},
    {"predicted_n": 9, "predicted_per_token_ms": float("nan")}, {"predicted_n": 9, "predicted_per_token_ms": float("inf")},
])
def test_odd_speeds_are_ignored(timings):
    it = line(1)
    it.measure(timings)
    assert it.measured_ms is None
