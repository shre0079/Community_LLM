import asyncio
import contextlib

import pytest

from pool.desk import Desk, ServingLine
from pool.engine_client import LineLost


def line(number, **kw):
    return ServingLine(number, None, **{"model": "m", "ctx": 1000, "ms": 10, "read_ms": 1, **kw})


async def test_seats_go_back_to_the_line_that_read_the_chat():
    desk = Desk("m")
    desk.open(line(1, read_ms=10), 2)
    desk.open(line(2, ms=11, read_ms=10), 2)
    first = await desk.take("a", [1] * 500)
    desk.give_back(first, [1] * 500)
    other = await desk.take("b", [2] * 500)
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
    await asyncio.sleep(0)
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


async def test_the_queue_can_be_sent_away():
    desk = Desk("m")
    waiting = asyncio.create_task(desk.take("a", []))
    await asyncio.sleep(0.05)
    assert desk.longest_wait() > 0.04
    desk.send_away("stopped")
    with pytest.raises(LineLost, match="stopped"):
        await waiting
    assert desk.longest_wait() == 0
