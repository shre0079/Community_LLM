import asyncio
import contextlib

from pool.desk import Desk, ServingLine


def line(number, **kw):
    return ServingLine(number, None, **{"ctx": 1000, "ms": 10, "read_ms": 1, **kw})


async def test_seats_go_back_to_the_line_that_read_the_chat():
    desk = Desk()
    desk.open(line(1, read_ms=10), 2)
    desk.open(line(2, ms=11, read_ms=10), 2)
    first = await desk.take("a", [1] * 500)
    desk.give_back(first, [1] * 500)
    other = await desk.take("b", [2] * 500)
    desk.give_back(other, [2] * 500)
    assert await desk.take("a", [1] * 600) is first
    assert await desk.take("b", [2] * 600) is other


async def test_seats_are_shared_out_fairly():
    desk = Desk()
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
    desk = Desk()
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
    desk = Desk()
    desk.open(line(1), 1)
    desk.open(line(2, ms=99, trusted=True), 1)
    assert (await desk.take("a", [], trusted_only=True)).line.id == 2
    assert (await desk.any_line(trusted_only=True)).id == 2
