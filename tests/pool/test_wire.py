import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from pool.wire import Link, LinkClosed, RemoteError


@pytest.fixture
async def ends():
    """The two ends of one connection."""
    news, there = [], asyncio.get_running_loop().create_future()

    async def double(x):
        return x * 2

    async def slow():
        await asyncio.sleep(9)

    async def fail():
        raise OSError("disk full")

    async def serve(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        link = Link(ws, {"double": double, "slow": slow, "fail": fail}, lambda name, details: news.append((name, details)))
        there.set_result(link)
        await link.run()
        return ws

    app = web.Application()
    app.router.add_get("/", serve)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        here = Link(await session.ws_connect(server.make_url("/")), {"double": double}, lambda *_: None)
        task = asyncio.create_task(here.run())
        yield here, await there, news
        await here.close()
        await task


async def test_both_sides_can_ask(ends):
    here, there, _ = ends
    assert await asyncio.gather(*(here.ask("double", x=n) for n in range(20))) == [n * 2 for n in range(20)]
    assert await there.ask("double", x="a") == "aa"


async def test_failures_come_back_in_words(ends):
    here, _, _ = ends
    with pytest.raises(RemoteError, match="disk full"):
        await here.ask("fail")
    with pytest.raises(RemoteError, match="same version"):
        await here.ask("dance")
    with pytest.raises(RemoteError, match="no answer"):
        await here.ask("slow", timeout=0.05)


async def test_news_arrives(ends):
    here, there, news = ends
    await here.tell("status", free=3)
    await here.ask("double", x=1)
    assert news == [("status", {"free": 3})]


async def test_a_lost_connection_ends_the_wait(ends):
    here, there, _ = ends
    waiting = asyncio.create_task(here.ask("slow"))
    await asyncio.sleep(0.05)
    await there.close()
    with pytest.raises(LinkClosed):
        await waiting
    with pytest.raises(LinkClosed):
        await here.ask("double", x=1)
    await here.tell("status")


async def test_a_connection_that_breaks_ends_quietly():
    class Broken:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ConnectionResetError("Cannot write to closing transport")

        async def close(self):
            pass

    link = Link(Broken(), {}, print)
    await link.run()
    assert link.closed


async def test_someone_who_only_asks_and_never_listens_is_cut_off(ends):
    here, there, _ = ends
    asking = [asyncio.create_task(here.ask("slow", 5)) for _ in range(100)]
    results = await asyncio.wait_for(asyncio.gather(*asking, return_exceptions=True), 3)
    assert all(isinstance(r, LinkClosed) for r in results)
    assert there.closed


@pytest.mark.parametrize("text", ["{", "[]", "7", '{"ask": 5}', '{"tell": "x"}'])
async def test_odd_messages_end_the_connection(ends, text):
    here, there, _ = ends
    await here._ws.send_str(text)
    for _ in range(100):
        if there.closed:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("still connected")
