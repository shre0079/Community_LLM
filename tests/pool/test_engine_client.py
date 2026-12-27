"""Checked against the real llama-server, because its small print is what this code depends on.
The odd cases come from a stand-in that misbehaves."""
import asyncio

import aiohttp
import pytest
from aiohttp import web
from tiny_model import build

from pool import engine_client
from pool.engine import Lead
from pool.engine_client import BadRequest, EngineClient, LineLost, Stuck


@pytest.fixture
async def lead(engine_dir, tmp_path):
    model = build(tmp_path / "hindi.gguf", hindi=True)
    lead = Lead(engine_dir, tmp_path)
    await lead.start(lambda port: ["-m", str(model), "--port", str(port), "-c", "2048", "-np", "1", "-dev", "none", "--no-ui"])
    await lead.wait_ready(60)
    yield lead
    await lead.stop()


async def test_against_llama_server(lead):
    async with aiohttp.ClientSession() as session:
        client = EngineClient(session, lead.port, lead.api_key)
        assert await client.healthy()
        prompt = await client.prompt({"messages": [{"role": "user", "content": "hi"}]})
        assert prompt.endswith("<|im_start|>assistant\n")
        tokens = await client.tokens(prompt, start=True)
        ask = {"prompt": tokens, "n_predict": 14, "temperature": 0, "stream": True, "return_tokens": True}

        events = [e async for e in client.write(ask)]
        assert "".join(e["content"] for e in events) == "न👋न👋"
        # The behaviour the gateway works around: three tokens were written, one ID is given.
        assert (events[0]["tokens_predicted"], len(events[0]["tokens"])) == (3, 1)
        assert events[-1]["stop"] and events[-1]["stop_type"] == "limit"

        with pytest.raises(BadRequest):
            [e async for e in client.write({**ask, "prompt": tokens * 500})]
        with pytest.raises(BadRequest):
            await EngineClient(session, lead.port, "wrong key").tokens("hi")

        with pytest.raises(LineLost):
            async for _ in client.write({**ask, "n_predict": 2000}):
                lead._child.process.kill()
        assert not await client.healthy()
        with pytest.raises(LineLost):
            await client.tokens("hi")


@pytest.fixture
async def odd(monkeypatch):
    """An engine whose answer each test chooses, and our side of the link to it."""
    monkeypatch.setattr(engine_client, "SILENT", 0.05)
    monkeypatch.setattr(engine_client, "STALLED", 0.2)

    class Odd:
        healthy, answer, asked = True, None, []

    async def health(request):
        return web.Response(status=200 if Odd.healthy else 503)

    async def anything(request):
        Odd.asked.append(request.path)
        return await Odd.answer(request)

    app = web.Application()
    app.add_routes([web.get("/health", health), web.route("*", "/{path:.*}", anything)])
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    async with aiohttp.ClientSession() as session:
        Odd.client = EngineClient(session, runner.addresses[0][1], "k")
        Odd.asked = []
        yield Odd
    await runner.cleanup()


def says(text: str, status: int = 200, then: float = 0):
    async def answer(request):
        out = web.StreamResponse(status=status)
        await out.prepare(request)
        await out.write(text.encode())
        await asyncio.sleep(then)
        return out
    return answer


async def everything(events):
    return [e async for e in events]


async def test_a_long_question_may_take_its_time_while_the_engine_is_well(odd):
    async def slow(request):
        await asyncio.sleep(0.4)
        return web.json_response({"prompt": "hi"})

    odd.answer = slow
    assert await odd.client.prompt({}) == "hi"
    odd.healthy = False  # it may be back in a moment, so it is not called stuck yet
    with pytest.raises(LineLost) as caught:
        await odd.client.prompt({})
    assert not isinstance(caught.value, Stuck)


async def test_an_engine_that_stops_in_the_middle_is_stuck(odd):
    odd.answer = says('data: {"content": "a", "stop": false}\n\n', then=30)
    seen = []
    with pytest.raises(Stuck):
        async for event in odd.client.write({}):
            seen.append(event)
    assert len(seen) == 1


async def test_whose_fault_an_error_is(odd):
    said = '{"error": {"message": "this chat format needs a user message"}}'
    for status, healthy, kind in ((400, True, BadRequest), (500, True, BadRequest), (500, False, LineLost), (503, True, LineLost)):
        odd.answer, odd.healthy = says(said, status), healthy
        with pytest.raises(kind, match="needs a user message"):
            await odd.client.prompt({})


async def test_nobody_is_led_elsewhere(odd):
    async def elsewhere(request):
        raise web.HTTPTemporaryRedirect("/secret")

    odd.answer = elsewhere
    with pytest.raises(LineLost):
        await odd.client.prompt({})
    assert odd.asked == ["/apply-template"]


@pytest.mark.parametrize("text", ["", "no json", "[]", "{}", '{"tokens": 5}', '{"tokens": [-1]}', '{"tokens": ["a"]}', "[" * 100_000])
async def test_nonsense_is_not_believed(odd, text):
    odd.answer = says(text)
    with pytest.raises(LineLost):
        await odd.client.tokens("hi")


@pytest.mark.parametrize("line", ["no json", "[]", "5", '{"error": 5}', '{"error": {"code": "400"}}', "[" * 100_000, "x" * 1_100_000])
async def test_nonsense_in_a_reply_is_not_believed(odd, line):
    odd.answer = says(f"data: {line}\n\n" if len(line) < 10**6 else line)
    with pytest.raises(LineLost):
        await everything(odd.client.write({}))


async def test_an_answer_that_is_far_too_long_is_not_kept(odd, monkeypatch):
    monkeypatch.setattr(engine_client, "LARGEST", 1000)
    odd.answer = says('{"tokens": [' + "1," * 5000 + "1]}")
    with pytest.raises(LineLost, match="no sense"):
        await odd.client.tokens("hi")
