"""Checked against the real llama-server, because its small print is what this code depends on."""
import aiohttp
import pytest
from tiny_model import build

from pool.engine import Lead
from pool.engine_client import BadRequest, EngineClient, LineLost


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
