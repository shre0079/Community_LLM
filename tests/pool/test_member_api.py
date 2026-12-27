"""The OpenAI-style API on a member's computer, against a scripted stand-in for the manager."""
import asyncio
import contextlib
import json
import random
import socket
import time
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from pool import member_api, screen

REPLY = "<think>Let me see: 2 < 3 नम👋.</think>\n\nYes, <b>2</b> is smaller 👋 than 3. </think> stays."
THOUGHT = "Let me see: 2 < 3 नम👋."
ANSWER = "Yes, <b>2</b> is smaller 👋 than 3. </think> stays."


def pieces(text: str, dice: random.Random, most: int = 7) -> list[str]:
    out = []
    while text:
        n = dice.randrange(1, most + 1)
        out.append(text[:n])
        text = text[n:]
    return out


class FakeManager:
    """Speaks door.py's NDJSON. `cuts` lists after how many bytes each successive answer is cut off."""

    def __init__(self):
        self.text, self.thinking, self.cuts, self.before = REPLY, False, [], []
        self.status, self.problem = 200, None
        self.asked: list[tuple[str, dict]] = []
        self.dice = random.Random(1)
        self.hang, self.hung, self.abandoned = False, asyncio.Event(), asyncio.Event()
        self.tool_reply, self.tool_cut = b"", False

    def events(self, seen: int) -> list[dict]:
        said = [{"text": t} for t in pieces(self.text[seen:], self.dice)]
        start = {"start": "abc", "thinking": self.thinking, "prompt": 11, "model": "Tiny"}
        end = [{"error": self.problem, "status": 503}] if self.problem else [{"end": "stop", "tokens": 7}]
        return [*self.before, start, *said, *end]

    async def reply(self, request):
        body = await request.json()
        self.asked.append((request.path, body))
        if self.status != 200:
            return web.json_response({"error": "Too busy."}, status=self.status)
        data = b"".join(json.dumps(e).encode() + b"\n" for e in self.events(body.get("seen", 0)))
        answer = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await answer.prepare(request)
        if self.cuts:
            await answer.write(data[: self.cuts.pop(0)])
            await asyncio.sleep(0.005)
            request.transport.close()
        elif self.hang:
            await self.wait_to_be_left(answer, data[: data.index(b'{"end"')])
        else:
            await answer.write(data)
        return answer

    async def wait_to_be_left(self, answer, start: bytes):
        await answer.write(start)
        self.hung.set()
        try:
            await asyncio.sleep(60)
        finally:
            self.abandoned.set()

    async def tools(self, request):
        self.asked.append((request.path, await request.json()))
        if self.status != 200:
            return web.json_response({"error": "Too busy."}, status=self.status)
        answer = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await answer.prepare(request)
        lines = [{"raw": self.tool_reply[n : n + 1000].decode("latin-1")} for n in range(0, len(self.tool_reply), 1000)]
        if not self.tool_cut:
            lines.append({"error": self.problem, "status": 503} if self.problem else {"end": "stop"})
        data = b"".join(json.dumps(e).encode() + b"\n" for e in [*self.before, *lines])
        if self.hang:
            await self.wait_to_be_left(answer, data)
        await answer.write(data)
        if self.tool_cut:
            await asyncio.sleep(0.01)
            request.transport.close()
        return answer


class FakeAgent:
    def __init__(self, session, manager_url):
        self.session, self.manager_url, self.status = session, manager_url, "accepted"
        self.pool = {"name": "Lab", "model": {"name": "Tiny", "state": "ready"}}
        self.shared = []

    def screen_state(self):
        return {"pool": "Lab", "status": self.status}

    async def set_sharing(self, on):
        self.shared.append(on)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Retries come at once."""
    async def sleep(_):
        await asyncio.sleep(0.001)

    monkeypatch.setattr(member_api, "asyncio", SimpleNamespace(sleep=sleep, TimeoutError=asyncio.TimeoutError))


@pytest.fixture
async def rig():
    manager = FakeManager()
    app = web.Application()
    app.add_routes([web.post("/chat", manager.reply), web.post("/resume", manager.reply), web.post("/tools", manager.tools)])
    upstream = await screen.listen(app, "127.0.0.1", 0)
    async with aiohttp.ClientSession() as session, aiohttp.ClientSession() as program:
        agent = FakeAgent(session, f"http://127.0.0.1:{upstream.port}")
        local = await screen.listen(member_api.app(agent), "127.0.0.1", 0)
        url = f"http://127.0.0.1:{local.port}"

        def post(body=None, path="/v1/chat/completions", **more):
            return program.post(url + path, json=ask() if body is None else body, **more)

        yield SimpleNamespace(manager=manager, agent=agent, url=url, program=program, post=post)
        await local.cleanup()
    await upstream.cleanup()


def ask(**more) -> dict:
    return {"messages": [{"role": "user", "content": "hi"}], **more}


async def sse(answer: aiohttp.ClientResponse) -> tuple[list[dict], list[str]]:
    """The chunks and the comments of a stream that ends properly."""
    assert answer.status == 200 and answer.content_type == "text/event-stream", await answer.text()
    blocks = (await answer.text()).split("\n\n")
    assert blocks[-2:] == ["data: [DONE]", ""]
    chunks = [json.loads(b.removeprefix("data: ")) for b in blocks[:-2] if b.startswith("data: ")]
    return chunks, [b for b in blocks if b.startswith(":")]


def said(chunks: list[dict]) -> tuple[str, str]:
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    return "".join(d.get("reasoning_content", "") for d in deltas), "".join(d.get("content", "") for d in deltas)


async def test_streams_openai_chunks(rig):
    async with rig.post(ask(stream=True)) as answer:
        chunks, comments = await sse(answer)
    assert comments == [] and said(chunks) == (THOUGHT, ANSWER)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert {(c["id"], c["object"], c["model"]) for c in chunks} == {("chatcmpl-abc", "chat.completion.chunk", "Tiny")}
    reasons = [c["choices"][0]["finish_reason"] for c in chunks]
    assert reasons[-1] == "stop" and set(reasons[:-1]) == {None}
    assert chunks[-1]["choices"][0]["delta"] == {} and not any("usage" in c for c in chunks)


async def test_usage_comes_last_when_asked_for(rig):
    async with rig.post(ask(stream=True, stream_options={"include_usage": True})) as answer:
        chunks, _ = await sse(answer)
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


async def test_a_whole_reply(rig):
    async with rig.post() as answer:
        reply = await answer.json()
    assert (reply["object"], reply["id"], reply["model"]) == ("chat.completion", "chatcmpl-abc", "Tiny")
    assert reply["choices"] == [{
        "index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": ANSWER, "reasoning_content": THOUGHT},
    }]
    assert reply["usage"]["total_tokens"] == 18


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("opened", [False, True])
async def test_thinking_is_separated_wherever_the_events_split_the_tags(rig, seed, opened):
    rig.manager.dice = random.Random(seed)
    if opened:  # the chat template already opened <think>
        rig.manager.thinking, rig.manager.text = True, REPLY.removeprefix("<think>")
    async with rig.post(ask(stream=True)) as answer:
        chunks, _ = await sse(answer)
    assert said(chunks) == (THOUGHT, ANSWER)


@pytest.mark.parametrize("stream", [True, False])
async def test_an_error_before_the_first_event_keeps_its_status(rig, stream):
    rig.manager.status = 429
    async with rig.post(ask(stream=stream)) as answer:
        assert answer.status == 429 and await answer.json() == {"error": "Too busy."}


@pytest.mark.parametrize("stream", [True, False])
async def test_an_error_event_that_comes_first_keeps_its_status(rig, stream):
    rig.manager.events = lambda seen: [{"error": "No model.", "status": 503}]
    async with rig.post(ask(stream=stream)) as answer:
        assert answer.status == 503 and await answer.json() == {"error": "No model."}


async def test_a_later_error_arrives_in_the_stream(rig):
    rig.manager.problem = "The line was lost."
    async with rig.post(ask(stream=True)) as answer:
        chunks, _ = await sse(answer)
    assert chunks[-1] == {"error": {"message": "The line was lost.", "code": 503}}
    async with rig.post() as answer:
        assert answer.status == 503


async def test_waiting_shows_as_comments(rig):
    events = rig.manager.events

    def with_waits(seen):
        out = events(seen)
        return [{"wait": True}, *out[:2], {"wait": True}, *out[2:]]

    rig.manager.events = with_waits
    async with rig.post(ask(stream=True)) as answer:
        chunks, comments = await sse(answer)
    assert comments == [": waiting for a machine"] * 2
    async with rig.post() as answer:
        assert (await answer.json())["choices"][0]["message"]["content"] == ANSWER


def arrived(asked: list[tuple[str, dict]], lengths: list[int], manager: FakeManager) -> None:
    """Every resume asked for exactly what had not arrived."""
    assert [path for path, _ in asked] == ["/chat"] + ["/resume"] * (len(asked) - 1)
    assert [body["seen"] for _, body in asked[1:]] == lengths
    assert all(body["chat"] == "abc" for _, body in asked[1:])


def whole_text(data: bytes) -> str:
    """The text of the events that arrived complete."""
    return "".join(json.loads(x).get("text", "") for x in data.split(b"\n")[:-1])


@pytest.mark.parametrize("seed", range(25))
async def test_a_cut_reply_is_resumed_with_nothing_lost_or_doubled(rig, seed):
    dice = random.Random(seed)
    cuts = [dice.randrange(90, 600) for _ in range(dice.randrange(1, 5))]
    made: list[bytes] = []
    events = rig.manager.events

    def remember(seen):
        out = events(seen)
        made.append(b"".join(json.dumps(e).encode() + b"\n" for e in out))
        return out

    rig.manager.events, rig.manager.cuts, rig.manager.dice = remember, list(cuts), dice
    async with rig.post(ask(stream=seed % 2 == 0)) as answer:
        if seed % 2 == 0:
            chunks, comments = await sse(answer)
            assert said(chunks) == (THOUGHT, ANSWER) and bool(comments) == (len(rig.manager.asked) > 1)
            assert sum("role" in c["choices"][0]["delta"] for c in chunks) == 1
        else:
            message = (await answer.json())["choices"][0]["message"]
            assert (message["reasoning_content"], message["content"]) == (THOUGHT, ANSWER)
    # A cut after the whole answer was sent needs no resume.
    used = [data[:cut] for data, cut in zip(made, cuts) if b'"end"' not in data[:cut].rpartition(b"\n")[0] + b"\n"]
    seen, lengths = 0, []
    for data in used:
        seen += len(whole_text(data))
        lengths.append(seen)
    arrived(rig.manager.asked, lengths, rig.manager)


async def test_a_cut_before_anything_arrived_asks_again(rig):
    rig.manager.cuts = [10]
    async with rig.post() as answer:
        assert (await answer.json())["choices"][0]["message"]["content"] == ANSWER
    assert [path for path, _ in rig.manager.asked] == ["/chat", "/chat"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("stream", [True, False])
async def test_a_manager_that_is_off_gives_503_at_once(rig, stream):
    rig.agent.manager_url = f"http://127.0.0.1:{free_port()}"
    started = time.monotonic()
    async with rig.post(ask(stream=stream)) as answer:
        assert answer.status == 503 and "does not answer" in (await answer.json())["error"]
    assert time.monotonic() - started < 2
    async with rig.post(ask(stream=stream, tools=[{}])) as answer:
        assert answer.status == 503


async def test_a_manager_that_never_comes_back_is_given_up(rig, monkeypatch):
    monkeypatch.setattr(member_api, "PATIENCE", 0.1)
    rig.manager.cuts = [200]
    async with rig.post(ask(stream=True)) as answer:
        first = await answer.content.readuntil(b"\n\n")
        rig.agent.manager_url = f"http://127.0.0.1:{free_port()}"
        rest = first + await answer.content.read()
    assert b'"code": 503' in rest and rest.endswith(b"data: [DONE]\n\n")


async def test_a_machine_that_is_not_accepted_gets_403(rig):
    for status in ("pending", "refused", "removed"):
        rig.agent.status = status
        for body in (ask(), ask(tools=[{}])):
            async with rig.post(body) as answer:
                assert answer.status == 403
    assert rig.manager.asked == []


TOOL_REPLY = b'data: {"tool_calls":[{"name":"\xe0\xa4\xa8"}]}\n\n' + bytes(range(256)) * 40 + b"data: [DONE]\n\n"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("body", [
    ask(tools=[{"type": "function", "function": {"name": "f"}}]),
    {"messages": [{"role": "user", "content": "hi"}, {"role": "tool", "content": "4", "tool_call_id": "1"}]},
])
async def test_requests_with_tools_pass_through_byte_for_byte(rig, stream, body):
    rig.manager.tool_reply = TOOL_REPLY
    async with rig.post({**body, "stream": stream}) as answer:
        assert answer.content_type == ("text/event-stream" if stream else "application/json")
        assert await answer.read() == TOOL_REPLY
    assert rig.manager.asked == [("/tools", {**body, "stream": stream})]


async def test_a_refused_tool_request_keeps_its_status(rig):
    rig.manager.status = 429
    async with rig.post(ask(tools=[{}])) as answer:
        assert answer.status == 429 and await answer.json() == {"error": "Too busy."}


async def test_a_tool_reply_that_is_cut_off_does_not_pass_as_whole(rig):
    rig.manager.tool_reply, rig.manager.tool_cut = b"data: half", True
    with pytest.raises(aiohttp.ClientError):
        async with rig.post(ask(tools=[{}], stream=True)) as answer:
            await answer.read()


@pytest.mark.parametrize("more", [{}, {"stream": True}, {"tools": [{}]}])
async def test_before_the_first_contact_with_the_manager_the_answer_is_in_words(rig, more):
    rig.agent.session = None
    async with rig.post(ask(**more)) as answer:
        assert answer.status == 503 and "manager" in (await answer.json())["error"]


async def test_a_waiting_tool_request_is_kept_awake_and_can_still_fail(rig):
    rig.manager.before, rig.manager.problem = [{"wait": True}, {"wait": True}], "No machine came back."
    async with rig.post(ask(tools=[{}])) as answer:  # a plain answer can still carry the right status
        assert answer.status == 503 and "No machine" in (await answer.json())["error"]
    async with rig.post(ask(tools=[{}], stream=True)) as answer:
        assert answer.status == 200
        text = await answer.text()
    assert text.count(": waiting") == 2 and "No machine came back." in text and text.endswith("data: [DONE]\n\n")


async def test_waiting_never_lands_inside_a_tool_reply(rig):
    rig.manager.before, rig.manager.tool_reply = [{"raw": "data: {"}, {"wait": True}], b"}\n\n"
    async with rig.post(ask(tools=[{}], stream=True)) as answer:
        assert await answer.read() == b"data: {}\n\n"


async def test_a_tool_reply_that_fails_half_way_does_not_pass_as_whole(rig):
    rig.manager.tool_reply, rig.manager.problem = b"data: half", "The machine left."
    for stream in (True, False):
        with pytest.raises(aiohttp.ClientError):
            async with rig.post(ask(tools=[{}], stream=stream)) as answer:
                await answer.read()


@pytest.mark.parametrize("body", [ask(stream=True), ask(), ask(stream=True, tools=[{}])])
async def test_a_program_that_gives_up_closes_the_managers_side(rig, body):
    rig.manager.hang, rig.manager.tool_reply = True, b"data: x\n\n"

    async def call():
        async with rig.post(body) as answer:
            await answer.read()

    task = asyncio.create_task(call())
    await asyncio.wait_for(rig.manager.hung.wait(), 3)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await asyncio.wait_for(rig.manager.abandoned.wait(), 2)


async def test_other_web_pages_are_kept_away(rig):
    port = rig.url.rsplit(":", 1)[1]
    for headers in ({"Host": f"evil.example:{port}"}, {"Origin": "http://evil.example"}, {"Origin": "null"}):
        async with rig.post(headers=headers) as answer:
            assert answer.status == 403, headers
        async with rig.program.get(rig.url + "/api/state", headers=headers) as answer:
            assert answer.status == 403, headers
    async with rig.post(headers={"Origin": rig.url, "Host": f"localhost:{port}"}) as answer:
        assert answer.status == 200
    assert len(rig.manager.asked) == 1


async def test_the_screen_and_the_model_list(rig):
    async with rig.program.get(rig.url + "/api/state") as answer:
        assert await answer.json() == {"pool": "Lab", "status": "accepted"}
    async with rig.post({"on": False}, "/api/share") as answer:
        assert answer.status == 403
    async with rig.post({"on": False}, "/api/share", headers={"X-Pool": "1"}) as answer:
        assert answer.status == 200 and rig.agent.shared == [False]
    async with rig.program.get(rig.url + "/v1/models") as answer:
        assert [m["id"] for m in (await answer.json())["data"]] == ["Tiny"]
    rig.agent.pool = {}
    async with rig.program.get(rig.url + "/v1/models") as answer:
        assert await answer.json() == {"object": "list", "data": []}
