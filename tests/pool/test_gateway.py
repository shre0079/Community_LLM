import asyncio
import contextlib
import random

import pytest

from pool.desk import Desk, ServingLine
from pool.engine_client import BadRequest, LineLost, Stuck
from pool.gateway import Gateway
from pool.store import Store

LETTERS = "ab नम👋<é"
ALPHABET = LETTERS.encode()


class FakeEngine:
    """Behaves like llama-server: a reply depends on every token before it, and letters span several tokens."""

    def __init__(self, fail_after=None, pace=0.0, length=80):
        self.fail_after, self.pace, self.length, self.requests = fail_after, pace, length, []

    async def healthy(self):
        return True

    async def prompt(self, body):
        return "".join(m["content"] for m in body["messages"])

    async def tokens(self, text, start=False):
        return list(text.encode())

    @staticmethod
    def letter(tokens):
        return random.Random(bytes(tokens)).choice(LETTERS)

    async def write(self, body):
        self.requests.append(body)
        tokens, held, count = list(body["prompt"]), "", 0
        assert all(0 <= t < 256 for t in tokens)
        bytes(tokens).decode()  # a prompt with half a letter would be garbled
        start = tokens.index(ord("|")) + 1
        while len(tokens) - start < self.length:
            letter = self.letter(tokens)
            for i, byte in enumerate(letter.encode()):
                tokens.append(byte)
                count += 1
                await asyncio.sleep(self.pace)
                if self.fail_after is not None and count >= self.fail_after:
                    self.fail_after = None
                    raise LineLost("unplugged")
                if body["n_predict"] == count:
                    yield {"stop": True, "stop_type": "limit"}
                    return
            held += letter
            wait = letter == "<"  # as if "<" might begin a stop word
            yield {"content": "" if wait else held, "tokens": [byte], "tokens_predicted": count, "stop": False}
            held = held if wait else ""
        yield {"content": held, "tokens": [0], "tokens_predicted": count + 1, "stop": False}
        yield {"content": "", "tokens": [], "tokens_predicted": count + 1, "stop": True, "stop_type": "eos",
               "timings": {"predicted_n": count, "predicted_per_token_ms": 5}}


def line(number, engine=None, **kw):
    return ServingLine(number, engine or FakeEngine(), **{"model": "m", "ctx": 1000, "ms": 10, "read_ms": 1, **kw})


@pytest.fixture
def gate(tmp_path):
    gate = Gateway(Store(tmp_path), Desk("m"))
    gate.recheck_s = 0.01
    return gate


def ask(text="hello|", **kw):
    return {"messages": [{"role": "user", "content": text}], **kw}


async def reply(gate, body=None, on_text=None, member="me"):
    chat, out = await gate.start(member, body or ask()), ""
    async for text in gate.write(chat):
        out += text
        if on_text:
            on_text(chat, out)
    return out


async def test_reply_and_record(gate):
    gate.desk.open(line(1), 1)
    text = await reply(gate)
    assert len(text.encode()) >= 80
    assert gate.chats == {}


@pytest.mark.parametrize("seed", range(40))
async def test_any_crash_leaves_the_same_reply(tmp_path, seed):
    calm = Gateway(Store(tmp_path / "calm"), Desk("m"))
    calm.desk.open(line(1), 1)
    whole = await reply(calm)
    dice = random.Random(seed)
    rough = Gateway(Store(tmp_path / "rough"), Desk("m"))
    for n in range(1, 5):
        rough.desk.open(line(n, FakeEngine(dice.randrange(1, 60))), 1)
    seen = []
    assert await reply(rough, on_text=lambda chat, out: seen.append(chat)) == whole
    record = rough.store.chat(seen[0].id)
    assert "".join(text for _, text in record.pieces) == whole
    assert record.finished == "stop"


@pytest.mark.parametrize("seed", range(20))
async def test_token_limit_counts_across_moves(tmp_path, seed):
    dice = random.Random(seed)
    limit = dice.randrange(1, 60)
    calm, rough = (Gateway(Store(tmp_path / n), Desk("m")) for n in ("calm", "rough"))
    calm.desk.open(line(1), 1)
    rough.desk.open(line(1, FakeEngine(dice.randrange(1, 40))), 1)
    rough.desk.open(line(2, FakeEngine(dice.randrange(1, 40))), 1)
    assert await reply(rough, ask(max_tokens=limit)) == await reply(calm, ask(max_tokens=limit))


async def test_chat_waits_for_a_line_when_all_are_lost(gate):
    gate.desk.open(line(1, FakeEngine(20)), 1)
    states = []

    def watch(chat, _):
        states.append(chat.state)
        if len(states) == 1:
            gate.desk.close(1)
            asyncio.get_running_loop().call_later(0.1, lambda: gate.desk.open(line(2), 1))

    whole = await reply(gate, on_text=watch)
    calm_engine = FakeEngine()
    gate.desk.open(line(3, calm_engine), 1)
    assert whole == await reply(gate)


async def test_a_leaving_line_hands_its_chat_over(gate):
    one, two = line(1), line(2, ms=20)
    gate.desk.open(one, 1)
    gate.desk.open(two, 1)
    whole = await reply(gate)
    lines = []

    def watch(chat, out):
        lines.append(chat.line_id)
        one.leaving = len(out) > 10

    assert await reply(gate, on_text=watch) == whole
    assert lines[0] == 1 and lines[-1] == 2


async def test_a_leaving_line_keeps_its_chat_if_there_is_nowhere_to_go(gate):
    one = line(1)
    gate.desk.open(one, 1)
    whole = await reply(gate)

    def watch(chat, out):
        one.leaving = True

    assert await reply(gate, on_text=watch) == whole


async def test_a_reply_that_keeps_failing_ends_with_a_reason(gate):
    class Broken(FakeEngine):
        async def write(self, body):
            raise LineLost("no memory")
            yield

    gate.desk.open(line(1, Broken()), 1)
    with pytest.raises(LineLost, match="no memory"):
        await reply(gate)
    assert gate.desk.lines[1].seats[0].member_id is None


async def test_a_line_that_failed_is_not_offered_until_it_answers(gate):
    class Dead(FakeEngine):
        async def healthy(self):
            return False

    gate.desk.open(line(1, Dead(20)), 1)
    gate.desk.open(line(2, ms=50), 1)
    first = await reply(gate)
    assert gate.desk.lines[1].down
    assert (await gate.desk.any_line()).id == 2
    assert await reply(gate) == first
    gate.desk.lines[1].engine.__class__ = FakeEngine
    await asyncio.sleep(0.05)
    assert not gate.desk.lines[1].down


async def test_format_rules_start_again_and_hide_what_was_shown(gate):
    gate.desk.open(line(1), 1)
    whole = await reply(gate, ask(grammar="x"))
    gate.desk.close(1)
    second = FakeEngine()
    gate.desk.open(line(2, FakeEngine(30)), 1)
    gate.desk.open(line(3, second, ms=50), 1)
    assert await reply(gate, ask(grammar="x")) == whole
    assert second.requests[0]["prompt"] == list(b"hello|")


async def test_format_rules_say_so_if_the_second_try_differs(gate):
    class Other(FakeEngine):
        letter = staticmethod(lambda tokens: "z")

    gate.desk.open(line(1, FakeEngine(40)), 1)
    gate.desk.open(line(2, Other(), ms=50), 1)
    with pytest.raises(BadRequest, match="ask again"):
        await reply(gate, ask(response_format={"type": "json_object"}))


@pytest.mark.parametrize("cut", [1, 7, 25])
async def test_a_member_who_lost_the_connection_gets_the_rest(tmp_path, cut):
    gate = Gateway(Store(tmp_path), Desk("m"))
    gate.desk.open(line(1), 1)
    whole = await reply(gate)
    chat, out = await gate.start("me", ask()), ""
    async with contextlib.aclosing(gate.write(chat)) as pieces:
        async for text in pieces:
            out += text
            if len(out) >= cut:
                break
    gate.store.close()
    again = Gateway(Store(tmp_path), Desk("m"))  # the manager app was restarted
    again.desk.open(line(1), 1)
    assert await again.resume("someone else", chat.id) is None
    back = await again.resume("me", chat.id)
    assert back.text == out
    async for text in again.write(back):
        out += text
    assert out == whole


async def test_resuming_stops_the_old_reply_first(gate):
    gate.desk.open(line(1, FakeEngine(pace=0.002)), 1)
    chat, old = await gate.start("me", ask()), []

    async def read():
        async for text in gate.write(chat):
            old.append(text)

    task = asyncio.create_task(read())
    while len(old) < 3:
        await asyncio.sleep(0.005)
    back = await gate.resume("me", chat.id)
    await task
    rest = [text async for text in gate.write(back)]
    gate.desk.lines[1].engine.pace = 0
    assert back.text == await reply(gate)
    assert rest


async def test_leaving_the_page_frees_the_seat(gate):
    gate.desk.open(line(1), 1)
    chat = await gate.start("me", ask())
    pieces = gate.write(chat)
    await anext(pieces)
    await pieces.aclose()
    assert gate.desk.lines[1].seats[0].member_id is None
    assert gate.chats == {}


@pytest.mark.parametrize("body, words", [
    ({}, "no messages"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "text only"),
    (ask(max_tokens="many"), "whole number"),
    (ask(max_completion_tokens=-2), "whole number"),
    (ask(n=3), "one reply at a time"),
    (ask(logprobs=True), "without logprobs"),
    (ask("x" * 2000 + "|"), "Start a new chat"),
])
async def test_bad_requests_are_explained(gate, body, words):
    gate.desk.open(line(1), 1)
    with pytest.raises(BadRequest, match=words):
        await gate.start("me", body)
    assert gate.chats == {}


async def test_without_a_model_there_is_nothing_to_wait_for(tmp_path):
    gate = Gateway(Store(tmp_path), Desk())
    with pytest.raises(LineLost, match="No model is running"):
        await gate.start("ann", ask("hello"))


async def test_a_reply_is_not_continued_by_another_model(gate):
    gate.desk.open(line(1), 1)
    chat = await gate.start("ann", ask())
    gate.desk.close(1)
    gate.desk.open(line(2, model="other"), 1)
    asyncio.get_running_loop().call_later(0.02, gate.desk.use, "other")
    with pytest.raises(BadRequest, match="changed the model"):
        async for _ in gate.write(chat):
            pass


async def test_a_private_chat_never_waits_for_trust_that_nobody_has(gate):
    gate.desk.open(line(1), 1)
    with pytest.raises(BadRequest, match="trusted"):
        await gate.start("ann", ask(private=True))
    gate.desk.open(line(2, trusted=True, ms=99), 1)
    chat = await gate.start("ann", ask(private=True))
    async for _ in gate.write(chat):
        assert chat.line_id == 2


async def test_an_engine_builds_only_on_the_same_members_chats(gate):
    engine = FakeEngine()
    gate.desk.open(line(1, engine), 1)
    for member in ("ann", "ann", "bob", "ann"):
        chat = await gate.start(member, ask())
        async for _ in gate.write(chat):
            pass
    assert [r["cache_prompt"] for r in engine.requests] == [False, True, False, False]


async def test_a_request_that_the_engine_refused_does_not_open_the_last_members_chat(gate):
    class Picky(FakeEngine):
        async def write(self, body):
            if "grammar" in body:
                self.requests.append(body)
                raise BadRequest("this grammar makes no sense")
            async for event in super().write(body):
                yield event

    engine = Picky()
    gate.desk.open(line(1, engine), 1)
    for member, more in (("ann", {}), ("eve", {"grammar": "x"}), ("eve", {}), ("eve", {})):
        chat = await gate.start(member, ask(**more))
        with contextlib.suppress(BadRequest):
            async for _ in gate.write(chat):
                pass
    assert [r["cache_prompt"] for r in engine.requests] == [False, False, False, True]


@pytest.mark.parametrize("given", [{}, {"max_tokens": None}, {"max_tokens": -1}, {"max_completion_tokens": None}])
async def test_ways_to_say_no_limit(gate, given):
    engine = FakeEngine()
    gate.desk.open(line(1, engine), 1)
    await reply(gate, ask(**given))
    assert engine.requests[0]["n_predict"] == -1


async def test_a_reply_with_a_format_does_not_think_first(gate):
    class Thinker(FakeEngine):
        asked = None

        async def prompt(self, body):
            self.asked = body
            return await super().prompt(body) + "<think>"

    engine = Thinker()
    gate.desk.open(line(1, engine), 1)
    chat = await gate.start("ann", ask(response_format={"type": "json_object"}))
    assert engine.asked["chat_template_kwargs"] == {"enable_thinking": False} and not chat.request["thinking"]
    chat = await gate.start("ann", ask())
    assert "chat_template_kwargs" not in engine.asked and chat.request["thinking"]


@pytest.mark.parametrize("event", [
    {"tokens_predicted": 10**9, "tokens": [1], "content": "a"},
    {"tokens_predicted": 1, "tokens": [2**40], "content": "a"},
    {"tokens_predicted": 1, "tokens": "a", "content": "a"},
    {"tokens_predicted": "1", "tokens": [1], "content": "a"},
    {"tokens_predicted": 1, "tokens": [1], "content": None},
    {"tokens_predicted": 1, "tokens": [1] * 1000, "content": "a"},
    {},
])
async def test_an_engine_that_sends_nonsense_loses_the_chat(gate, event):
    class Odd(FakeEngine):
        async def write(self, body):
            yield event

    gate.recheck_s = 60
    gate.desk.open(line(1, Odd()), 1)
    gate.desk.open(line(2, ms=30), 1)
    chat = await gate.start("ann", ask())
    text = "".join([t async for t in gate.write(chat)])
    assert text and chat.line_id == 2 and chat.moves == 1 and gate.desk.lines[1].down


async def test_an_engine_cannot_write_more_than_a_chat_can_hold(gate):
    class Endless(FakeEngine):
        async def write(self, body):
            for n in range(1, 10**6):
                yield {"tokens_predicted": n * 200, "tokens": [1], "content": "a"}

    gate.recheck_s = 60
    gate.desk.open(line(1, Endless()), 1)
    gate.desk.open(line(2, ms=30), 1)
    chat = await gate.start("ann", ask())
    async for _ in gate.write(chat):
        pass
    assert chat.finish and chat.moves == 1 and not gate.desk.lines[2].down  # the next machine is not blamed


async def test_a_reply_that_fills_the_chat_ends_as_too_long(gate):
    gate.desk.open(line(1, FakeEngine(12), ctx=10), 1)
    chat = await gate.start("ann", ask())
    text = "".join([t async for t in gate.write(chat)])
    assert text and chat.finish == "length" and chat.moves == 1


async def test_a_stuck_line_is_marked_and_not_asked_again(gate):
    class Hung(FakeEngine):
        async def write(self, body):
            raise Stuck("hung")
            yield

    gate.desk.open(line(1, Hung()), 1)
    gate.desk.open(line(2, ms=30), 1)
    chat = await gate.start("ann", ask())
    async for _ in gate.write(chat):
        pass
    await asyncio.sleep(0.05)
    first = gate.desk.lines[1]
    assert chat.line_id == 2 and first.stuck and first.down and not gate._checks


class ToolEngine(FakeEngine):
    """Answers requests with tools: with `before` pieces, and then the end or a failure."""

    def __init__(self, before=(b"a", b"b"), fails=False):
        super().__init__()
        self.before, self.fails, self.read = before, fails, []

    async def prompt(self, body):
        self.read.append(body)
        return await super().prompt(body)

    async def raw(self, body):
        self.requests.append(body)
        for piece in self.before:
            yield piece
        if self.fails:
            raise LineLost("unplugged")


TOOL = {"type": "function", "function": {"name": "f"}}


async def test_tools_choose_a_seat_by_what_it_has_read(gate):
    engine = ToolEngine()
    gate.desk.open(line(1, engine), 2)
    body = ask(tools=[TOOL], model="x", private=False, id_slot=7, temperature=0)
    for _ in range(2):
        assert [c async for c in gate.tools("ann", body)] == [b"a", b"b"]
    assert engine.read[0] == {"messages": body["messages"], "tools": [TOOL]}
    one, two = engine.requests
    assert one == {"messages": body["messages"], "tools": [TOOL], "temperature": 0, "id_slot": one["id_slot"], "cache_prompt": False}
    assert two["id_slot"] == one["id_slot"] and two["cache_prompt"]
    assert not gate.chats


async def test_a_tool_request_that_is_too_long_is_explained(gate):
    gate.desk.open(line(1, ToolEngine()), 1)
    with pytest.raises(BadRequest, match="Start a new chat"):
        [c async for c in gate.tools("ann", ask("x" * 2000, tools=[TOOL]))]
    assert not gate.chats


async def test_a_tool_request_moves_only_before_its_first_word(gate):
    gate.recheck_s = 60
    gate.desk.open(line(1, ToolEngine((), fails=True)), 1)
    gate.desk.open(line(2, ToolEngine(), ms=30), 1)
    assert [c async for c in gate.tools("ann", ask(tools=[TOOL]))] == [b"a", b"b"]
    gate.desk.close(2)
    gate.desk.open(line(3, ToolEngine((b"a",), fails=True)), 1)
    with pytest.raises(LineLost, match="Please ask again"):
        [c async for c in gate.tools("ann", ask(tools=[TOOL]))]


async def test_empty_tool_arguments_are_filled_in(gate):
    engine = ToolEngine()
    gate.desk.open(line(1, engine), 1)
    calls = [{"function": {"name": "f", "arguments": given}} for given in ("", None, '{"a": 1}')]
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": calls}]
    [c async for c in gate.tools("ann", {"messages": messages, "tools": [TOOL]})]
    sent = engine.requests[0]["messages"][1]["tool_calls"]
    assert [c["function"]["arguments"] for c in sent] == ["{}", "{}", '{"a": 1}']
