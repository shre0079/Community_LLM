import asyncio
import contextlib
import random

import pytest

from pool.desk import Desk, ServingLine
from pool.engine_client import BadRequest, LineLost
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
        tokens, prompt, held, count = list(body["prompt"]), len(body["prompt"]), "", 0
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
    (ask("x" * 2000 + "|"), "Start a new chat"),
])
async def test_bad_requests_are_explained(gate, body, words):
    gate.desk.open(line(1), 1)
    with pytest.raises(BadRequest, match=words):
        await gate.start("me", body)
    assert gate.chats == {}


async def test_without_a_model_there_is_nothing_to_wait_for(tmp_path):
    gate = Gateway(Store(tmp_path), Desk())
    with pytest.raises(LineLost, match="not started a model"):
        await gate.start("ann", ask("hello"))


async def test_a_reply_is_not_continued_by_another_model(gate):
    gate.desk.open(line(1), 1)
    chat = await gate.start("ann", ask())
    gate.desk.close(1)
    gate.desk.open(line(2, model="other"), 1)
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
