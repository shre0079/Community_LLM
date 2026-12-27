"""Runs chats: gives each one a seat on a line, saves every token, and moves it when a line is lost."""
import asyncio
import contextlib
import random
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from pool.desk import Desk, Seat, ServingLine
from pool.engine_client import NONSENSE, BadRequest, EngineClient, LineLost, Stuck
from pool.store import Store

MOVES_LIMIT = 6
LONGEST_JUMP = 256  # tokens that may arrive at once
TOOL_PARTS = ("messages", "tools", "tool_choice", "parallel_tool_calls", "chat_template_kwargs")
UNKNOWN = -1  # stands for a token whose ID llama-server did not tell us
PASS_ON = (
    "temperature", "top_p", "top_k", "min_p", "typical_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
    "seed", "stop", "logit_bias", "grammar", "json_schema",
)


@dataclass(eq=False)
class Chat:
    id: str
    member_id: str
    request: dict
    prompt: list[int] = field(default_factory=list)
    pieces: list[tuple[list[int], str]] = field(default_factory=list)
    state: str = "waiting"  # waiting, reading, writing
    line_id: int | None = None
    moves: int = 0
    finish: str | None = None
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def text(self) -> str:
        return "".join(text for _, text in self.pieces)

    @property
    def tokens(self) -> list[int]:
        return self.prompt + [t for tokens, _ in self.pieces for t in tokens]

    @property
    def written(self) -> int:
        return sum(len(tokens) for tokens, _ in self.pieces)


class Gateway:
    def __init__(self, store: Store, desk: Desk, clock: Callable[[], float] = time.monotonic):
        self.store, self.desk, self._clock = store, desk, clock
        self.chats: dict[str, Chat] = {}
        self.recheck_s = 0.5
        self._checks: set[asyncio.Task] = set()

    def _doubt(self, line: ServingLine, why: LineLost) -> None:
        """Offers a line that failed to nobody until it answers again. One that is stuck gets replaced."""
        line.stuck = line.stuck or isinstance(why, Stuck)
        if not line.down:
            line.down, line.down_since = True, self._clock()
            task = asyncio.create_task(self._recheck(line))
            self._checks.add(task)
            task.add_done_callback(self._checks.discard)

    async def _recheck(self, line: ServingLine) -> None:
        while self.desk.lines.get(line.id) is line and not line.stuck:
            await asyncio.sleep(self.recheck_s)
            if await line.engine.healthy():
                line.down = False
                self.desk.changed()
                return

    async def start(self, member_id: str, body: dict) -> Chat:
        """Checks a request and turns it into tokens. Waits until some line is there to do it."""
        request = _engine_request(body)
        chat = Chat(uuid.uuid4().hex, member_id, request)
        self.chats[chat.id] = chat
        try:
            conversation = {k: body[k] for k in ("messages", "chat_template_kwargs") if body.get(k) is not None}
            if _has_format(request):  # a format rule applies from the first word on, so there is no room for thinking
                conversation["chat_template_kwargs"] = {"enable_thinking": False, **conversation.get("chat_template_kwargs", {})}
            await self._read_request(chat, conversation)
            self.store.chat_start(chat.id, member_id, chat.prompt, request)
            return chat
        except BaseException:
            self.forget(chat)
            raise

    def forget(self, chat: Chat) -> None:
        """The chat is over, or nobody receives it any more."""
        if self.chats.get(chat.id) is chat:
            del self.chats[chat.id]
        chat.ended.set()

    async def _read_request(self, chat: Chat, conversation: dict) -> None:
        """Fills in the prompt, asking any line."""
        for _ in range(MOVES_LIMIT):
            line = await self.desk.any_line(chat.request["private"])
            try:
                prompt = await line.engine.prompt(conversation)
                chat.prompt = await line.engine.tokens(prompt, start=True)
            except LineLost as e:
                self._doubt(line, e)
                continue
            chat.request["thinking"] = prompt.rstrip().endswith("<think>") and not _has_format(chat.request)
            chat.request["model"] = line.model
            if len(chat.prompt) >= line.ctx:
                raise BadRequest(
                    f"This chat is {len(chat.prompt):,} tokens long and the pool is set to {line.ctx:,}. "
                    "Start a new chat, or ask the manager for a longer chat length."
                )
            return
        raise LineLost("No line could answer.")

    async def resume(self, member_id: str, chat_id: str) -> Chat | None:
        """Picks up a chat after its member lost the connection, even if this app was restarted."""
        if running := self.chats.get(chat_id):
            if running.member_id != member_id:
                return None
            running.stopped.set()
            await running.ended.wait()
        record = self.store.chat(chat_id)
        if not record or record.member_id != member_id:
            return None
        chat = Chat(record.id, member_id, record.request, record.prompt, record.pieces, finish=record.finished)
        self.chats[chat.id] = chat
        return chat

    async def write(self, chat: Chat) -> AsyncIterator[str]:
        """Yields the reply's text piece by piece, across as many lines as it takes."""
        try:
            while not chat.finish:
                chat.state, chat.line_id = "waiting", None
                seat = await self.desk.take(chat.member_id, chat.tokens, chat.request["private"], chat.request["model"])
                try:
                    chat.line_id, chat.state = seat.line.id, "reading"
                    async with contextlib.aclosing(self._write_on(seat, chat)) as pieces:
                        async for text in pieces:
                            yield text
                    if chat.stopped.is_set():
                        return
                except LineLost as e:
                    if not seat.line.leaving:
                        self._doubt(seat.line, e)
                    chat.moves += 1
                    if chat.moves > MOVES_LIMIT:
                        raise LineLost(f"This reply was stopped after {chat.moves} lines failed: {e}") from e
                finally:
                    self.desk.give_back(seat, chat.tokens)
            self.store.chat_finish(chat.id, chat.finish)
        finally:
            self.forget(chat)

    async def _write_on(self, seat: Seat, chat: Chat) -> AsyncIterator[str]:
        line, started = seat.line, self._clock()
        # Drop tokens at the end whose text the engine was still holding back. They are written again.
        while chat.pieces and not chat.pieces[-1][1]:
            chat.pieces.pop()
        constrained = _has_format(chat.request)
        # A format rule starts from the beginning on a new line, so such a reply is written again and compared.
        shown = chat.text if constrained else ""
        if constrained:
            chat.pieces = []
        self.store.chat_keep(chat.id, len(chat.pieces))
        tokens = await _all_tokens(chat, line.engine)
        limit = chat.request["limit"]
        written = base = chat.written
        left = -1 if limit is None else limit - base
        room = line.ctx - len(tokens)
        if left == 0 or room <= 0:
            chat.finish = "length"
            return
        request = {
            **chat.request["engine"], "prompt": tokens, "n_predict": left, "id_slot": seat.number,
            "stream": True, "return_tokens": True, "cache_prompt": seat.may_build_on(chat.member_id),
        }
        async with contextlib.aclosing(line.engine.write(request)) as events:
            async for event in events:
                seat.owner = chat.member_id
                if event.get("stop"):
                    line.measure(event.get("timings", {}))
                    chat.finish = "length" if event.get("stop_type") == "limit" else "stop"
                    return
                if chat.state != "writing":
                    chat.state = "writing"
                    if not chat.moves:
                        line.first_word_ms = (self._clock() - started) * 1000
                # llama-server skips the token IDs of half-finished letters. A jump in the count shows it.
                count, ids, text = _checked(event)
                new = base + count - written
                if new < 1:
                    continue
                if new > LONGEST_JUMP or count > room + LONGEST_JUMP:
                    raise LineLost(NONSENSE)
                written += new
                ids = ids if new == 1 else [UNKNOWN] * new
                chat.pieces.append((ids, text))
                self.store.chat_append(chat.id, ids, text)
                if shown and text:
                    if not (text.startswith(shown) or shown.startswith(text)):
                        raise BadRequest("The machine writing this left, and the reply could not be continued. Please ask again.")
                    text, shown = text[len(shown):], shown[len(text):]
                if text:
                    yield text
                if chat.stopped.is_set():
                    return
                if line.leaving and self.desk.elsewhere(line, chat.request["private"]):
                    raise LineLost("the machine is leaving")

    async def tools(self, member_id: str, body: dict) -> AsyncIterator[bytes]:
        """Requests with tools use llama-server's own format. They can start again, but not continue half-way."""
        chat = Chat(uuid.uuid4().hex, member_id, {"private": bool(body.get("private")), "engine": {}})
        body = {k: v for k, v in body.items() if k not in ("private", "id_slot", "model")} | {"messages": _messages(body)}
        self.chats[chat.id] = chat
        started = False
        try:
            await self._read_request(chat, {k: body[k] for k in TOOL_PARTS if body.get(k) is not None})
            while True:
                seat = await self.desk.take(member_id, chat.prompt, chat.request["private"], chat.request["model"])
                chat.line_id, chat.state = seat.line.id, "writing"
                request = {**body, "id_slot": seat.number, "cache_prompt": seat.may_build_on(member_id)}
                try:
                    async with contextlib.aclosing(seat.line.engine.raw(request)) as chunks:
                        async for chunk in chunks:
                            started, seat.owner = True, member_id
                            yield chunk
                    return
                except LineLost as e:
                    self._doubt(seat.line, e)
                    chat.moves += 1
                    if started or chat.moves > MOVES_LIMIT:
                        raise LineLost("The machine writing this left. Please ask again.") from None
                finally:
                    self.desk.give_back(seat, chat.prompt)
        finally:
            self.forget(chat)


def _checked(event: dict) -> tuple[int, list[int], str]:
    """The parts of an engine's event that we use. They come from another person's machine."""
    count, ids, text = event.get("tokens_predicted"), event.get("tokens"), event.get("content")
    if not (
        isinstance(count, int) and isinstance(text, str) and isinstance(ids, list)
        and len(ids) <= LONGEST_JUMP and all(isinstance(i, int) and 0 <= i < 2**31 for i in ids)
    ):
        raise LineLost(NONSENSE)
    return count, ids, text


async def _all_tokens(chat: Chat, engine: EngineClient) -> list[int]:
    """The chat so far, with the IDs llama-server skipped worked out from the text."""
    tokens, held = list(chat.prompt), []
    for ids, text in chat.pieces:
        if not text:
            held += ids
            continue
        # The text of a piece includes that of the tokens held back before it.
        tokens += await engine.tokens(text) if UNKNOWN in ids else held + ids
        held = []
    return tokens + held


def _has_format(request: dict) -> bool:
    return "grammar" in request["engine"] or "json_schema" in request["engine"]


def _messages(body: dict) -> list[dict]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("The request has no messages.")
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
            raise BadRequest("This pool's model reads text only.")
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and not function.get("arguments"):
                function["arguments"] = "{}"  # some editors leave it empty, and chat formats stumble over that
    return messages


def _limit(body: dict) -> int | None:
    """The most tokens a reply may have. Clients say "no limit" by leaving it out, with null or with -1."""
    given = body.get("max_completion_tokens")
    given = body.get("max_tokens") if given is None else given
    if given is None or given == -1:
        return None
    if not isinstance(given, int) or isinstance(given, bool) or given < 0:
        raise BadRequest("max_tokens must be a whole number.")
    return given


def _engine_request(body: dict) -> dict:
    """The parts of an OpenAI-style request that llama-server's /completion understands."""
    _messages(body)
    if body.get("n") not in (None, 1) or body.get("logprobs"):
        raise BadRequest("This pool writes one reply at a time, without logprobs.")
    engine = {k: body[k] for k in PASS_ON if body.get(k) is not None}
    if isinstance(engine.get("stop"), str):
        engine["stop"] = [engine["stop"]]
    engine.setdefault("seed", random.randrange(2**31))
    wanted = body.get("response_format") or {}
    if wanted.get("type") == "json_object":
        engine["json_schema"] = {"type": "object"}
    elif wanted.get("type") == "json_schema":
        engine["json_schema"] = (wanted.get("json_schema") or {}).get("schema") or {"type": "object"}
    return {"engine": engine, "limit": _limit(body), "private": bool(body.get("private"))}
