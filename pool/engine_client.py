"""Asks one line's llama-server for text, through its encrypted link."""
import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable

import aiohttp

SILENT = 15.0  # seconds without a word before we ask whether the engine is still there
STALLED = 90.0  # longest pause between two words of a reply
READING = 1800.0  # longest wait for the first one: a long question takes its time on a slow machine
LARGEST = 100_000_000  # bytes in one answer
NONSENSE = "the engine's answer makes no sense"


class LineLost(Exception):
    """The line stopped answering. The chat can go on elsewhere."""


class Stuck(LineLost):
    """The engine is running but does no work any more."""


class BadRequest(Exception):
    """The request itself is wrong. The message is shown to the person."""


class EngineClient:
    """One line's llama-server, reached on a local port. The machine at the other end is not trusted to behave."""

    def __init__(self, session: aiohttp.ClientSession, port: int, key: str):
        self._session, self._base = session, f"http://127.0.0.1:{port}"
        self._headers = {"Authorization": f"Bearer {key}"}

    async def _patiently(self, work: Awaitable, longest: float):
        """Waits for the engine as long as it is well."""
        task, quiet = asyncio.ensure_future(work), 0.0
        try:
            while not (await asyncio.wait({task}, timeout=SILENT))[0]:
                quiet += SILENT
                if not await self.healthy():
                    raise LineLost("the engine does not answer")
                if quiet >= longest:
                    raise Stuck("the engine stopped working")
            return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    @contextlib.asynccontextmanager
    async def _post(self, path: str, body: dict):
        async def post():
            return await self._session.post(
                self._base + path, json=body, headers=self._headers, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=None),
            )

        try:
            async with await self._patiently(post(), READING) as answer:
                if answer.status != 200:
                    message = _message((await answer.content.read(100_000)).decode(errors="replace"))
                    # llama-server also answers 500 when a question does not fit the model's chat format.
                    ours = 400 <= answer.status < 500 or (answer.status == 500 and await self.healthy())
                    raise (BadRequest if ours else LineLost)(message)
                yield answer
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError, ValueError, RecursionError) as e:
            raise LineLost(str(e) or type(e).__name__) from e

    async def _part(self, path: str, body: dict, name: str, kind: type):
        """One value of the engine's JSON answer."""
        async with self._post(path, body) as answer:
            data = bytearray()
            async for chunk in self._chunks(answer):
                data += chunk
                if len(data) > LARGEST:
                    raise LineLost(NONSENSE)
        try:
            value = json.loads(data)[name]
        except (ValueError, TypeError, LookupError, RecursionError):
            value = None
        if not isinstance(value, kind):
            raise LineLost(NONSENSE)
        return value

    async def _chunks(self, answer: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
        while chunk := await self._patiently(answer.content.readany(), STALLED):
            yield chunk

    async def prompt(self, body: dict) -> str:
        """The conversation in the form the model was trained on."""
        return await self._part("/apply-template", body, "prompt", str)

    async def healthy(self) -> bool:
        try:
            async with self._session.get(
                self._base + "/health", timeout=aiohttp.ClientTimeout(total=5), allow_redirects=False
            ) as answer:
                return answer.status == 200
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
            return False

    async def tokens(self, text: str, start: bool = False) -> list[int]:
        """`start` is for the beginning of a prompt, where some models need a marker of their own."""
        question = {"content": text, "add_special": start, "parse_special": True}
        tokens = await self._part("/tokenize", question, "tokens", list)
        if not all(isinstance(t, int) and 0 <= t < 2**31 for t in tokens):
            raise LineLost(NONSENSE)
        return tokens

    async def write(self, body: dict) -> AsyncIterator[dict]:
        """Yields llama-server's events until the last one, which has stop=True."""
        async with self._post("/completion", body) as answer:
            async for data in _events(self._chunks(answer)):
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise LineLost(NONSENSE)
                if "error" in event:
                    error = event["error"] if isinstance(event["error"], dict) else {}
                    ours = error.get("code") in range(400, 500)
                    raise (BadRequest if ours else LineLost)(str(error.get("message", "engine error"))[:300])
                yield event
                if event.get("stop"):
                    return
        raise LineLost("the reply was cut off")

    async def raw(self, body: dict) -> AsyncIterator[bytes]:
        """llama-server's own chat endpoint, byte for byte."""
        async with self._post("/v1/chat/completions", body) as answer:
            async for chunk in self._chunks(answer):
                yield chunk


def _message(text: str) -> str:
    try:
        return str(json.loads(text)["error"]["message"])[:1000]
    except (ValueError, KeyError, TypeError):
        return text[:300] or "engine error"


async def _events(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    rest = b""
    async for chunk in chunks:
        *lines, rest = (rest + chunk).split(b"\n")
        if len(rest) > 1_000_000:
            raise LineLost(NONSENSE)
        for line in lines:
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                yield line[6:]
