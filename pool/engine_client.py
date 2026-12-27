"""Asks one line's llama-server for text, through its encrypted link."""
import asyncio
import contextlib
import json
from collections.abc import AsyncIterator

import aiohttp


class LineLost(Exception):
    """The line stopped answering. The chat can go on elsewhere."""


class BadRequest(Exception):
    """The request itself is wrong. The message is shown to the person."""


class EngineClient:
    """One line's llama-server, reached on a local port."""

    def __init__(self, session: aiohttp.ClientSession, port: int, key: str):
        self._session, self._base = session, f"http://127.0.0.1:{port}"
        self._headers = {"Authorization": f"Bearer {key}"}

    @contextlib.asynccontextmanager
    async def _post(self, path: str, body: dict):
        try:
            async with self._session.post(
                self._base + path, json=body, headers=self._headers, timeout=aiohttp.ClientTimeout(total=None)
            ) as answer:
                if answer.status >= 400:
                    text = await answer.text()
                    raise (BadRequest if answer.status < 500 else LineLost)(_message(text))
                yield answer
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as e:
            raise LineLost(str(e) or type(e).__name__) from e

    async def _ask(self, path: str, body: dict) -> dict:
        async with self._post(path, body) as answer:
            return await answer.json()

    async def prompt(self, body: dict) -> str:
        """The conversation in the form the model was trained on."""
        return (await self._ask("/apply-template", body))["prompt"]

    async def healthy(self) -> bool:
        try:
            async with self._session.get(self._base + "/health", timeout=aiohttp.ClientTimeout(total=5)) as answer:
                return answer.status == 200
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
            return False

    async def tokens(self, text: str, start: bool = False) -> list[int]:
        """`start` is for the beginning of a prompt, where some models need a marker of their own."""
        return (await self._ask("/tokenize", {"content": text, "add_special": start, "parse_special": True}))["tokens"]

    async def write(self, body: dict) -> AsyncIterator[dict]:
        """Yields llama-server's events until the last one, which has stop=True."""
        async with self._post("/completion", body) as answer:
            async for data in _events(answer):
                event = json.loads(data)
                if "error" in event:
                    code = event["error"].get("code", 500)
                    raise (BadRequest if code < 500 else LineLost)(event["error"].get("message", "engine error"))
                yield event
                if event.get("stop"):
                    return
        raise LineLost("the reply was cut off")

    async def raw(self, body: dict) -> AsyncIterator[bytes]:
        """llama-server's own chat endpoint, byte for byte."""
        async with self._post("/v1/chat/completions", body) as answer:
            async for chunk in answer.content.iter_any():
                yield chunk


def _message(text: str) -> str:
    try:
        return json.loads(text)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return text[:300] or "engine error"


async def _events(answer: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
    rest = b""
    async for chunk in answer.content.iter_any():
        *lines, rest = (rest + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                yield line[6:]
