"""Questions and answers between the manager and a machine, over one WebSocket."""
import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable

import aiohttp

log = logging.getLogger("pool")


class RemoteError(Exception):
    """The other side tried and failed. The message says why."""


class LinkClosed(ConnectionError):
    """The connection ended before an answer came."""


class Link:
    """`handlers` answer the other side's questions by name; `heard` receives its news."""

    def __init__(self, ws, handlers: dict[str, Callable[..., Awaitable]], heard: Callable[[str, dict], None]):
        self._ws, self._handlers, self._heard = ws, handlers, heard
        self._answers: dict[int, asyncio.Future] = {}
        self._tasks: set[asyncio.Task] = set()
        self._next = 0
        self.closed = False

    async def ask(self, question: str, timeout: float = 30, **details):
        if self.closed:
            raise LinkClosed("not connected")
        self._next += 1
        number = self._next
        answer = self._answers[number] = asyncio.get_running_loop().create_future()
        try:
            await self._send({"ask": question, "n": number, "details": details})
            return await asyncio.wait_for(answer, timeout)
        except asyncio.TimeoutError:
            raise RemoteError(f"no answer to {question} within {timeout:.0f} seconds") from None
        finally:
            self._answers.pop(number, None)

    async def tell(self, news: str, **details) -> None:
        """Sends news. Nobody waits for it, so a closed connection is not an error."""
        with contextlib.suppress(LinkClosed):
            await self._send({"tell": news, "details": details})

    async def run(self) -> None:
        """Handles messages until the connection ends."""
        try:
            async for message in self._ws:
                if message.type == aiohttp.WSMsgType.TEXT:
                    self._take(json.loads(message.data))
        except (ConnectionError, aiohttp.ClientError) as e:  # for example a pong that cannot be sent any more
            log.info("the connection broke: %s", e)
        finally:
            self.closed = True
            for answer in self._answers.values():
                if not answer.done():
                    answer.set_exception(LinkClosed("the connection ended"))
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def close(self) -> None:
        await self._ws.close()

    def _take(self, message: dict) -> None:
        if "ask" in message:
            task = asyncio.create_task(self._reply(message))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        elif "tell" in message:
            self._heard(message["tell"], message["details"])
        elif (answer := self._answers.get(message.get("n"))) and not answer.done():
            if "error" in message:
                answer.set_exception(RemoteError(message["error"]))
            else:
                answer.set_result(message.get("result"))

    async def _reply(self, message: dict) -> None:
        reply = {"n": message["n"]}
        try:
            handler = self._handlers.get(message["ask"])
            if not handler:
                raise ValueError(f"unknown question {message['ask']}. Do both computers run the same version?")
            reply["result"] = await handler(**message["details"])
        except Exception as e:
            log.info("%s failed", message["ask"], exc_info=True)
            reply["error"] = str(e) or type(e).__name__
        with contextlib.suppress(LinkClosed):
            await self._send(reply)

    async def _send(self, message: dict) -> None:
        try:
            await self._ws.send_str(json.dumps(message))
        except (ConnectionError, RuntimeError, aiohttp.ClientError) as e:
            raise LinkClosed("the connection ended") from e
