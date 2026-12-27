"""The screen and the OpenAI-style API on each accepted machine, for programs on that computer."""
import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import aiohttp
from aiohttp import web

from pool import screen
from pool.screen import Problem, read_json
from pool.thinking import ThinkSplitter

if TYPE_CHECKING:
    from pool.agent import Agent

PATIENCE = 600  # seconds to keep trying when the manager disappears during a reply
SILENCE = 20  # the manager says something at least every few seconds
WAITING = b": waiting for a machine\n\n"
CANNOT_RESUME = object()
NO_MANAGER = "The manager's computer does not answer. Ask the manager to check it."


def app(agent: "Agent") -> web.Application:
    async def home(request):
        return screen.page("member.html")

    async def state(request):
        return web.json_response(agent.screen_state(), headers={"Cache-Control": "no-store"})

    async def share(request):
        await agent.set_sharing((await read_json(request)).get("on") is True)
        return web.json_response({})

    async def models(request):
        name = (agent.pool.get("model") or {}).get("name")
        listed = [{"id": name, "object": "model", "created": 0, "owned_by": agent.pool.get("name", "pool")}] if name else []
        return web.json_response({"object": "list", "data": listed})

    async def chat(request):
        body = await read_json(request)
        if agent.status != "accepted":
            raise Problem("The manager has not accepted this machine.", 403)
        if body.get("tools") or any(isinstance(m, dict) and m.get("role") == "tool" for m in body.get("messages") or []):
            async with contextlib.aclosing(replies(agent, body, "/tools")) as events:
                return await _pass_tools(request, body, events)
        async with contextlib.aclosing(replies(agent, body)) as events:
            return await (_stream if body.get("stream") else _whole)(request, body, events)

    it = web.Application(client_max_size=20_000_000, middlewares=[screen.explain, screen.local_only])
    it.add_routes([
        web.get("/", home), web.get("/api/state", state), web.post("/api/share", share),
        web.get("/v1/models", models), web.post("/v1/chat/completions", chat),
    ])
    return it


async def replies(agent: "Agent", body: dict, path: str = "/chat") -> AsyncIterator[dict]:
    """The manager's events for one reply. If the connection breaks, asks for the rest once it is back."""
    ask, chat, seen, lost_since = body, None, 0, None
    while True:
        if not agent.session:  # this app has just started and the manager has not answered yet
            raise Problem(NO_MANAGER, 503)
        try:
            async with agent.session.post(
                agent.manager_url + path, json=ask, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=SILENCE),
            ) as answer:
                if answer.status != 200:
                    raise Problem((await answer.json()).get("error", "The manager could not answer."), answer.status)
                async for line in answer.content:
                    event = json.loads(line)
                    lost_since = None
                    if "start" in event:
                        chat = event["start"]
                        if path == "/resume":
                            continue
                    if "raw" in event:
                        chat = CANNOT_RESUME
                    seen += len(event.get("text", ""))
                    yield event
                    if "end" in event or "error" in event:
                        return
            raise ConnectionError("cut off")
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError, ValueError) as e:
            if chat is CANNOT_RESUME:
                raise ConnectionResetError("the manager left during a reply with tools") from e
            now = time.monotonic()
            if lost_since is None:
                if isinstance(e, aiohttp.ClientConnectorError) and not chat:
                    raise Problem(NO_MANAGER, 503) from e
                lost_since = now
            if now - lost_since > PATIENCE:
                raise Problem(NO_MANAGER, 503) from e
            if chat:
                path, ask = "/resume", {"chat": chat, "seen": seen}
            yield {"wait": True}
            await asyncio.sleep(0.5)


async def _pieces(events: AsyncIterator[dict]) -> AsyncIterator[tuple[str, dict]]:
    """Turns raw text into thinking and answer: ("start" | "reasoning" | "content" | "wait" | "end", event)."""
    splitter = ThinkSplitter()
    async for event in events:
        if "error" in event:
            raise Problem(event["error"], event.get("status", 500))
        if "wait" in event:
            yield "wait", event
        elif "start" in event:
            splitter = ThinkSplitter(event["thinking"])
            yield "start", event
        elif "text" in event:
            for kind, text in splitter.feed(event["text"]):
                yield kind, {"text": text}
        elif "end" in event:
            for kind, text in splitter.end():
                yield kind, {"text": text}
            yield "end", event


def _usage(start: dict, end: dict) -> dict:
    prompt, written = start["prompt"], end["tokens"]
    return {"prompt_tokens": prompt, "completion_tokens": written, "total_tokens": prompt + written}


async def _whole(request: web.Request, body: dict, events: AsyncIterator[dict]) -> web.Response:
    start, said = {}, {"reasoning": "", "content": ""}
    async for kind, event in _pieces(events):
        if kind == "start":
            start = event
        elif kind in said:
            said[kind] += event["text"]
        elif kind == "end":
            message = {"role": "assistant", "content": said["content"]}
            if said["reasoning"]:
                message["reasoning_content"] = said["reasoning"]
            return web.json_response({
                "id": f"chatcmpl-{start['start']}", "object": "chat.completion", "created": int(time.time()),
                "model": start["model"], "usage": _usage(start, event),
                "choices": [{"index": 0, "message": message, "finish_reason": event["end"]}],
            })
    raise Problem("The reply was cut off.", 502)


async def _stream(request: web.Request, body: dict, events: AsyncIterator[dict]) -> web.StreamResponse:
    answer = web.StreamResponse(headers={
        "Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no",
    })
    start = {"start": "waiting", "model": "", "prompt": 0}

    async def send(delta: dict | None, reason: str | None = None, **more) -> None:
        choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": reason}]
        chunk = {
            "id": f"chatcmpl-{start['start']}", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": start["model"], "choices": choices, **more,
        }
        await answer.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

    try:
        async for kind, event in _pieces(events):
            if not answer.prepared:  # until now, an error could still get its own status code
                await answer.prepare(request)
            if kind == "start":
                start = event
                await send({"role": "assistant", "content": ""})
            elif kind == "wait":
                await answer.write(WAITING)
            elif kind == "end":
                await send({}, event["end"])
                if (body.get("stream_options") or {}).get("include_usage"):
                    await send(None, usage=_usage(start, event))
            else:
                await send({"reasoning_content" if kind == "reasoning" else "content": event["text"]})
    except Problem as e:
        if not answer.prepared:
            raise
        await answer.write(_sse_error(str(e), e.status))
    await answer.write(b"data: [DONE]\n\n")
    return answer


async def _pass_tools(request: web.Request, body: dict, events: AsyncIterator[dict]) -> web.StreamResponse:
    """llama-server's own answer, byte for byte. Until it starts, a stream says that it is waiting."""
    streams, started = bool(body.get("stream")), False
    answer = web.StreamResponse(headers={
        "Content-Type": "text/event-stream" if streams else "application/json", "Cache-Control": "no-store",
    })
    async for event in events:
        if "error" in event:
            if started:  # cut the connection, so that nobody takes half a reply for a whole one
                raise ConnectionResetError(event["error"])
            if not answer.prepared:
                raise Problem(event["error"], event.get("status", 500))
            await answer.write(_sse_error(event["error"], event.get("status", 500)) + b"data: [DONE]\n\n")
            return answer
        if "raw" in event or (streams and "wait" in event and not started):
            if not answer.prepared:
                await answer.prepare(request)
            started = started or "raw" in event
            await answer.write(event["raw"].encode("latin-1") if "raw" in event else WAITING)
    return answer


def _sse_error(text: str, status: int) -> bytes:
    return b"data: " + json.dumps({"error": {"message": text, "code": status}}).encode() + b"\n\n"
