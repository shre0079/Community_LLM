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
            return await _pass_tools(agent, request, body)
        async with contextlib.aclosing(replies(agent, body)) as events:
            return await (_stream if body.get("stream") else _whole)(request, body, events)

    it = web.Application(client_max_size=20_000_000, middlewares=[screen.explain, screen.local_only])
    it.add_routes([
        web.get("/", home), web.get("/api/state", state), web.post("/api/share", share),
        web.get("/v1/models", models), web.post("/v1/chat/completions", chat),
    ])
    return it


async def replies(agent: "Agent", body: dict) -> AsyncIterator[dict]:
    """The manager's events for one reply. If the connection breaks, asks for the rest once it is back."""
    path, ask, chat, seen, lost_since = "/chat", body, None, 0, None
    while True:
        try:
            async with agent.session.post(
                agent.manager_url + path, json=ask, timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=SILENCE)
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
                    seen += len(event.get("text", ""))
                    yield event
                    if "end" in event or "error" in event:
                        return
            raise ConnectionError("cut off")
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError, ValueError) as e:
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
                await answer.write(b": waiting for a machine\n\n")
            elif kind == "end":
                await send({}, event["end"])
                if (body.get("stream_options") or {}).get("include_usage"):
                    await send(None, usage=_usage(start, event))
            else:
                await send({"reasoning_content" if kind == "reasoning" else "content": event["text"]})
    except Problem as e:
        if not answer.prepared:
            raise
        await answer.write(b"data: " + json.dumps({"error": {"message": str(e), "code": e.status}}).encode() + b"\n\n")
    await answer.write(b"data: [DONE]\n\n")
    return answer


async def _pass_tools(agent: "Agent", request: web.Request, body: dict) -> web.StreamResponse:
    try:
        async with agent.session.post(
            agent.manager_url + "/tools", json=body, timeout=aiohttp.ClientTimeout(total=None, sock_connect=10)
        ) as given:
            if given.status != 200:
                raise Problem((await given.json()).get("error", "The manager could not answer."), given.status)
            answer = web.StreamResponse(headers={"Content-Type": given.content_type, "Cache-Control": "no-store"})
            await answer.prepare(request)
            async for chunk in given.content.iter_any():
                await answer.write(chunk)
            return answer
    except aiohttp.ClientConnectorError as e:
        raise Problem(NO_MANAGER, 503) from e
