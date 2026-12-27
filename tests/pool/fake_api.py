"""A small stand-in for the manager and member apps, so the screens can be tried alone.

Run `python tests/pool/fake_api.py manager` (or `member`) to look at a page by hand.
"""
from __future__ import annotations

import asyncio
import copy
import json
import secrets
import sys
import threading
from pathlib import Path

from aiohttp import web

SCREENS = Path(__file__).resolve().parents[2] / "pool" / "screens"
TOKEN = "open-sesame"
CSP = ("default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-{}'; "
       "connect-src 'self'; img-src data:")


def manager_state() -> dict:
    return {"pool": {"name": "Lab", "link": "pool://10.0.0.5:7443/ab12cd34"},
            "pending": [], "members": [], "model": None, "lines": [], "chats": [], "events": []}


def model_state(**changes) -> dict:
    return {"name": "Qwen3.6 35B-A3B", "file": "Qwen3.6-35B-A3B-Q4_K_M.gguf", "quant": "Q4_K_M",
            "size_gb": 22.3, "state": "ready", "progress": 1.0, "error": None, **changes}


def pending(id: str, name: str, code: str = "123 456") -> dict:
    return {"id": id, "name": name, "code": code, "summary": "RTX 3060, 12 GB", "os": "Windows",
            "since": 1767000000}


def member(id: str, name: str, **changes) -> dict:
    return {"id": id, "name": name, "online": True, "trusted": False, "summary": "RTX 3060, 12 GB",
            "os": "Windows", "free_gb": 10.1, "total_gb": 12.0, "link": "wired", "rtt_ms": 0.4,
            "line": None, "role": "spare", "warn": None, **changes}


def line(id: int, *stages: tuple[str, str, int], **changes) -> dict:
    """A line from (member id, name, layers) stages; the last one leads."""
    return {"id": id, "state": "ready", "progress": 1.0, "ms_estimate": 22.0, "ms_measured": 24.1,
            "first_word_ms": 400, "chats": 0, **changes,
            "stages": [{"member": m, "name": n, "layers": layers,
                        "role": "lead" if i == len(stages) - 1 else "helper"}
                       for i, (m, n, layers) in enumerate(stages)]}


SUGGESTED = [
    {"repo": "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "name": "Qwen3.6 35B-A3B", "kind": "mixture",
     "note": "Fast for its size. A good first choice."},
    {"repo": "bartowski/Qwen_Qwen3.5-9B-GGUF", "name": "Qwen3.5 9B", "kind": "dense",
     "note": "Small enough for one machine."}]


def model_file(quant: str, quality: str, size: float, copies: int, speed: int | None, **changes) -> dict:
    return {"path": f"Qwen3.6-35B-A3B-{quant}.gguf", "quant": quant, "quality": quality, "size_gb": size,
            "need_gb": round(size + 1.2, 1), "copies": copies, "tokens_per_s": speed,
            "machines": ["Asha's laptop", "Ben's PC"] if copies else [], "recommended": False,
            "fastest": False, "warning": None, **changes}


FILES = [
    model_file("Q8_0", "Near original", 37.8, 0, None, warning="Too big for this pool"),
    model_file("Q6_K", "Excellent", 31.0, 1, 19, warning="Only one copy fits: chats pause if a machine leaves"),
    model_file("Q4_K_M", "Good", 22.3, 2, 33, recommended=True),
    model_file("IQ4_XS", "Good", 19.7, 2, 37, fastest=True)]


class Fake:
    """One fake app. Change `state` at any time; `posts` records every POST it got."""

    def __init__(self, page: str) -> None:
        self.page = page
        self.state = manager_state()
        self.posts: list[tuple[str, dict, dict]] = []
        self.errors: dict[str, str] = {}  # path -> plain-words error to answer with
        self.port = 0
        self._loop = asyncio.new_event_loop()
        self._runner: web.AppRunner | None = None
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    # running
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def start(self) -> "Fake":
        self._do(self._start())
        return self

    def stop(self) -> None:
        self._do(self._stop())

    def close(self) -> None:
        self.stop()
        self._loop.call_soon_threadsafe(self._loop.stop)

    def _do(self, coroutine) -> None:
        asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(10)

    async def _start(self) -> None:
        app = web.Application()
        app.add_routes([web.get("/", self.get_page), web.get("/api/state", self.get_state),
                        web.post("/{path:.*}", self.post), *self.routes()])
        self._runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", self.port)
        await site.start()
        self.port = self._runner.addresses[0][1]

    async def _stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()
            self._runner = None

    # serving
    def routes(self) -> list:
        return []

    def allowed(self, request: web.Request) -> bool:
        return self.page != "manager" or request.cookies.get("pool") == TOKEN

    async def get_page(self, request: web.Request) -> web.Response:
        nonce = secrets.token_urlsafe(12)
        html = (SCREENS / f"{self.page}.html").read_text("utf-8").replace("__NONCE__", nonce)
        return web.Response(text=html, content_type="text/html",
                            headers={"Content-Security-Policy": CSP.format(nonce)})

    async def get_state(self, request: web.Request) -> web.Response:
        if not self.allowed(request):
            return web.json_response({"error": "Not signed in"}, status=401)
        return web.json_response(copy.deepcopy(self.state))

    async def post(self, request: web.Request) -> web.StreamResponse:
        if request.headers.get("X-Pool") != "1" or request.content_type != "application/json":
            return web.json_response({"error": "Bad request"}, status=403)
        body = await request.json()
        path = request.path
        self.posts.append((path, body, dict(request.headers)))
        if path == "/api/login":
            if body.get("token") != TOKEN:
                return web.json_response({"error": "Wrong token"}, status=401)
            answer = web.json_response({})
            answer.set_cookie("pool", TOKEN, httponly=True, samesite="Strict")
            return answer
        if not self.allowed(request):
            return web.json_response({"error": "Not signed in"}, status=401)
        if path in self.errors:
            return web.json_response({"error": self.errors[path]}, status=400)
        return await self.act(request, path, body)

    async def act(self, request: web.Request, path: str, body: dict) -> web.StreamResponse:
        """What a POST changes. Unknown paths are a 404."""
        return web.json_response({"error": "No such thing"}, status=404)

    def called(self, path: str) -> list[dict]:
        return [body for p, body, _ in self.posts if p == path]


class Manager(Fake):
    def __init__(self) -> None:
        super().__init__("manager")
        self.repos = {item["repo"]: copy.deepcopy(FILES) for item in SUGGESTED}
        self.file_queries: list[dict] = []

    def routes(self) -> list:
        return [web.get("/api/suggested", self.suggested), web.get("/api/files", self.files)]

    async def suggested(self, request: web.Request) -> web.Response:
        return web.json_response(SUGGESTED)

    async def files(self, request: web.Request) -> web.Response:
        repo = request.query["repo"]
        self.file_queries.append(dict(request.query))
        if repo not in self.repos:
            return web.json_response({"error": "No such model on Hugging Face"}, status=404)
        return web.json_response({"repo": repo, "files": self.repos[repo]})

    async def act(self, request: web.Request, path: str, body: dict) -> web.StreamResponse:
        state = self.state
        if path in ("/api/accept", "/api/refuse"):
            machine = next(m for m in state["pending"] if m["id"] == body["id"])
            state["pending"].remove(machine)
            if path == "/api/accept":
                state["members"].append(member(machine["id"], machine["name"]))
        elif path == "/api/remove":
            state["members"] = [m for m in state["members"] if m["id"] != body["id"]]
        elif path == "/api/trust":
            next(m for m in state["members"] if m["id"] == body["id"])["trusted"] = body["trusted"]
        elif path == "/api/model":
            name = body.get("local") or body["repo"].split("/")[1]
            state["model"] = model_state(name=name, state="downloading", progress=0.1)
        elif path == "/api/stop":
            state["model"], state["lines"] = None, []
        else:
            return await super().act(request, path, body)
        return web.json_response({})


def member_state() -> dict:
    return {"pool": "Lab", "name": "Asha's laptop", "status": "accepted", "code": "123 456",
            "manager_online": True, "sharing": True, "role": "lead", "line": 1,
            "model": {"name": "Qwen3.6 35B-A3B", "state": "ready"}, "summary": "RTX 3060, 12 GB",
            "warn": None}


class Member(Fake):
    def __init__(self) -> None:
        super().__init__("member")
        self.state = member_state()
        # One script per chat request, then the last one repeats. See `chat` for the steps.
        self.replies: list[list[tuple]] = [[("say", "Hello "), ("say", "there.")]]
        self.stopped = threading.Event()  # set when the page hangs up in the middle of a reply

    def routes(self) -> list:
        return [web.post("/v1/chat/completions", self.chat)]

    async def post(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/v1/chat/completions":
            return await self.chat(request)
        return await super().post(request)

    async def chat(self, request: web.Request) -> web.StreamResponse:
        """Steps: ("say", text), ("think", text), ("wait", seconds), ("comment", text), ("cut",),
        ("refuse", words). Unless cut, the stream ends with [DONE]."""
        self.posts.append((request.path, await request.json(), dict(request.headers)))
        script = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if script[0][0] == "refuse":
            return web.json_response({"error": {"message": script[0][1]}}, status=503)
        answer = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await answer.prepare(request)

        async def data(delta: dict) -> None:
            await answer.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())

        for kind, *value in script:
            if kind == "say":
                await data({"content": value[0]})
            elif kind == "think":
                await data({"reasoning_content": value[0]})
            elif kind == "comment":
                await answer.write(f": {value[0]}\n\n".encode())
            elif kind == "wait":
                for _ in range(int(value[0] / 0.05)):
                    if request.transport is None or request.transport.is_closing():
                        self.stopped.set()
                        return answer
                    await asyncio.sleep(0.05)
            elif kind == "cut":
                return answer
        await answer.write(b"data: [DONE]\n\n")
        return answer

    async def act(self, request: web.Request, path: str, body: dict) -> web.StreamResponse:
        if path == "/api/share":
            self.state.update(sharing=body["on"], role="spare" if body["on"] else None, line=None)
            return web.json_response({})
        return await super().act(request, path, body)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "manager"
    fake = Member() if which == "member" else Manager()
    fake.port = 7500 if which == "member" else 7400
    fake.start()
    print(fake.url if which == "member" else f"{fake.url}#{TOKEN}")
    threading.Event().wait()
