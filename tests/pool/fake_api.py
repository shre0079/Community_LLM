"""A small stand-in for the manager and member apps, so the screens can be tried alone.

Run `python tests/pool/fake_api.py manager` (or `member`) to look at a page by hand.
"""
from __future__ import annotations

import asyncio
import copy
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


def model(**changes) -> dict:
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

    async def act(self, request: web.Request, path: str, body: dict) -> web.StreamResponse:
        state = self.state
        if path in ("/api/accept", "/api/refuse"):
            machine = next(m for m in state["pending"] if m["id"] == body["id"])
            state["pending"].remove(machine)
            if path == "/api/accept":
                state["members"].append(member(machine["id"], machine["name"]))
        elif path == "/api/stop":
            state["model"], state["lines"] = None, []
        else:
            return await super().act(request, path, body)
        return web.json_response({})


if __name__ == "__main__":
    fake = Manager()
    fake.port = 7400
    fake.start()
    print(f"{fake.url}#{TOKEN}")
    threading.Event().wait()
