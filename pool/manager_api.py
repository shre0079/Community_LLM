"""The manager's screen, for a browser on the manager's own computer."""
import secrets
from typing import TYPE_CHECKING

from aiohttp import web

from pool import catalog, screen
from pool.screen import Problem, read_json

if TYPE_CHECKING:
    from pool.manager import Manager


def app(manager: "Manager") -> tuple[web.Application, str]:
    """The app, and the token that opens it."""
    token, session = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    cookie = f"pool_{manager.ui_port}"  # browsers share cookies between the ports of a computer

    @web.middleware
    async def signed_in(request: web.Request, handler):
        if request.path.startswith("/api/") and request.path != "/api/login":
            if not secrets.compare_digest(request.cookies.get(cookie, "").encode(), session.encode()):
                raise Problem("Open the address printed by the manager app.", 401)
        return await handler(request)

    async def home(request):
        return screen.page("manager.html")

    async def login(request):
        given = (await read_json(request)).get("token")
        if not isinstance(given, str) or not secrets.compare_digest(given.encode(), token.encode()):
            raise Problem("Open the address printed by the manager app.", 401)
        answer = web.json_response({})
        answer.set_cookie(cookie, session, httponly=True, samesite="Strict", path="/")
        return answer

    async def state(request):
        return web.json_response(manager.state(), headers={"Cache-Control": "no-store"})

    def decision(status: str):
        async def decide(request):
            await manager.decide(await _member(request), status)
            return web.json_response({})
        return decide

    async def trust(request):
        body = await read_json(request)
        manager.trust(str(body.get("id")), body.get("trusted") is True)
        return web.json_response({})

    async def suggested(request):
        return web.json_response([
            {"repo": s.repo, "name": s.name, "kind": s.kind, "note": s.note} for s in catalog.SUGGESTED
        ])

    async def files(request):
        repo = request.query.get("repo", "").strip()
        ctx, slots = _settings(request.query)
        options = await manager.files(repo, ctx, slots)
        names = {s.id: s.name for s in manager.stations.values()}
        return web.json_response({"repo": repo, "files": [
            {
                "path": o.file.path, "quant": o.file.quant, "quality": o.file.quality,
                "size_gb": round(o.file.size / 1e9, 1), "need_gb": round(o.need / 1e9, 1), "copies": o.copies,
                "tokens_per_s": round(1000 / o.ms) if o.ms else None, "machines": [names.get(m, m) for m in o.machines],
                "recommended": o.recommended, "fastest": o.fastest, "warning": o.warning,
            }
            for o in options
        ]})

    async def model(request):
        body = await read_json(request)
        ctx, slots = _settings(body)
        await manager.choose(ctx, slots, **{k: str(body[k]) for k in ("repo", "path", "local") if body.get(k)})
        return web.json_response({})

    async def stop(request):
        manager.stop_model()
        return web.json_response({})

    it = web.Application(middlewares=[screen.explain, screen.local_only, signed_in])
    it.add_routes([
        web.get("/", home), web.post("/api/login", login), web.get("/api/state", state),
        web.post("/api/accept", decision("accepted")), web.post("/api/refuse", decision("refused")),
        web.post("/api/remove", decision("removed")), web.post("/api/trust", trust),
        web.get("/api/suggested", suggested), web.get("/api/files", files),
        web.post("/api/model", model), web.post("/api/stop", stop),
    ])
    return it, token


async def _member(request: web.Request) -> str:
    return str((await read_json(request)).get("id"))


def _settings(given) -> tuple[int, int]:
    """Chat length and chats at once."""
    try:
        ctx, slots = int(given.get("ctx", 32768)), int(given.get("slots", 2))
    except (TypeError, ValueError, OverflowError):
        raise Problem("Chat length and chats at once must be whole numbers.") from None
    if not 512 <= ctx <= 1_048_576 or not 1 <= slots <= 16:
        raise Problem("Chat length must be 512 to 1,048,576 tokens, with 1 to 16 chats at once.")
    return ctx, slots
