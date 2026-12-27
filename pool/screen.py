"""Serves a screen to browsers on this computer only, and keeps other web pages away from it."""
import json
import secrets
import ssl
from collections.abc import Awaitable, Callable
from importlib.resources import files

from aiohttp import web

from pool.gate import Gate

POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-{nonce}'; connect-src 'self'; img-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class Problem(Exception):
    """Something to tell the person, with the HTTP status that fits."""

    def __init__(self, text: str, status: int = 400):
        super().__init__(text)
        self.status = status


def page(name: str) -> web.Response:
    nonce = secrets.token_urlsafe(16)
    text = files("pool").joinpath("screens", name).read_text("utf-8").replace("__NONCE__", nonce)
    return web.Response(text=text, content_type="text/html", headers={
        "Content-Security-Policy": POLICY.format(nonce=nonce), "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    })


@web.middleware
async def explain(request: web.Request, handler: Callable[[web.Request], Awaitable]) -> web.StreamResponse:
    """Turns problems into {"error": …} answers."""
    try:
        return await handler(request)
    except Problem as e:
        return web.json_response({"error": str(e)}, status=e.status)


@web.middleware
async def local_only(request: web.Request, handler: Callable[[web.Request], Awaitable]) -> web.StreamResponse:
    """A web page elsewhere could aim its visitors' browsers at 127.0.0.1. These checks turn that away."""
    port = request.transport.get_extra_info("sockname")[1]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if request.host not in hosts:
        raise Problem("Open this screen at 127.0.0.1.", 403)
    origin = request.headers.get("Origin")
    if origin is not None and origin.removeprefix("http://") not in hosts:
        raise Problem("Other web pages may not use this.", 403)
    if request.method == "POST" and request.path.startswith("/api/") and request.headers.get("X-Pool") != "1":
        raise Problem("The X-Pool header is missing.", 403)
    return await handler(request)


async def read_json(request: web.Request) -> dict:
    try:
        body = json.loads(await request.read())
    except ValueError:
        raise Problem("The request is not valid JSON.") from None
    if not isinstance(body, dict):
        raise Problem("The request is not a JSON object.")
    return body


class Listener:
    """A running web server."""

    def __init__(self, app: web.Application):
        # Work for someone who hangs up is cancelled.
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=1, handler_cancellation=True)
        self._gate: Gate | None = None

    async def start(self, host: str, port: int, context: ssl.SSLContext | None) -> None:
        await self._runner.setup()
        if context:
            self._gate = Gate(context, self._runner.server)
            self.port = await self._gate.start(host, port)
        else:
            await web.TCPSite(self._runner, host, port).start()
            self.port = self._runner.addresses[0][1]

    async def cleanup(self) -> None:
        if self._gate:
            await self._gate.close()
        await self._runner.cleanup()


async def listen(app: web.Application, host: str, port: int, context: ssl.SSLContext | None = None) -> Listener:
    """Serves on this port, encrypted if there is a TLS context."""
    listener = Listener(app)
    try:
        await listener.start(host, port, context)
    except OSError as e:
        await listener._runner.cleanup()
        raise Problem(f"Port {port} is not free: {e.strerror or e}. Close the other program or choose another port.") from e
    return listener
