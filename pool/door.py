"""The manager's encrypted port: joining, certificates, the link to each machine, the model file, and chats."""
import asyncio
import contextlib
import json
import logging
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from aiohttp import web

from pool import __version__, ca, screen, tunnel, wire
from pool.engine_client import BadRequest, LineLost
from pool.gateway import Chat
from pool.hardware import Hardware
from pool.lines import Station
from pool.screen import Problem, read_json
from pool.store import Member
from pool.wire import Link

if TYPE_CHECKING:
    from pool.manager import Manager

log = logging.getLogger("pool")
MAX_PENDING = 50
CHATS_AT_ONCE = 16  # per machine
WAITING_NOTE = 5.0  # seconds of silence before the other side hears that we are still at it
PING_EVERY = 10.0


class Rate:
    """Lets each address ask so many times a minute."""

    def __init__(self, per_minute: int):
        self._limit, self._times = per_minute, defaultdict(list)

    def check(self, who: str) -> None:
        now = time.monotonic()
        if len(self._times) > 10_000:
            self._times.clear()
        recent = self._times[who] = [t for t in self._times[who] if now - t < 60]
        if len(recent) >= self._limit:
            raise Problem("Too many requests. Wait a minute.", 429)
        recent.append(now)


class Door:
    def __init__(self, manager: "Manager"):
        self.m = manager
        self._joins, self._renewals = Rate(10), Rate(180)
        self._replies: dict[str, asyncio.Task] = {}  # by chat
        self._work: dict[str, set[asyncio.Task]] = defaultdict(set)  # everything being sent, by machine
        self._sockets: dict[str, web.WebSocketResponse] = {}
        self._doubles: dict[str, list[float]] = defaultdict(list)
        self.app = web.Application(client_max_size=20_000_000, middlewares=[screen.explain])
        self.app.add_routes([
            web.get("/ca", self.authority), web.post("/join", self.join), web.post("/renew", self.renew),
            web.get("/ws", self.connect), web.get("/model/resolve/{sha256}/file.gguf", self.model),
            web.post("/chat", self.chat), web.post("/resume", self.resume), web.post("/tools", self.tools),
        ])

    # For anyone who can reach the port

    async def authority(self, request: web.Request) -> web.Response:
        return web.Response(body=self.m.authority.ca_pem, content_type="application/x-pem-file")

    async def join(self, request: web.Request) -> web.Response:
        self._joins.check(request.remote)
        body = await _small_json(request)
        key = _public_key(body)
        known = {m.public_key for m in self.m.store.members()}
        if key not in known and len(self.m.store.members("pending")) >= MAX_PENDING:
            raise Problem("Too many machines are waiting already.", 429)
        name = " ".join("".join(c if c.isprintable() else " " for c in str(body.get("name", ""))).split())[:40]
        hardware = read_hardware(body.get("hardware"))
        member = self.m.store.add_pending(name or "Unnamed machine", key, hardware.to_dict())
        if member.status == "pending":
            self.m.store.log("join", f"{member.name} asks to join.", member.id)
        return web.json_response({"status": member.status, "code": self.m.authority.pairing_code(key)})

    async def renew(self, request: web.Request) -> web.Response:
        """Tells a machine where it stands, and gives an accepted one a certificate for a day."""
        self._renewals.check(request.remote)
        body = await _small_json(request)
        key = _public_key(body)  # also proves that the asker holds the private key
        member = next((m for m in self.m.store.members() if m.public_key == key), None)
        answer = {"status": member.status if member else "unknown", "pool": self.m.name}
        answer["code"] = self.m.authority.pairing_code(key)
        if member and member.status == "accepted":
            answer["certificate"] = self.m.authority.issue(body["request"].encode(), member.id).decode()
        return web.json_response(answer)

    # For accepted machines only

    def _accepted(self, request: web.Request) -> Member:
        tls = request.transport and request.transport.get_extra_info("ssl_object")
        id = tls and ca.peer_id(tls)
        member = self.m.store.member(id) if id else None
        if not member or member.status != "accepted":
            raise Problem("The manager has not accepted this machine.", 403)
        return member

    @contextlib.contextmanager
    def _working(self, request: web.Request, limit: int | None = CHATS_AT_ONCE):
        """Counts a request against the machine's limit, and lets drop() end it."""
        member = self._accepted(request)  # again: it may have been removed while its request came in
        tasks, me = self._work[member.id], asyncio.current_task()
        if limit is not None and len(tasks) >= limit:
            raise Problem("This computer has too many chats open at once.", 429)
        tasks.add(me)
        try:
            yield member
        finally:
            tasks.discard(me)

    async def connect(self, request: web.Request) -> web.WebSocketResponse:
        """A machine stays connected here for as long as it takes part."""
        member = self._accepted(request)
        ws = web.WebSocketResponse(heartbeat=6, max_msg_size=wire.LONGEST)
        await ws.prepare(request)
        if old := self._sockets.get(member.id):
            self._replaced(member)
            asyncio.create_task(old.close())
        self._sockets[member.id] = ws
        station: Station | None = None
        pings: asyncio.Task | None = None

        def heard(news: str, details: dict) -> None:
            nonlocal station, pings
            try:
                if news == "status":
                    if station is None:
                        station = Station(
                            member.id, member.name, request.remote, link, read_hardware(details["hardware"]),
                            details["port"], trusted=self.m.store.member(member.id).trusted,
                        )
                        self._update(station, details)
                        pings = asyncio.create_task(self._ping(station))
                        self.m.arrived(station)
                    self._update(station, details)
                elif station:
                    self.m.heard(station, news, details)
            except (KeyError, TypeError, ValueError, OverflowError, Problem) as e:
                log.warning("%s sent something odd: %s", member.name, e)

        link = Link(ws, {}, heard)
        try:
            await link.run()
        finally:
            if self._sockets.get(member.id) is ws:
                del self._sockets[member.id]
            if pings:
                pings.cancel()
            if station:
                self.m.left(station)
        return ws

    def _replaced(self, member: Member) -> None:
        """A machine connected while its last connection was still open. Often, that means there are two of it."""
        now = time.monotonic()
        times = self._doubles[member.id] = [t for t in self._doubles[member.id] if now - t < 60] + [now]
        if len(times) == 4:
            self.m.store.log("warning", f"{member.name} seems to run on two computers. If its folder was copied, "
                             "delete the copy and join again from there.", member.id)

    def _update(self, station: Station, details: dict) -> None:
        before = station.available, station.hardware.link
        port, free = details["port"], details["free_now"]
        if not isinstance(port, int) or not 0 < port < 65536 or not isinstance(free, int) or not 0 <= free < 10**16:
            raise ValueError("numbers out of range")
        station.hardware, station.port, station.free_now = read_hardware(details["hardware"]), port, free
        station.sharing = bool(details["sharing"])
        station.available = bool(details["available"])
        station.trouble = str(details["warn"])[:200] if details["warn"] else None
        if details["version"] != __version__:
            station.available, station.trouble = False, "This machine runs a different version of the app."
        if before != (station.available, station.hardware.link):
            self.m.lines.poke()

    async def _ping(self, station: Station) -> None:
        """Checks that this app can reach the machine's port, and how fast."""
        misses = 0
        while True:
            try:
                rtt = await tunnel.ping(self.m.links, station.address, station.port, station.id)
                misses = 0
            except (OSError, asyncio.TimeoutError):
                misses += 1
                rtt = None if misses >= 3 else station.rtt_ms
            changed = (rtt is None) != (station.rtt_ms is None)
            station.rtt_ms, station.blocked = rtt, rtt is None
            if changed:
                self.m.lines.poke()
            await asyncio.sleep(2 if misses else PING_EVERY)

    async def drop(self, member_id: str) -> None:
        """Cuts off a removed machine: its link, and any reply it is receiving."""
        for task in self._work.pop(member_id, ()):
            task.cancel()
        if ws := self._sockets.get(member_id):
            await ws.close()

    async def model(self, request: web.Request) -> web.StreamResponse:
        self._accepted(request)
        model = self.m.model
        if not model or model.sha256 != request.match_info["sha256"]:
            raise Problem("The pool uses another model now.", 404)
        return web.FileResponse(model.path, chunk_size=1 << 20)

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self._accepted(request)
        body = await read_json(request)
        with self._working(request) as member:
            return await self._send(request, self._events(self.m.gateway.start(member.id, body), 0))

    async def resume(self, request: web.Request) -> web.StreamResponse:
        """Goes on with a reply whose connection broke. `seen` is how many characters arrived."""
        member = self._accepted(request)
        body = await read_json(request)
        id, seen = body.get("chat"), body.get("seen")
        if not isinstance(id, str) or not isinstance(seen, int) or seen < 0:
            raise Problem("The request is not complete.")
        chat = self.m.gateway.chats.get(id)
        if chat and chat.member_id == member.id and (task := self._replies.get(id)):
            task.cancel()
            await asyncio.wait([task])
        with self._working(request):
            return await self._send(request, self._events(self._found(member.id, id), seen))

    async def _found(self, member_id: str, chat_id: str) -> Chat:
        chat = await self.m.gateway.resume(member_id, chat_id)
        if not chat:
            raise BadRequest("This chat is not on record any more. Please ask again.")
        return chat

    async def _events(self, opening, seen: int) -> AsyncIterator[dict]:
        """One reply as events: start, text, and end or error."""
        chat = None
        try:
            chat = await opening
            self._replies[chat.id] = asyncio.current_task()
            yield {
                "start": chat.id, "thinking": chat.request.get("thinking", False), "prompt": len(chat.prompt),
                "model": self.m.model.name if self.m.model else "",
            }
            if missed := chat.text[seen:]:
                yield {"text": missed}
            async with contextlib.aclosing(self.m.gateway.write(chat)) as pieces:
                async for text in pieces:
                    yield {"text": text}
            yield {"end": chat.finish or "stop", "tokens": chat.written}
        except BadRequest as e:
            yield {"error": str(e), "status": 400}
        except LineLost as e:
            yield {"error": str(e), "status": 503}
        finally:
            if chat:
                self.m.gateway.forget(chat)
                if self._replies.get(chat.id) is asyncio.current_task():
                    del self._replies[chat.id]

    async def _send(self, request: web.Request, events: AsyncIterator[dict]) -> web.StreamResponse:
        answer = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"})
        await answer.prepare(request)
        spoke = time.monotonic()

        async def reassure() -> None:
            while True:
                await asyncio.sleep(1)
                if time.monotonic() - spoke > WAITING_NOTE:
                    await answer.write(b'{"wait": true}\n')
                    await asyncio.sleep(WAITING_NOTE - 1)

        notes = asyncio.create_task(reassure())
        try:
            async with contextlib.aclosing(events):
                async for event in events:
                    await answer.write(json.dumps(event).encode() + b"\n")
                    spoke = time.monotonic()
        finally:
            notes.cancel()
            await asyncio.gather(notes, return_exceptions=True)
        return answer

    async def tools(self, request: web.Request) -> web.StreamResponse:
        """Requests with tools go through in llama-server's own format."""
        self._accepted(request)
        body = await read_json(request)
        with self._working(request) as member:
            return await self._send_raw(request, member, body)

    async def _send_raw(self, request: web.Request, member: Member, body: dict) -> web.StreamResponse:
        kind = "text/event-stream" if body.get("stream") else "application/json"
        answer = web.StreamResponse(headers={"Content-Type": kind, "Cache-Control": "no-store"})
        try:
            async with contextlib.aclosing(self.m.gateway.tools(member.id, body)) as chunks:
                async for chunk in chunks:
                    if not answer.prepared:
                        await answer.prepare(request)
                    await answer.write(chunk)
        except (BadRequest, LineLost) as e:
            if answer.prepared:
                raise  # cuts the connection, so that nobody takes half a reply for a whole one
            raise Problem(str(e), 400 if isinstance(e, BadRequest) else 503) from e
        return answer


async def _small_json(request: web.Request) -> dict:
    if (request.content_length or 1 << 30) > 64_000:
        raise Problem("The request is too large.", 413)
    return await read_json(request)


def _public_key(body: dict) -> bytes:
    try:
        return ca.csr_public_key(str(body.get("request", "")).encode())
    except ValueError as e:
        raise Problem(f"The certificate request is not valid: {e}") from e


def read_hardware(data) -> Hardware:
    """Checks what a machine says about itself. It may come from someone not accepted yet."""
    try:
        hw = Hardware.from_dict(data)
        texts = [hw.os, hw.cpu, *hw.names, *(d.name for d in hw.devices), *(d.kind for d in hw.devices)]
        sizes = [hw.ram_total, hw.ram_free, hw.ram_bandwidth, hw.mbps, hw.disk_free]
        for device in hw.devices:
            sizes += [device.total, device.free, device.bandwidth]
        fine = (
            all(isinstance(t, str) and len(t) < 200 for t in texts)
            and all(isinstance(n, (int, float)) and 0 <= n < 1e16 for n in sizes)
            and len(hw.devices) <= 16 and len(hw.names) <= 16 and hw.link in ("wired", "wifi")
            and all(d.bandwidth > 0 for d in hw.devices) and hw.ram_bandwidth > 0
        )
    except (TypeError, KeyError, ValueError, AttributeError):
        fine = False
    if not fine:
        raise Problem("The description of this machine makes no sense.")
    return hw
