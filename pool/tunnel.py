"""Encrypted links between machines, so engine ports never have to leave 127.0.0.1."""
import asyncio
import contextlib
import re
import socket
import ssl
import statistics
import time
from collections.abc import Callable

from pool import ca

HANDSHAKE_TIMEOUT = 10.0
HANDSHAKE_LIMIT = 256
CHUNK = 256 * 1024

Stream = tuple[asyncio.StreamReader, asyncio.StreamWriter]


class PeerRefused(ConnectionError):
    """The other machine answered "no"."""


class WrongPeer(ConnectionError):
    """The certificate at that address belongs to someone else."""


def _no_delay(writer: asyncio.StreamWriter) -> None:
    writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


async def _connect(host: str, port: int, ctx: ssl.SSLContext | None = None) -> Stream:
    reader, writer = await asyncio.open_connection(host, port, ssl=ctx, limit=CHUNK)
    _no_delay(writer)
    return reader, writer


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        while data := await reader.read(CHUNK):
            writer.write(data)
            await writer.drain()


async def _join(one: Stream, other: Stream) -> None:
    """Carries bytes both ways until either side ends."""
    pumps = [asyncio.create_task(_pump(one[0], other[1])), asyncio.create_task(_pump(other[0], one[1]))]
    try:
        await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for pump in pumps:
            pump.cancel()


async def _read_line(reader: asyncio.StreamReader) -> bytes:
    """Reads the first line byte by byte, so nothing sent after it is swallowed."""
    line = b""
    while not line.endswith(b"\n") and len(line) < HANDSHAKE_LIMIT:
        line += await reader.readexactly(1)
    return line


class PeerServer:
    """Lets certificate holders reach the local services that resolve(member_id, service) names."""

    def __init__(self, ctx: ssl.SSLContext, resolve: Callable[[str, str], tuple[str, int] | None]):
        self._ctx, self._resolve = ctx, resolve
        self._server: asyncio.Server | None = None
        self._live: dict[asyncio.Task, list[asyncio.StreamWriter]] = {}
        self._members: dict[asyncio.Task, str | None] = {}
        self._closed = False

    async def start(self, host: str = "0.0.0.0", port: int = 0) -> int:
        self._server = await asyncio.start_server(
            self._serve, host, port, ssl=self._ctx, limit=CHUNK, ssl_handshake_timeout=HANDSHAKE_TIMEOUT
        )
        return self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        self._closed = True
        if self._server:
            self._server.close()
        await _stop(self._live)

    def drop(self, member_id: str) -> None:
        """Cuts that member's connections now. resolve must also refuse them from here on."""
        for task, member in self._members.items():
            if member == member_id:
                _cut(task, self._live[task])

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        writers = self._live[task] = [writer]
        try:
            if self._closed:
                return
            _no_delay(writer)
            line = await asyncio.wait_for(_read_line(reader), HANDSHAKE_TIMEOUT)
            member_id = self._members[task] = ca.peer_id(writer.get_extra_info("ssl_object"))
            found = re.fullmatch(rb"POOL1 ([\w.:-]+)\n", line)
            service = found[1].decode() if found else ""
            address = self._resolve(member_id, service) if member_id and service else None
            if address and service == "ping":
                writer.write(b"ok\n")
                await _echo(reader, writer)
                return
            local = await self._open_local(address)
            writer.write(b"ok\n" if local else b"no\n")
            if local:
                writers.append(local[1])
                await _join((reader, writer), local)
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError):
            pass
        finally:
            del self._live[task]
            self._members.pop(task, None)
            for each in writers:
                each.close()

    async def _open_local(self, address: tuple[str, int] | None) -> Stream | None:
        if not address:
            return None
        try:
            return await asyncio.wait_for(_connect(*address), HANDSHAKE_TIMEOUT)
        except (OSError, asyncio.TimeoutError):
            return None


async def _echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while True:
        writer.write(await reader.readexactly(8))
        await writer.drain()


def _cut(task: asyncio.Task, writers: list[asyncio.StreamWriter]) -> None:
    for writer in writers:
        writer.transport.abort()
    task.cancel()


async def _stop(live: dict[asyncio.Task, list[asyncio.StreamWriter]]) -> None:
    """Cuts connections at once, without waiting for unsent data."""
    tasks = list(live)
    for task in tasks:
        _cut(task, live[task])
    await asyncio.gather(*tasks, return_exceptions=True)


async def open_service(
    ctx: ssl.SSLContext, host: str, port: int, member_id: str, service: str, timeout: float = 10
) -> Stream:
    """A connection to a service on the machine that holds member_id's certificate."""
    writer = None

    async def handshake() -> Stream:
        nonlocal writer
        reader, writer = await _connect(host, port, ctx)
        found = ca.peer_id(writer.get_extra_info("ssl_object"))
        if found != member_id:
            raise WrongPeer(f"expected {member_id} at {host}:{port}, found {found}")
        writer.write(f"POOL1 {service}\n".encode())
        answer = await reader.readexactly(3)
        if answer != b"ok\n":
            raise PeerRefused(f"{member_id} refused {service}")
        return reader, writer

    try:
        return await asyncio.wait_for(handshake(), timeout)
    except BaseException as e:
        if writer:
            writer.close()
        if isinstance(e, (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError)) and not isinstance(e, ConnectionError):
            raise ConnectionError(f"no link to {member_id} at {host}:{port}: {e!r}") from e
        raise


async def ping(ctx: ssl.SSLContext, host: str, port: int, member_id: str, count: int = 5) -> float:
    """Median round trip to a member, in milliseconds."""
    reader, writer = await open_service(ctx, host, port, member_id, "ping")
    try:
        times = []
        for number in range(count):
            start = time.perf_counter()
            writer.write(number.to_bytes(8, "big"))
            await asyncio.wait_for(reader.readexactly(8), HANDSHAKE_TIMEOUT)
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError) as e:
        raise ConnectionError(f"{member_id} stopped answering") from e
    finally:
        writer.close()


class Forward:
    """A 127.0.0.1 port whose connections are carried to a service on another machine."""

    def __init__(self, ctx: ssl.SSLContext, host: str, port: int, member_id: str, service: str):
        self._target = (ctx, host, port, member_id, service)
        self._server: asyncio.Server | None = None
        self._live: dict[asyncio.Task, list[asyncio.StreamWriter]] = {}

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, limit=CHUNK)
        return self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server:
            self._server.close()
        await _stop(self._live)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        writers = self._live[task] = [writer]
        try:
            if not self._server.is_serving():
                return
            _no_delay(writer)
            remote = await open_service(*self._target)
            writers.append(remote[1])
            await _join((reader, writer), remote)
        except OSError:
            pass
        finally:
            del self._live[task]
            for each in writers:
                each.close()
