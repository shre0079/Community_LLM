"""Lets encrypted connections in, but never so many that the program can't work any more."""
import asyncio
import contextlib
import logging
import os
import socket
import ssl
import time
from collections import Counter
from collections.abc import Callable

from pool import ca

log = logging.getLogger("pool")
PER_ADDRESS = 200
STRANGER_TIME = 60.0  # seconds a connection without a certificate may last: joining needs less
HANDSHAKE_TIME = 10.0


def room_for_connections() -> int:
    """How many connections we may hold, after asking the system for more open files if it is stingy."""
    try:
        import resource
    except ImportError:  # Windows has no such limit
        return 4000
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 8192 if hard == resource.RLIM_INFINITY else min(8192, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            soft = wanted
    return 4000 if soft == resource.RLIM_INFINITY else max(50, min(4000, soft // 2))


class Gate:
    """`protocol` makes the handler of each new connection."""

    def __init__(self, context: ssl.SSLContext, protocol: Callable[[], asyncio.BaseProtocol]):
        self._context, self._protocol = context, protocol
        self._most = room_for_connections()
        self._open: dict[socket.socket, tuple[asyncio.Transport, str, float]] = {}  # with its address and start
        self._entering: Counter[str] = Counter()
        self._tasks: set[asyncio.Task] = set()
        self._socket: socket.socket | None = None

    async def start(self, host: str, port: int) -> int:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._socket = socket.socket(family, socket.SOCK_STREAM)
        try:
            if family == socket.AF_INET6:
                self._socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            if os.name != "nt":  # on Windows this option would let another program take the port over
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind((host, port))
            self._socket.listen(128)
            self._socket.setblocking(False)
        except OSError:
            self._socket.close()
            raise
        self._keep(self._accept())
        self._keep(self._tidy())
        return self._socket.getsockname()[1]

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._socket:
            self._socket.close()
        for transport, _, _ in self._open.values():
            transport.close()

    def _keep(self, work) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _accept(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                connection, address = await loop.sock_accept(self._socket)
            except OSError as e:  # no open files left, or a visitor who hung up at once
                log.warning("could not accept a connection: %s", e)
                await asyncio.sleep(0.2)
                continue
            who = address[0]
            self._forget_closed()
            here = self._entering[who] + sum(address == who for _, address, _ in self._open.values())
            if here >= PER_ADDRESS or len(self._open) + self._entering.total() >= self._most:
                connection.close()
                continue
            self._entering[who] += 1
            self._keep(self._let_in(connection, who))

    async def _let_in(self, connection: socket.socket, who: str) -> None:
        try:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            transport, _ = await asyncio.get_running_loop().connect_accepted_socket(
                self._protocol, connection, ssl=self._context, ssl_handshake_timeout=HANDSHAKE_TIME
            )
            self._open[connection] = transport, who, time.monotonic()
        except (OSError, asyncio.TimeoutError):  # not our kind of visitor
            connection.close()
        finally:
            self._entering[who] -= 1
            if not self._entering[who]:
                del self._entering[who]

    def _forget_closed(self) -> None:
        # The socket knows best. Python 3.10's encrypted transports do not say that they have ended.
        for connection in [c for c in self._open if c.fileno() < 0]:
            del self._open[connection]

    async def _tidy(self) -> None:
        """Ends connections of strangers who stay too long."""
        while True:
            await asyncio.sleep(STRANGER_TIME / 10)
            self._forget_closed()
            for transport, _, since in list(self._open.values()):
                if time.monotonic() - since > STRANGER_TIME and not ca.peer_id(transport.get_extra_info("ssl_object")):
                    transport.abort()
