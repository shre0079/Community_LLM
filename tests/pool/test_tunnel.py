import asyncio
import contextlib
import os
import socket
import ssl
import statistics
import time

import pytest

from pool import ca, gate, tunnel


class Pool:
    def __init__(self, folder):
        self.folder = folder
        self.authority = ca.Authority.load_or_create(folder, "Lab")

    def files(self, member_id, hours=24):
        cert, key = self.folder / f"{member_id}.pem", self.folder / f"{member_id}.key"
        cert.write_bytes(self.authority.issue(ca.make_csr(ca.load_or_create_key(key)), member_id, hours))
        return cert, key

    def server_ctx(self, member_id="box", require_client=True):
        return ca.server_context(self.authority.ca_pem, *self.files(member_id), require_client)

    def client_ctx(self, member_id="abc", hours=24):
        return ca.client_context(self.authority.ca_pem, *self.files(member_id, hours))


@pytest.fixture
def pool(tmp_path):
    return Pool(tmp_path)


async def echo(reader, writer):
    with contextlib.suppress(ConnectionError):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    writer.close()


@contextlib.asynccontextmanager
async def listening(handler):
    writers = []

    async def serve(reader, writer):
        writers.append(writer)
        await handler(reader, writer)

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    try:
        yield ("127.0.0.1", server.sockets[0].getsockname()[1])
    finally:
        server.close()
        for writer in writers:
            writer.close()


@contextlib.asynccontextmanager
async def peer(pool, services, allowed=("abc",), ctx=None):
    """A PeerServer offering the given {service: address} to the allowed members."""

    def resolve(member_id, service):
        return services.get(service) if member_id in allowed else None

    server = tunnel.PeerServer(ctx or pool.server_ctx(), resolve)
    port = await server.start("127.0.0.1", 0)
    try:
        yield server, port
    finally:
        await server.close()


async def closed(reader):
    """True once the other side has ended the connection."""
    try:
        return await asyncio.wait_for(reader.read(1), 5) == b""
    except (ConnectionError, ssl.SSLError):
        return True


async def test_bytes_go_to_the_service_and_back(pool):
    async with listening(echo) as address, peer(pool, {"echo": address}) as (_, port):
        reader, writer = await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")
        writer.write(b"hello")
        assert await reader.readexactly(5) == b"hello"
        writer.close()


@pytest.mark.parametrize("member, service", [("abc", "nothing"), ("eve", "echo")])
async def test_refusals(pool, member, service):
    async with listening(echo) as address, peer(pool, {"echo": address}) as (_, port):
        with pytest.raises(tunnel.PeerRefused):
            await tunnel.open_service(pool.client_ctx(member), "127.0.0.1", port, "box", service)


async def test_a_service_that_is_down_is_refused(pool):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        nobody = s.getsockname()
    async with peer(pool, {"echo": nobody}) as (_, port):
        with pytest.raises(tunnel.PeerRefused):
            await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")


async def test_another_member_answering_is_noticed_before_anything_is_sent(pool):
    reached = []

    async def note(reader, writer):
        reached.append(1)

    async with listening(note) as address, peer(pool, {"echo": address}, ctx=pool.server_ctx("mallory")) as (_, port):
        with pytest.raises(tunnel.WrongPeer):
            await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")
        await asyncio.sleep(0.05)
    assert not reached


async def test_certificates_that_do_not_count(pool, tmp_path):
    (tmp_path / "other").mkdir()
    other = Pool(tmp_path / "other")
    stranger = ca.client_context(pool.authority.ca_pem, *other.files("abc"))
    nobody = ca.client_context(pool.authority.ca_pem)
    async with listening(echo) as address, peer(pool, {"echo": address}) as (_, port):
        for ctx in (stranger, nobody, pool.client_ctx(hours=-0.05)):
            with pytest.raises(ConnectionError):
                await tunnel.open_service(ctx, "127.0.0.1", port, "box", "echo")


async def test_no_certificate_is_refused_even_if_the_settings_allow_it(pool):
    anyone = lambda member_id, service: address
    async with listening(echo) as address:
        server = tunnel.PeerServer(pool.server_ctx(require_client=False), anyone)
        port = await server.start("127.0.0.1", 0)
        with pytest.raises(tunnel.PeerRefused):
            await tunnel.open_service(ca.client_context(pool.authority.ca_pem), "127.0.0.1", port, "box", "echo")
        await server.close()


async def test_unreachable_peer(pool):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(ConnectionError):
        await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")


@pytest.mark.parametrize("junk", [b"POOL1 echo\n", b"GET / HTTP/1.1\r\n\r\n", b"\x00" * 4096])
async def test_plain_text_and_garbage_get_nothing(pool, junk):
    reached = []

    async def note(reader, writer):
        reached.append(1)

    async with listening(note) as address, peer(pool, {"echo": address}) as (_, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(junk)
        with contextlib.suppress(ConnectionError):
            assert b"ok" not in await asyncio.wait_for(reader.read(), 5)
        writer.close()
    assert not reached


@pytest.mark.parametrize("line", [b"POOL2 echo\n", b"echo\n", b"POOL1 \n", b"POOL1 a b\n", b"POOL1 " + b"e" * 300])
async def test_bad_first_line_is_refused(pool, line):
    async with listening(echo) as address, peer(pool, {"echo": address, "e" * 300: address}) as (_, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port, ssl=pool.client_ctx())
        writer.write(line)
        with contextlib.suppress(ConnectionError):
            assert await asyncio.wait_for(reader.read(), 5) in (b"", b"no\n")
        writer.close()


@pytest.mark.parametrize("tls", [False, True])
async def test_slow_handshake_is_cut_off(pool, monkeypatch, tls):
    monkeypatch.setattr(tunnel, "HANDSHAKE_TIMEOUT", 0.3)
    monkeypatch.setattr(gate, "HANDSHAKE_TIME", 0.3)
    async with peer(pool, {}) as (_, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port, ssl=pool.client_ctx() if tls else None)
        if tls:
            writer.write(b"POOL1 ec")
        assert await closed(reader)
        writer.close()


async def test_a_silent_peer_times_out(pool):
    async def silent(reader, writer):
        await reader.read()

    server = await asyncio.start_server(silent, "127.0.0.1", 0, ssl=pool.server_ctx())
    port = server.sockets[0].getsockname()[1]
    with pytest.raises(ConnectionError):
        await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo", timeout=0.3)
    server.close()


async def test_either_end_closing_closes_both(pool):
    ended = asyncio.Event()

    async def wait_for_end(reader, writer):
        await reader.read()
        ended.set()

    async def hang_up(reader, writer):
        writer.write(b"bye")
        writer.close()

    async with listening(wait_for_end) as a, listening(hang_up) as b, peer(pool, {"a": a, "b": b}) as (_, port):
        _, writer = await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "a")
        writer.close()
        await asyncio.wait_for(ended.wait(), 5)
        reader, writer = await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "b")
        assert await asyncio.wait_for(reader.read(), 5) == b"bye"
        writer.close()


async def test_ping(pool):
    async with peer(pool, {"ping": True}) as (_, port):
        ms = await tunnel.ping(pool.client_ctx(), "127.0.0.1", port, "box", count=7)
        assert 0 < ms < 500
        with pytest.raises(tunnel.PeerRefused):
            await tunnel.ping(pool.client_ctx("eve"), "127.0.0.1", port, "box")


async def test_ping_needs_permission(pool):
    async with peer(pool, {}) as (_, port):
        with pytest.raises(tunnel.PeerRefused):
            await tunnel.ping(pool.client_ctx(), "127.0.0.1", port, "box")


@contextlib.asynccontextmanager
async def forwarded(pool, handler, allowed=("abc",)):
    """A local port that leads, through the encrypted link, to a service running handler."""
    async with listening(handler) as address, peer(pool, {"svc": address}, allowed) as (server, port):
        forward = tunnel.Forward(pool.client_ctx(), "127.0.0.1", port, "box", "svc")
        local = await forward.start()
        try:
            yield server, forward, local
        finally:
            await forward.close()


async def send(writer, data):
    writer.write(data)
    await writer.drain()


async def test_forward_carries_large_transfers_both_ways_at_once(pool):
    data = os.urandom(50_000_000)
    async with forwarded(pool, echo) as (_, _, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        _, back = await asyncio.wait_for(asyncio.gather(send(writer, data), reader.readexactly(len(data))), 15)
        assert back == data
        writer.close()


async def test_nothing_is_lost_when_the_service_closes_after_sending(pool):
    data = os.urandom(20_000_000)

    async def give(reader, writer):
        writer.write(data)
        writer.close()

    async with forwarded(pool, give) as (_, _, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        assert await asyncio.wait_for(reader.read(), 15) == data
        writer.close()


async def test_nothing_is_lost_when_the_caller_closes_after_sending(pool):
    data = os.urandom(20_000_000)
    got = asyncio.get_running_loop().create_future()

    async def take(reader, writer):
        got.set_result(await reader.read())

    async with forwarded(pool, take) as (_, _, port):
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(data)
        writer.close()
        assert await asyncio.wait_for(got, 15) == data


async def test_many_connections_at_once(pool):
    async def once(port, number):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        data = number.to_bytes(4, "big") * 5000
        _, back = await asyncio.gather(send(writer, data), reader.readexactly(len(data)))
        writer.close()
        return back == data

    async with forwarded(pool, echo) as (_, _, port):
        assert all(await asyncio.wait_for(asyncio.gather(*(once(port, n) for n in range(150))), 15))


@pytest.mark.parametrize("allowed", [(), ("abc",)])
async def test_forward_closes_the_local_connection_when_it_cannot_get_through(pool, allowed):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        nobody = s.getsockname()
    async with peer(pool, {"svc": nobody}, allowed) as (_, port):
        forward = tunnel.Forward(pool.client_ctx(), "127.0.0.1", port, "box", "svc")
        reader, writer = await asyncio.open_connection("127.0.0.1", await forward.start())
        assert await closed(reader)
        writer.close()
        await forward.close()
    reader, writer = await asyncio.open_connection("127.0.0.1", await forward.start())
    assert await closed(reader)
    writer.close()
    await forward.close()


async def test_closing_a_forward_ends_its_connections_and_port(pool):
    async with forwarded(pool, echo) as (_, forward, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await send(writer, b"x")
        await reader.readexactly(1)
        await forward.close()
        assert await closed(reader)
        with pytest.raises(ConnectionError):
            await asyncio.open_connection("127.0.0.1", port)


async def test_one_token_crosses_quickly(pool):
    """Every generated token carries about 8 KB across this link."""
    sockets = []

    async def note(reader, writer):
        sockets.append(writer.get_extra_info("socket"))
        await echo(reader, writer)

    data = os.urandom(8192)
    async with forwarded(pool, note) as (_, _, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        times = []
        for _ in range(300):
            start = time.perf_counter()
            writer.write(data)
            await reader.readexactly(len(data))
            times.append((time.perf_counter() - start) * 1000)
        writer.close()
    median = statistics.median(times)
    print(f"\n8 KB round trip through the tunnel: median {median:.3f} ms")
    assert median < 2


async def test_every_socket_sends_small_pieces_at_once(pool, monkeypatch):
    marked = []
    original = tunnel._no_delay

    def record(writer):
        original(writer)
        marked.append(writer.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

    monkeypatch.setattr(tunnel, "_no_delay", record)
    async with forwarded(pool, echo) as (_, _, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await send(writer, b"x")
        await reader.readexactly(1)
        writer.close()
    assert len(marked) == 4 and all(marked)


async def test_dropping_a_member_cuts_only_their_live_connections(pool):
    async with listening(echo) as address, peer(pool, {"echo": address, "ping": True}, ("abc", "xyz")) as (server, port):
        async def connect(member, service):
            return await tunnel.open_service(pool.client_ctx(member), "127.0.0.1", port, "box", service)

        gone = [await connect("abc", "echo"), await connect("abc", "echo"), await connect("abc", "ping")]
        reader, writer = await connect("xyz", "echo")
        server.drop("abc")
        for r, w in gone:
            assert await closed(r)
            w.close()
        await send(writer, b"still")
        assert await reader.readexactly(5) == b"still"
        writer.close()


async def test_dropping_reaches_through_a_forward(pool):
    ended = asyncio.Event()

    async def service(reader, writer):
        with contextlib.suppress(ConnectionError):
            writer.write(await reader.readexactly(1))
            await reader.read()
        ended.set()

    async with forwarded(pool, service) as (server, _, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await send(writer, b"x")
        await reader.readexactly(1)
        server.drop("abc")
        assert await closed(reader)
        await asyncio.wait_for(ended.wait(), 5)
        writer.close()


async def test_closing_the_server_cuts_everything(pool):
    async with listening(echo) as address, peer(pool, {"echo": address}) as (server, port):
        reader, writer = await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")
        await server.close()
        assert await closed(reader)
        writer.close()
        with pytest.raises(ConnectionError):
            await tunnel.open_service(pool.client_ctx(), "127.0.0.1", port, "box", "echo")
