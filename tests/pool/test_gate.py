import asyncio
import contextlib

import pytest

from pool import ca, gate
from pool.gate import Gate


class Echo(asyncio.Protocol):
    def connection_made(self, transport):
        self.transport = transport

    def data_received(self, data):
        self.transport.write(data)


@pytest.fixture
async def door(tmp_path):
    authority = ca.Authority.load_or_create(tmp_path, "Lab")
    for name in ("manager", "box"):
        key = ca.load_or_create_key(tmp_path / f"{name}.key")
        ca.write_private(tmp_path / f"{name}.pem", authority.issue(ca.make_csr(key), name))
    its = Gate(ca.server_context(authority.ca_pem, tmp_path / "manager.pem", tmp_path / "manager.key", require_client=False), Echo)
    its.address = await its.start("127.0.0.1", 0)
    its.stranger = ca.client_context(authority.ca_pem)
    its.member = ca.client_context(authority.ca_pem, tmp_path / "box.pem", tmp_path / "box.key")
    yield its
    await its.close()


async def visit(door, context):
    reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", door.address, ssl=context), 5)
    writer.write(b"hi")
    assert await asyncio.wait_for(reader.readexactly(2), 5) == b"hi"
    return reader, writer


async def test_one_address_cannot_take_every_connection(door, monkeypatch):
    monkeypatch.setattr(gate, "PER_ADDRESS", 5)
    open_ones = [await visit(door, door.stranger) for _ in range(5)]
    with pytest.raises((OSError, asyncio.IncompleteReadError)):
        await visit(door, door.stranger)
    open_ones[0][1].close()
    await asyncio.sleep(0.1)
    open_ones[0] = await visit(door, door.stranger)
    for _, writer in open_ones:
        writer.close()


async def test_visitors_who_never_shake_hands_count_too(door, monkeypatch):
    monkeypatch.setattr(gate, "PER_ADDRESS", 5)
    monkeypatch.setattr(gate, "HANDSHAKE_TIME", 0.5)
    silent = [await asyncio.open_connection("127.0.0.1", door.address) for _ in range(5)]
    await asyncio.sleep(0.1)
    with pytest.raises((OSError, asyncio.IncompleteReadError)):
        await visit(door, door.member)
    await asyncio.sleep(0.8)  # by now they were shown out
    _, writer = await visit(door, door.member)
    for _, w in [*silent, (None, writer)]:
        w.close()


async def test_strangers_may_not_stay_but_members_may(door, monkeypatch):
    await door.close()
    monkeypatch.setattr(gate, "STRANGER_TIME", 0.3)
    door.address = await door.start("127.0.0.1", 0)
    stranger, member = await visit(door, door.stranger), await visit(door, door.member)
    with contextlib.suppress(ConnectionError):
        assert await asyncio.wait_for(stranger[0].read(), 3) == b""
    member[1].write(b"yo")
    assert await member[0].readexactly(2) == b"yo"
    for _, writer in (stranger, member):
        writer.close()


async def test_it_keeps_going_when_accepting_fails(door, monkeypatch):
    loop, real, fails = asyncio.get_running_loop(), asyncio.get_running_loop().sock_accept, [1, 1]

    async def flaky(sock):
        if fails:
            fails.pop()
            raise OSError(24, "Too many open files")
        return await real(sock)

    monkeypatch.setattr(loop, "sock_accept", flaky)
    await door.close()
    door.address = await door.start("127.0.0.1", 0)
    _, writer = await visit(door, door.member)
    writer.close()
