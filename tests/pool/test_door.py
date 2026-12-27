"""The manager's encrypted port, over real TLS on 127.0.0.1, with stand-ins for the engines."""
import asyncio
import contextlib
import hashlib
import json
import time
from pathlib import Path

import aiohttp
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from test_gateway import FakeEngine, ask, line

from pool import __version__, ca, door, screen
from pool.hardware import Hardware
from pool.lines import Model
from pool.manager import Manager
from pool.planner import Device
from pool.wire import Link


def hardware_dict(gb: float = 12.0) -> dict:
    size = int(gb * 1e9)
    return Hardware(
        "Linux", "cpu", 10**10, 10**10, 50, False, [Device("CUDA0", "cuda", size, size, 300.0)], "wired", 1000, True, 10**11
    ).to_dict()


async def until(check, timeout: float = 5) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "gave up waiting"
        await asyncio.sleep(0.01)


class Machine:
    """A member's side of the door: its key, and a session that shows its certificate once it has one."""

    def __init__(self, house: "House"):
        self.house, self.key, self.id, self.connections = house, ca.new_key(), "", 0
        self.session: aiohttp.ClientSession | None = None

    def csr(self) -> str:
        return ca.make_csr(self.key).decode()

    def code(self) -> str:
        return self.house.manager.authority.pairing_code(ca.public_bytes(self.key))

    def connect(self, certificate: str) -> None:
        folder = self.house.folder / f"machine-{self.id}"
        ca.write_private(folder / "cert.pem", certificate.encode())
        ca.write_private(folder / "key.pem", self.key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        ))
        trace = aiohttp.TraceConfig()

        async def count(*_):
            self.connections += 1

        trace.on_connection_create_end.append(count)
        context = ca.client_context(self.house.manager.authority.ca_pem, folder / "cert.pem", folder / "key.pem")
        self.session = self.house.session(context, trace_configs=[trace])

    def post(self, path: str, body: dict):
        return self.session.post(self.house.url + path, json=body)

    async def events(self, path: str, body: dict) -> list[dict]:
        async with self.post(path, body) as answer:
            assert answer.status == 200, await answer.text()
            return [json.loads(x) async for x in answer.content]


class House:
    def __init__(self, folder: Path):
        self.folder, self._sessions, self.url = folder, [], ""
        self.manager = Manager(folder / "manager", "Lab", "127.0.0.1", 7443, 7400)

    def session(self, context, **more) -> aiohttp.ClientSession:
        self._sessions.append(aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context), **more))
        return self._sessions[-1]

    async def open(self) -> None:
        self.runner = await screen.listen(self.manager.door.app, "127.0.0.1", 0, self.manager.contexts[0])
        self.url = f"https://127.0.0.1:{self.runner.port}"
        self.anyone = self.session(ca.client_context(self.manager.authority.ca_pem))

    async def close(self) -> None:
        for session in self._sessions:
            await session.close()
        await self.runner.cleanup()
        self.manager.store.close()

    async def ask_to_join(self, machine: Machine, **changes) -> tuple[int, dict]:
        body = {"request": machine.csr(), "name": "PC", "hardware": hardware_dict(), **changes}
        async with self.anyone.post(self.url + "/join", json=body) as answer:
            return answer.status, await answer.json()

    async def renew(self, machine: Machine, request: str | None = None) -> tuple[int, dict]:
        async with self.anyone.post(self.url + "/renew", json={"request": request or machine.csr()}) as answer:
            return answer.status, await answer.json()

    def member_of(self, machine: Machine):
        key = ca.public_bytes(machine.key)
        return next(m for m in self.manager.store.members() if m.public_key == key)

    async def member(self, name: str = "PC") -> Machine:
        """A machine that joined, was accepted and has its certificate."""
        machine = Machine(self)
        member = self.manager.store.add_pending(name, ca.public_bytes(machine.key), hardware_dict())
        await self.manager.decide(member.id, "accepted")
        machine.id = member.id
        _, answer = await self.renew(machine)
        machine.connect(answer["certificate"])
        return machine

    def serve(self, engine=None, seats: int = 1) -> None:
        desk = self.manager.gateway.desk
        desk.model = "m"
        desk.open(line(len(desk.lines) + 1, engine), seats)

    def seats_free(self) -> bool:
        return all(s.member_id is None for x in self.manager.gateway.desk.lines.values() for s in x.seats)


@pytest.fixture
async def house(tmp_path):
    house = House(tmp_path)
    await house.open()
    yield house
    await house.close()


async def test_ca_is_the_certificate_the_join_link_names(house):
    async with house.anyone.get(house.url + "/ca", ssl=False) as answer:
        pem = await answer.read()
    fingerprint = ca.parse_link(house.manager.join_link).fingerprint
    ca.check_ca(pem, fingerprint)
    assert x509.load_pem_x509_certificate(pem).fingerprint(hashes.SHA256()).hex() == fingerprint


@pytest.mark.parametrize("given, kept", [
    ("Asha's\x00 lap\x1b[31mtop\r\n", "Asha's lap [31mtop"),
    ("x" * 500, "x" * 40),
    ("", "Unnamed machine"),
    (" \t\n\u202e ", "Unnamed machine"),
])
async def test_join_makes_a_pending_member_with_a_clean_name(house, given, kept):
    machine = Machine(house)
    assert await house.ask_to_join(machine, name=given) == (200, {"status": "pending", "code": machine.code()})
    member = house.member_of(machine)
    assert (member.status, member.name) == ("pending", kept)


@pytest.mark.parametrize("change", [
    {"hardware": None},
    {"hardware": {"os": "x"}},
    {"hardware": {**hardware_dict(), "ram_total": -1}},
    {"hardware": {**hardware_dict(), "ram_free": "lots"}},
    {"hardware": {**hardware_dict(), "cpu": "c" * 500}},
    {"hardware": {**hardware_dict(), "link": "carrier pigeon"}},
    {"hardware": {**hardware_dict(), "devices": hardware_dict()["devices"] * 17}},
    {"request": "not a certificate request"},
    {"request": None},
])
async def test_join_refuses_nonsense(house, change):
    status, answer = await house.ask_to_join(Machine(house), **change)
    assert status == 400 and answer["error"]
    assert house.manager.store.members() == []


async def test_join_refuses_a_body_over_64_kb(house):
    status, _ = await house.ask_to_join(Machine(house), name="x" * 70_000)
    assert status == 413 and house.manager.store.members() == []


async def test_the_eleventh_join_in_a_minute_is_told_to_wait(house):
    machine = Machine(house)
    statuses = [(await house.ask_to_join(machine))[0] for _ in range(11)]
    assert statuses == [200] * 10 + [429]


async def test_the_51st_pending_machine_is_turned_away(house):
    known = Machine(house)
    house.manager.store.add_pending("known", ca.public_bytes(known.key), hardware_dict())
    for n in range(49):
        house.manager.store.add_pending("p", bytes([n]), hardware_dict())
    status, _ = await house.ask_to_join(Machine(house))
    assert status == 429 and len(house.manager.store.members("pending")) == 50
    assert (await house.ask_to_join(known))[0] == 200


async def test_renew_gives_a_certificate_only_to_the_accepted(house):
    machine = Machine(house)
    assert await house.renew(machine) == (200, {"status": "unknown", "pool": "Lab"})
    await house.ask_to_join(machine)
    member = house.member_of(machine)
    for status in ("pending", "refused", "removed"):
        house.manager.store.set_status(member.id, status)
        assert (await house.renew(machine))[1] == {"status": status, "pool": "Lab"}
    house.manager.store.set_status(member.id, "accepted")
    _, answer = await house.renew(machine)
    assert answer["status"] == "accepted"
    machine.id = member.id
    machine.connect(answer["certificate"])
    async with machine.session.get(house.url + "/model/resolve/none/file.gguf") as reached:
        assert reached.status == 404  # past the certificate check: there is just no model


async def test_nobody_gets_a_members_certificate_with_another_key(house):
    member, stranger = await house.member(), Machine(house)
    assert "certificate" not in (await house.renew(stranger))[1]
    # The member's own request, altered: the signature no longer matches.
    der = bytearray(x509.load_pem_x509_csr(member.csr().encode()).public_bytes(serialization.Encoding.DER))
    der[-1] ^= 1
    altered = x509.load_der_x509_csr(bytes(der)).public_bytes(serialization.Encoding.PEM).decode()
    status, answer = await house.renew(member, altered)
    assert status == 400 and "certificate" not in answer
    # A repeated request gets a certificate for the member's key, which is useless without that key.
    _, answer = await house.renew(stranger, member.csr())
    stranger.id = "thief"
    with pytest.raises(Exception, match="(?i)key values mismatch|KEY_VALUES_MISMATCH"):
        stranger.connect(answer["certificate"])


async def refused(session: aiohttp.ClientSession, url: str) -> None:
    for method, path in (("GET", "/ws"), ("POST", "/chat"), ("POST", "/resume"), ("POST", "/tools"),
                         ("GET", "/model/resolve/x/file.gguf")):
        headers = {"Upgrade": "websocket", "Connection": "upgrade"} if path == "/ws" else {}
        async with session.request(method, url + path, headers=headers, json=ask() if method == "POST" else None) as answer:
            assert answer.status == 403, path


async def test_without_a_certificate_the_members_paths_are_closed(house):
    await refused(house.anyone, house.url)


async def test_removal_closes_the_paths_even_on_an_open_connection(house):
    machine = await house.member()
    async with machine.session.get(house.url + "/model/resolve/x/file.gguf") as answer:
        assert answer.status == 404
        await answer.read()
    assert machine.connections == 1
    await house.manager.decide(machine.id, "removed")
    await refused(machine.session, house.url)
    assert machine.connections <= 2  # only the refused WebSocket upgrade may need a new one


def status_news(**changes) -> dict:
    return {
        "hardware": hardware_dict(), "port": 1, "sharing": True, "free_now": 5, "available": True, "warn": None,
        "version": __version__, **changes,
    }


@contextlib.asynccontextmanager
async def connected(house: House, machine: Machine):
    async with machine.session.ws_connect(house.url + "/ws") as ws:
        link = Link(ws, {}, lambda *_: None)
        reading = asyncio.create_task(link.run())
        try:
            yield link, reading
        finally:
            await link.close()
            await reading


async def test_a_removed_machines_websocket_is_closed(house):
    machine = await house.member()
    async with connected(house, machine) as (link, reading):
        await link.tell("status", **status_news())
        await until(lambda: machine.id in house.manager.stations)
        await house.manager.decide(machine.id, "removed")
        await asyncio.wait_for(asyncio.shield(reading), 3)
        assert link.closed and machine.id not in house.manager.stations


async def test_another_app_version_is_not_used_and_is_warned(house):
    machine = await house.member()
    async with connected(house, machine) as (link, _):
        await link.tell("status", **status_news(version="0.0.0-other"))
        await until(lambda: machine.id in house.manager.stations)
        station = house.manager.stations[machine.id]
        station.rtt_ms = 0.4
        assert not station.usable and "different version" in station.warn
        await link.tell("status", **status_news())
        await until(lambda: station.available)
        assert station.trouble is None


@pytest.mark.parametrize("odd", [
    {"port": "22"}, {"port": 0}, {"port": 99999}, {"free_now": -1}, {"free_now": 1e400}, {"free_now": "x"},
    {"hardware": {}}, {"hardware": None}, {"hardware": {**hardware_dict(), "ram_total": float("nan")}},
    {"hardware": {**hardware_dict(), "devices": "CUDA0"}}, {"warn": {"a": 1}},
])
async def test_odd_news_from_a_machine_never_breaks_the_managers_screen(house, odd):
    machine = await house.member()
    async with connected(house, machine) as (link, _):
        await link.tell("status", **status_news())
        await until(lambda: machine.id in house.manager.stations)
        await link.tell("status", **{**status_news(), **odd})
        await link.tell("status", **{**status_news(), "warn": "On battery"})
        station = house.manager.stations[machine.id]
        await until(lambda: station.trouble == "On battery")  # still listening
        json.dumps(house.manager.state(), allow_nan=False)
        assert isinstance(station.port, int) and 0 < station.port < 65536


async def test_a_copied_machine_folder_is_noticed(house):
    machine = await house.member("PC")
    for _ in range(6):  # two apps with one identity push each other out again and again
        ws = await machine.session.ws_connect(house.url + "/ws")
    await until(lambda: any("two computers" in e["text"] for e in house.manager.state()["events"]))
    await ws.close()


async def test_tool_replies_travel_as_events_and_keep_every_byte(house):
    class Raw(FakeEngine):
        async def raw(self, body):
            yield bytes(range(256)) * 4000
            yield b"\n\n"

    house.serve(Raw())
    machine = await house.member()
    events = await machine.events("/tools", ask(tools=[{"type": "function"}]))
    assert "".join(e.get("raw", "") for e in events).encode("latin-1") == bytes(range(256)) * 4000 + b"\n\n"
    assert events[-1] == {"end": "stop"} and max(len(json.dumps(e)) for e in events) < 1_000_000


@pytest.fixture
def model(house, tmp_path):
    data = bytes(range(256)) * 4096
    path = tmp_path / "model.gguf"
    path.write_bytes(data)
    house.manager.model = Model("Tiny", path, hashlib.sha256(data).hexdigest(), len(data), "Q8", None, 4096, 1)
    return house.manager.model, data


async def test_model_serves_only_the_current_model_and_supports_ranges(house, model):
    model, data = model
    machine = await house.member()
    url = f"{house.url}/model/resolve/{model.sha256}/file.gguf"
    async with machine.session.get(url) as answer:
        assert answer.status == 200 and await answer.read() == data
    async with machine.session.get(url, headers={"Range": "bytes=1000-1999"}) as answer:
        assert answer.status == 206 and await answer.read() == data[1000:2000]
    async with machine.session.get(url, headers={"Range": f"bytes={len(data) - 10}-"}) as answer:
        assert answer.status == 206 and await answer.read() == data[-10:]
    async with machine.session.get(f"{house.url}/model/resolve/{'0' * 64}/file.gguf") as answer:
        assert answer.status == 404


async def test_a_reply_is_start_text_and_end(house):
    house.serve()
    machine = await house.member()
    events = await machine.events("/chat", ask())
    assert events[0]["start"] and events[0]["prompt"] == len(b"hello|") and events[0]["thinking"] is False
    assert events[-1]["end"] == "stop" and events[-1]["tokens"] > 0
    assert all(set(e) == {"text"} for e in events[1:-1])
    text = "".join(e["text"] for e in events[1:-1])
    assert len(text.encode()) >= 80
    again = await machine.events("/resume", {"chat": events[0]["start"], "seen": 7})
    assert "".join(e.get("text", "") for e in again) == text[7:] and again[-1]["end"] == "stop"


async def test_a_quiet_reply_sends_wait_notes(house, monkeypatch):
    monkeypatch.setattr(door, "WAITING_NOTE", 0.1)
    machine = await house.member()
    house.manager.gateway.desk.model = "m"  # a model, but no line yet
    asyncio.get_running_loop().call_later(1.3, house.serve)
    events = await machine.events("/chat", ask(max_tokens=3))
    assert events[0] == {"wait": True}
    assert events[-1]["end"] == "length"


@pytest.mark.parametrize("serve, body, status", [(False, ask(), 503), (True, {"messages": []}, 400)])
async def test_a_reply_that_cannot_be_written_is_an_error_event(house, serve, body, status):
    if serve:
        house.serve()
    machine = await house.member()
    events = await machine.events("/chat", body)
    assert len(events) == 1 and events[0]["status"] == status and events[0]["error"]


async def test_a_resume_that_is_incomplete_is_refused(house):
    machine = await house.member()
    for body in ({}, {"chat": 1, "seen": 0}, {"chat": "x", "seen": -1}, {"chat": "x", "seen": "0"}):
        async with machine.post("/resume", body) as answer:
            assert answer.status == 400, body


async def test_resume_of_someone_elses_chat_is_refused(house):
    house.serve(FakeEngine(pace=0.01, length=2000))
    owner, other = await house.member("a"), await house.member("b")
    async with owner.post("/chat", ask()) as answer:
        id = json.loads(await answer.content.readline())["start"]
        events = await other.events("/resume", {"chat": id, "seen": 0})
        assert [set(e) for e in events] == [{"error", "status"}]
        assert id in house.manager.gateway.chats  # and the owner's reply goes on
        assert "text" in json.loads(await answer.content.readline())
    await until(house.seats_free)
    events = await other.events("/resume", {"chat": id, "seen": 0})
    assert [set(e) for e in events] == [{"error", "status"}]


async def test_hanging_up_mid_reply_frees_the_seat_quickly(house):
    house.serve(FakeEngine(pace=0.01, length=5000))
    machine = await house.member()
    answer = await machine.post("/chat", ask())
    await answer.content.readline()
    await answer.content.readline()
    assert not house.seats_free()
    answer.close()
    await until(lambda: house.seats_free() and not house.manager.gateway.chats, timeout=1)


async def test_removal_cuts_a_reply_being_received(house):
    house.serve(FakeEngine(pace=0.01, length=5000))
    machine = await house.member()
    async with machine.post("/chat", ask()) as answer:
        await answer.content.readline()
        await house.manager.decide(machine.id, "removed")
        rest = b""
        with contextlib.suppress(aiohttp.ClientError):
            rest = await asyncio.wait_for(answer.content.read(), 3)
        assert b'"end"' not in rest
    await until(house.seats_free, timeout=1)


class SlowRaw(FakeEngine):
    """A reply with tools that never ends by itself."""

    async def raw(self, body):
        yield b"data: x\n\n"
        await asyncio.sleep(60)


async def test_removal_cuts_a_reply_with_tools_too(house):
    house.serve(SlowRaw())
    machine = await house.member()
    async with machine.post("/tools", ask(stream=True, tools=[{"type": "function"}])) as answer:
        await answer.content.readline()
        await house.manager.decide(machine.id, "removed")
        await until(house.seats_free, timeout=1)


@contextlib.asynccontextmanager
async def open_chats(machine: Machine, path: str, body: dict, count: int, send_after: float = 0):
    """Sends `count` requests at once and yields their statuses. Those let in stay open meanwhile.
    With send_after, each body follows that long after its headers."""
    statuses, hold = [], asyncio.Event()

    async def later():
        yield b" "  # sends the headers
        await asyncio.sleep(send_after)
        yield json.dumps(body).encode()

    async def one():
        how = {"data": later()} if send_after else {"json": body}
        async with machine.session.post(machine.house.url + path, **how) as answer:
            statuses.append(answer.status)
            await hold.wait()

    tasks = [asyncio.create_task(one()) for _ in range(count)]
    try:
        yield statuses
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_the_17th_chat_at_once_is_refused(house):
    house.manager.gateway.desk.model = "m"
    machine, other = await house.member("a"), await house.member("b")
    house.serve(FakeEngine(pace=0.05, length=5000))
    async with open_chats(machine, "/chat", ask(), 16) as statuses:
        await until(lambda: len(statuses) == 16 and len(house.manager.gateway.chats) == 16)
        assert statuses == [200] * 16
        async with machine.post("/chat", ask()) as answer:
            assert answer.status == 429
        async with other.post("/chat", ask()) as answer:
            assert answer.status == 200


async def test_slow_request_bodies_do_not_get_past_the_limit(house):
    machine = await house.member()
    house.serve(FakeEngine(pace=0.05, length=5000))
    async with open_chats(machine, "/chat", ask(), 30, send_after=0.5) as statuses:
        await until(lambda: len(statuses) == 30)
        assert statuses.count(200) <= door.CHATS_AT_ONCE


async def test_requests_with_tools_count_towards_the_limit(house):
    machine = await house.member()
    house.serve(SlowRaw(), seats=40)
    body = ask(stream=True, tools=[{"type": "function"}])
    async with open_chats(machine, "/tools", body, 16) as statuses:
        await until(lambda: len(statuses) == 16)
        async with machine.post("/tools", body) as answer:
            assert answer.status == 429
