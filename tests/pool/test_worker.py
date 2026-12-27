"""What a machine does for its lines, with stand-ins for the engine programs."""
import asyncio

import pytest
from test_door import hardware_dict, until

from pool import worker
from pool.ca import MANAGER_ID
from pool.engine import EngineError
from pool.hardware import Hardware
from pool.worker import Worker


class FakeEngines:
    """Makes the Helpers and Leads, and can make any step of theirs fail or hang."""

    def __init__(self):
        self.made, self.fail, self.hang = [], set(), set()
        self.hanging = asyncio.Event()
        engines = self

        class Engine:
            def __init__(self, *args):
                self.alive, self.died, self.api_key = False, asyncio.Event(), "secret"
                engines.made.append(self)

            async def wait_exit(self):
                await self.died.wait()
                return 1

            async def stop(self):
                self.alive = False

        class Helper(Engine):
            async def start(self):
                self.alive = True
                await engines.step("start")
                return 5001

        class Lead(Engine):
            async def start(self, args_for_port):
                self.alive, self.args = True, args_for_port(5002)
                await engines.step("start")
                return 5002

            async def wait_ready(self, timeout, progress=None):
                await engines.step("ready")

        self.Helper, self.Lead = Helper, Lead

    async def step(self, name: str):
        if name in self.hang:
            self.hanging.set()
            await asyncio.sleep(60)
        if name in self.fail:
            raise EngineError(f"{name} failed")


@pytest.fixture
def engines(monkeypatch):
    engines = FakeEngines()
    engines.missing = set()  # helpers that do not answer

    async def ping(links, address, port, id, count=3):
        if id in engines.missing:
            raise ConnectionError("no answer")
        return 0.2

    monkeypatch.setattr(worker.tunnel, "ping", ping)
    monkeypatch.setattr(worker, "Helper", engines.Helper)
    monkeypatch.setattr(worker, "Lead", engines.Lead)
    return engines


@pytest.fixture
async def machine(tmp_path, engines, tiny_model):
    told = []

    async def tell(news, **details):
        told.append((news, details))

    async def fetch(model, progress):
        await engines.step("fetch")
        progress(1.0)
        return tiny_model

    it = Worker(tmp_path, tmp_path, Hardware.from_dict(hardware_dict()), None, tell, fetch)
    it.told = told
    yield it
    await it.stop()


HELPERS = [{"id": "h1", "address": "127.0.0.1", "port": 1, "layers": [6]}]


def lead(machine: Worker, line: int = 2):
    return machine.start_lead(line, "me", [6], 0, HELPERS, {"sha256": "s", "size": 1}, 4096, 2)


async def test_who_may_reach_what(machine):
    await machine.start_helper(1, "boss")
    assert await lead(machine) == {"key": "secret"}
    allowed = {
        ("boss", "rpc.1"): 5001,
        (MANAGER_ID, "llama.2"): 5002,
        (MANAGER_ID, "ping"): 0,
        ("boss", "ping"): 0,
        ("me", "ping"): 0,
        ("h1", "ping"): 0,
    }
    for who in (MANAGER_ID, "boss", "me", "h1", "stranger"):
        for service in ("rpc.1", "rpc.2", "llama.1", "llama.2", "ping", "rpc", "rpc.", "rpc.x", "rpc.-1", "rpc.9", "ssh.1"):
            port = allowed.get((who, service))
            assert machine.resolve(who, service) == (None if port is None else ("127.0.0.1", port)), (who, service)


async def test_an_idle_machine_answers_only_the_managers_ping(machine):
    assert machine.resolve(MANAGER_ID, "ping")
    assert not machine.resolve("boss", "ping") and not machine.resolve("boss", "rpc.1")


async def test_stopping_a_line_closes_it_to_everyone(machine, engines):
    await machine.start_helper(1, "boss")
    await machine.stop_line(1)
    await machine.stop_line(1)
    assert not machine.duties and not engines.made[0].alive
    assert not machine.resolve("boss", "rpc.1") and not machine.resolve("boss", "ping")


async def test_one_line_number_is_used_once(machine, engines):
    await machine.start_helper(1, "boss")
    with pytest.raises(EngineError, match="already"):
        await machine.start_helper(1, "other")
    assert engines.made[0].alive and machine.resolve("boss", "rpc.1")


async def closed(port: int) -> bool:
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        return True
    writer.close()
    return False


@pytest.fixture
def forwards(monkeypatch):
    """The ports the lead opened towards its helpers."""
    ports = []

    class Forward(worker.tunnel.Forward):
        async def start(self):
            ports.append(await super().start())
            return ports[-1]

    monkeypatch.setattr(worker.tunnel, "Forward", Forward)
    return ports


async def nothing_left(machine: Worker, engines: FakeEngines, forwards: list[int]) -> None:
    assert machine.duties == {}
    assert not any(e.alive for e in engines.made)
    for port in forwards:
        assert await closed(port)


async def test_a_helper_that_fails_to_start_cleans_up(machine, engines, forwards):
    engines.fail.add("start")
    with pytest.raises(EngineError, match="start failed"):
        await machine.start_helper(1, "boss")
    await nothing_left(machine, engines, forwards)


@pytest.mark.parametrize("step", ["fetch", "start", "ready"])
async def test_a_lead_that_fails_to_start_cleans_up(machine, engines, forwards, step):
    engines.fail.add(step)
    with pytest.raises(EngineError, match=f"{step} failed"):
        await lead(machine)
    await nothing_left(machine, engines, forwards)
    assert not any(what == "line_failed" for what, _ in machine.told)


@pytest.mark.parametrize("step", ["fetch", "start", "ready"])
async def test_stop_line_ends_a_slow_start(machine, engines, forwards, step):
    engines.hang.add(step)
    starting = asyncio.create_task(lead(machine))
    await asyncio.wait_for(engines.hanging.wait(), 3)
    await asyncio.wait_for(machine.stop_line(2), 1)
    with pytest.raises(EngineError, match="stopped while it was starting"):
        await starting
    await nothing_left(machine, engines, forwards)


async def test_a_lead_names_the_helper_it_cannot_reach(machine, engines, forwards, monkeypatch):
    monkeypatch.setattr(worker, "REACH_PAUSES", (0, 0))
    engines.missing.add("h1")
    assert await lead(machine) == {"unreachable": "h1"}
    await nothing_left(machine, engines, forwards)
    engines.missing.clear()
    assert await lead(machine) == {"key": "secret"}  # the line's number is free again


async def test_stop_line_ends_a_slow_helper_start(machine, engines, forwards):
    engines.hang.add("start")
    starting = asyncio.create_task(machine.start_helper(1, "boss"))
    await asyncio.wait_for(engines.hanging.wait(), 3)
    await asyncio.wait_for(machine.stop(), 1)
    with pytest.raises(EngineError, match="stopped"):
        await starting
    await nothing_left(machine, engines, forwards)


async def test_a_start_nobody_waits_for_any_more_is_undone(machine, engines, forwards):
    engines.hang.add("ready")
    starting = asyncio.create_task(lead(machine))
    await asyncio.wait_for(engines.hanging.wait(), 3)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    await until(lambda: not machine.duties)
    await nothing_left(machine, engines, forwards)


async def test_an_engine_that_dies_is_reported(machine, engines):
    await machine.start_helper(1, "boss")
    engines.made[0].died.set()
    await until(lambda: machine.told)
    assert machine.told == [("line_failed", {"line": 1, "reason": "The engine stopped unexpectedly."})]


async def test_a_lead_tells_how_far_it_is(machine):
    await lead(machine)
    await until(lambda: machine.told)
    assert machine.told[0] == ("progress", {"line": 2, "what": "Fetching the model", "value": 0.5})
