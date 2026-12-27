import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool import lines
from pool.desk import Desk
from pool.gguf import ModelInfo
from pool.hardware import Hardware
from pool.lines import Lines, Model, Station
from pool.planner import Device
from pool.wire import RemoteError

GB = 1_000_000_000


def model(size_gb=8.0, name="m", layers=8):
    size = int(size_gb * GB)
    info = ModelInfo(
        arch="llama", name=name, layers=layers, hidden=4096, context=8192, vocab=32000,
        layer_bytes=(size // layers,) * layers, expert_bytes=(0,) * layers, input_bytes=0, output_bytes=10_000_000,
        kv_per_token=(1000,) * layers, experts=0, experts_used=0, file_bytes=size, chat_template=True,
    )
    return Model(name, Path("x.gguf"), name * 64, size, "Q4", info, 4096, 2)


class FakeLink:
    def __init__(self):
        self.asked, self.trouble, self.gate, self.unreachable = [], {}, asyncio.Event(), None
        self.gate.set()

    async def ask(self, question, timeout=30, **details):
        self.asked.append((question, details))
        if question == "start_lead":
            await self.gate.wait()
        if question in self.trouble:
            raise RemoteError(self.trouble[question])
        if question == "start_lead":
            return {"unreachable": self.unreachable} if self.unreachable else {"key": "k"}

    def questions(self):
        return [q for q, _ in self.asked]


class FakeEngine:
    async def tokens(self, text, start=False):
        return [1]

    async def write(self, body):
        yield {"stop": True, "timings": {"predicted_n": 16, "predicted_per_token_ms": 7}}


@pytest.fixture
async def pool(monkeypatch):
    monkeypatch.setattr(lines, "SETTLE", 0)
    closed, notes = [], []

    async def open_engine(station, line_id, key):
        async def close():
            closed.append(line_id)
        return FakeEngine(), SimpleNamespace(close=close)

    desk, stations = Desk(), {}
    it = Lines(desk, stations, open_engine, lambda kind, text: notes.append(text))

    def add(name, gb=12.0, link="wired", bandwidth=300.0):
        size = int(gb * GB)
        hw = Hardware("Linux", "cpu", GB, GB, 50, False, [Device("CUDA0", "cuda", size, size, bandwidth)], link, 1000, True, size)
        station = stations[name] = Station(name, name, "10.0.0.1", FakeLink(), hw, 7444, rtt_ms=0.4)
        it.poke()
        return station

    def ready():
        return sorted((sorted(s.id for s in r.stations) for r in it.running.values() if r.state == "ready"))

    async def until(check, timeout=5):
        end = time.monotonic() + timeout
        while not check():
            assert time.monotonic() < end, "gave up waiting"
            await asyncio.sleep(0.01)

    task = asyncio.create_task(it.run())
    yield SimpleNamespace(lines=it, desk=desk, stations=stations, add=add, ready=ready, until=until, closed=closed, notes=notes)
    task.cancel()


async def test_two_copies_start_and_the_third_machine_is_spare(pool):
    for name in "abc":
        pool.add(name)
    pool.lines.use(model())
    await pool.until(lambda: len(pool.ready()) == 2)
    assert len(pool.desk.lines) == 2
    assert all(x.measured_ms == 7 for x in pool.desk.lines.values())
    idle = [s for s in pool.stations.values() if not s.link.asked]
    assert len(idle) == 1


async def test_small_machines_share_a_copy_and_helpers_start_first(pool):
    a, b = pool.add("a", 6.5), pool.add("b", 6.5)
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a", "b"]])
    lead = next(s for s in (a, b) if "start_lead" in s.link.questions())
    helper = b if lead is a else a
    assert helper.link.asked[0] == ("start_helper", {"line": next(iter(pool.lines.running)), "lead": lead.id})
    details = lead.link.asked[0][1]
    assert [h["id"] for h in details["helpers"]] == [helper.id]
    assert sum(details["layers"]) + sum(details["helpers"][0]["layers"]) == 8


async def test_a_lost_machine_ends_its_line_and_another_takes_over(pool):
    a = pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a"]])
    b = pool.add("b")
    await pool.until(lambda: pool.ready() == [["a"], ["b"]])
    first = next(r.id for r in pool.lines.running.values() if r.stations == [a])
    c = pool.add("c")
    await asyncio.sleep(0.1)
    assert not c.link.asked
    del pool.stations["a"]
    pool.lines.poke()
    await pool.until(lambda: pool.ready() == [["b"], ["c"]])
    assert first in pool.closed and first not in pool.desk.lines
    assert "stop_line" not in a.link.questions()
    assert b.link.questions() == ["start_lead"]


async def test_leaving_politely_waits_for_the_chat(pool):
    a = pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a"]])
    seat = await pool.desk.take("ann", [1])
    a.available = False
    pool.lines.poke()
    await pool.until(lambda: seat.line.leaving)
    await asyncio.sleep(0.1)
    assert "stop_line" not in a.link.questions()
    pool.desk.give_back(seat)
    await pool.until(lambda: not pool.lines.running)
    assert a.link.questions() == ["start_lead", "stop_line"]


async def test_nobody_waits_forever_for_a_chat(pool):
    pool.lines.drain_limit = 0.2
    a = pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a"]])
    await pool.desk.take("ann", [1])
    a.available = False
    pool.lines.poke()
    await pool.until(lambda: not pool.lines.running, 2)


async def test_failures_are_explained_and_retried_later_each_time(pool, monkeypatch):
    a = pool.add("a")
    a.link.trouble["start_lead"] = "the graphics driver is too old"
    pool.lines.use(model())
    await pool.until(lambda: a.link.questions().count("start_lead") == 2)
    assert pool.lines.error == "a: the graphics driver is too old"
    assert pool.notes == ["a: the graphics driver is too old"] * 2
    await asyncio.sleep(0.2)
    assert a.link.questions().count("start_lead") == 2
    assert 4 < pool.lines._rest_until["a"] - time.monotonic() <= 5
    b = pool.add("b")
    await pool.until(lambda: pool.ready() == [["b"]])
    assert pool.lines.error is None
    assert b.link.questions() == ["start_lead"]


async def test_an_engine_that_dies_is_replaced(pool):
    a = pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a"]])
    old = next(iter(pool.lines.running))
    pool.lines.failed(a, old, "The engine stopped unexpectedly.")
    await pool.until(lambda: pool.ready() == [["a"]] and old not in pool.lines.running)
    pool.lines.failed(a, old, "late news about a line that is gone")
    assert pool.ready() == [["a"]]


async def test_a_split_machine_that_moves_to_wifi_is_let_go(pool):
    a = pool.add("a", 6.5)
    pool.add("b", 6.5)
    pool.lines.use(model())
    await pool.until(lambda: pool.ready() == [["a", "b"]])
    a.hardware.link = "wifi"
    pool.lines.poke()
    await pool.until(lambda: not pool.lines.running)
    pool.add("c", 6.5)
    await pool.until(lambda: pool.ready() == [["b", "c"]])


async def test_changing_the_model_stops_a_load_that_is_under_way(pool):
    a = pool.add("a")
    a.link.gate.clear()
    pool.lines.use(model(name="m"))
    await pool.until(lambda: "start_lead" in a.link.questions())
    a.link.gate.set()
    pool.lines.use(model(name="n"))
    await pool.until(lambda: pool.ready() == [["a"]])
    (running,) = pool.lines.running.values()
    assert running.model.name == "n" and pool.desk.lines[running.id].model == "n" * 64
    pool.lines.use(None)
    await pool.until(lambda: not pool.lines.running)
    assert a.link.questions()[-1] == "stop_line"


async def test_more_copies_start_when_people_wait(pool, monkeypatch):
    monkeypatch.setattr(lines, "CROWDED", 0.1)
    for name in "abc":
        pool.add(name)
    pool.lines.use(model())
    await pool.until(lambda: len(pool.ready()) == 2)
    waiting = [asyncio.create_task(pool.desk.take(f"p{n}", [n])) for n in range(5)]
    await pool.until(lambda: len(pool.ready()) == 3)
    await asyncio.wait_for(asyncio.gather(*waiting), 1)


async def test_trust_needs_every_machine_of_the_line(pool):
    a, b = pool.add("a", 6.5), pool.add("b", 6.5)
    a.trusted = True
    pool.lines.use(model())
    await pool.until(lambda: pool.ready())
    (line,) = pool.desk.lines.values()
    assert not line.trusted
    b.trusted = True
    pool.lines.retrust()
    assert line.trusted


async def test_a_helper_its_lead_cannot_reach_is_named_and_left_out(pool, monkeypatch):
    a, b = pool.add("a", 6.5), pool.add("b", 6.5)
    a.link.unreachable, b.link.unreachable = "b", "a"
    pool.lines.use(model())
    await pool.until(lambda: len(pool.notes) >= 2)
    blamed = pool.notes[0][0]
    other = "b" if blamed == "a" else "a"
    assert pool.notes[0] == f"{blamed}: {other} can't reach port 7444 on this machine. Allow it through its firewall."


async def test_a_helper_that_goes_quiet_is_replaced_after_three_misses(pool):
    pool.add("a", 6.5), pool.add("b", 6.5)
    pool.lines.use(model())
    await pool.until(lambda: pool.ready())
    (r,) = pool.lines.running.values()
    helper, lead = r.stations
    for times in ({helper.id: None}, {helper.id: None}, {helper.id: 0.3}, {helper.id: None}, {helper.id: None},
                  {"stranger": None}, {lead.id: None}):
        pool.lines.peers(lead, times)
    pool.lines.peers(helper, {helper.id: None})  # only the lead's word counts
    assert r.state == "ready"
    pool.lines.peers(lead, {helper.id: None})
    assert r.state == "draining" and pool.lines.error.startswith(f"{helper.id}: {lead.id} can't reach")


async def test_an_engine_that_hangs_is_replaced(pool, monkeypatch):
    a = pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready())
    (old,) = pool.desk.lines.values()
    old.stuck = True
    pool.lines.poke()
    await pool.until(lambda: pool.ready() and old.id not in pool.lines.running)
    assert a.link.questions() == ["start_lead", "stop_line", "start_lead"]
    (line,) = pool.desk.lines.values()
    line.down, line.down_since = True, time.monotonic() - lines.DOWN_LIMIT + 60
    pool.lines.poke()
    await asyncio.sleep(0.1)
    assert line.id in pool.lines.running  # it may still come back
    line.down_since -= 61
    pool.lines.poke()
    await pool.until(lambda: line.id not in pool.lines.running)


async def test_choosing_the_same_model_again_keeps_the_copies(pool):
    pool.add("a")
    pool.lines.use(model())
    await pool.until(lambda: pool.ready())
    kept = list(pool.lines.running)
    pool.lines.use(model())
    await asyncio.sleep(0.1)
    assert list(pool.lines.running) == kept and pool.ready() == [["a"]]


async def test_a_machine_that_failed_is_counted_on_for_less(pool):
    """Its free memory may be less than it says, so the same plan would only fail again."""
    a = pool.add("a", 10)
    a.link.trouble["start_lead"] = "out of memory"
    pool.lines.use(model())
    await pool.until(lambda: pool.lines._failures.get("a") == 2)
    assert pool.lines._careful(a).devices[0].free == int(10 * GB * 0.9**2)
    pool.lines._rest_until.clear()
    pool.lines.poke()
    await asyncio.sleep(0.1)
    assert a.link.questions().count("start_lead") == 2  # now the model does not fit it any more
