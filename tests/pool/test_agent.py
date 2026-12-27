"""The machine app, against the manager's real port, with stand-ins for the engines."""
import asyncio
import hashlib
import os
from dataclasses import replace

import pytest
from test_door import hardware_dict, house, until  # noqa: F401

from pool import agent as module
from pool import ca, catalog, hardware
from pool.agent import Agent, Options
from pool.hardware import Hardware
from pool.lines import Model


@pytest.fixture
async def machine(house, tmp_path, monkeypatch):  # noqa: F811
    async def look_around(self):
        self.bin_dir, self.hardware = tmp_path, Hardware.from_dict(hardware_dict())

    monkeypatch.setattr(Agent, "_look_around", look_around)
    monkeypatch.setattr(hardware, "quick_status", lambda hw: {"free": {"CUDA0": 12 * 10**9}, "ram_free": 10**10, "plugged": True})
    house.manager.join_link = house.manager.join_link.replace(":7443/", f":{house.runner.port}/")
    running = []

    async def start(accept: bool = True) -> Agent:
        it = Agent(Options(tmp_path / "machine", port=0, ui_port=0))
        if "fingerprint" not in it.settings:
            await it.join(house.manager.join_link, "Asha's PC")
        running.append(asyncio.create_task(it.run()))
        if accept:
            await until(lambda: house.manager.store.members())
            (member,) = house.manager.store.members()
            if member.status == "pending":
                await house.manager.decide(member.id, "accepted")
            await until(lambda: it.link)
        return it

    async def stop() -> None:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        running.clear()

    start.stop = stop
    yield start
    await stop()


async def test_both_screens_show_the_same_code(house, machine):  # noqa: F811
    it = await machine(accept=False)
    await until(lambda: it.code)
    (pending,) = house.manager.state()["pending"]
    assert it.code == pending["code"] and len(it.code) == 7


def make_stale(house, it: Agent) -> None:  # noqa: F811
    """As if the machine had been off for longer than its certificate lasts."""
    (member,) = house.manager.store.members()
    (it.folder / "machine.pem").write_bytes(house.manager.authority.issue(ca.make_csr(it.key), member.id, hours=-0.05))


async def test_a_machine_that_was_off_for_days_comes_back_by_itself(house, machine):  # noqa: F811
    it = await machine()
    await machine.stop()
    await until(lambda: not house.manager.stations)
    make_stale(house, it)
    again = await machine()
    assert ca.expires_in(again._certificate) > 3600
    await until(lambda: house.manager.stations)


async def test_a_machine_that_slept_for_days_comes_back_by_itself(house, machine):  # noqa: F811
    it = await machine()
    make_stale(house, it)
    for context in (it.links, it._door_context, it._to_manager):
        context.load_cert_chain(it.folder / "machine.pem", it.folder / "machine.key")
    before = it.link
    await before.close()
    await until(lambda: it.link and it.link is not before, 10)
    assert ca.expires_in(it._certificate) > 3600


@pytest.fixture
def pool_model(house, tiny_model):  # noqa: F811
    data = tiny_model.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    house.manager.model = Model("tiny", tiny_model, sha, len(data), "F32", None, 512, 1)
    return {"sha256": sha, "size": len(data)}


async def test_a_model_is_checked_once_and_not_before_every_start(machine, pool_model, monkeypatch):
    it, checked = await machine(), []
    check = catalog.sha256_file
    monkeypatch.setattr(catalog, "sha256_file", lambda path: checked.append(path) or check(path))
    path = await it._fetch_model(pool_model, lambda done: None)
    assert path.stat().st_size == pool_model["size"] and len(checked) == 1
    assert await it._fetch_model(pool_model, lambda done: None) == path and len(checked) == 1
    path.write_bytes(b"x" * pool_model["size"])  # changed behind our back: checked again, and fetched again
    await it._fetch_model(pool_model, lambda done: None)
    assert check(path) == pool_model["sha256"]


async def test_a_model_name_cannot_lead_out_of_the_folder(machine):
    it = await machine()
    with pytest.raises(ValueError, match="bad model name"):
        await it._fetch_model({"sha256": "../../x", "size": 1}, lambda done: None)


async def test_old_models_and_leftovers_make_room(machine, tmp_path):
    it, folder = await machine(), tmp_path / "models"
    folder.mkdir()
    for age, name in enumerate(("new.gguf", "old.gguf", "older.gguf", "other.gguf.part", "wanted.gguf.part")):
        (folder / name).write_bytes(b"x" * 100)
        os.utime(folder / name, (1000 - age, 5000 + age))  # last use and last change disagree
    it._make_room(folder / "wanted.gguf", 1000)
    assert sorted(p.name for p in folder.iterdir()) == ["new.gguf", "wanted.gguf.part"]


async def test_a_half_finished_download_counts_as_room(machine, tmp_path, monkeypatch):
    it = await machine()
    monkeypatch.setattr(module.psutil, "disk_usage", lambda path: type("Usage", (), {"free": 1_000_000_500}))
    (tmp_path / "wanted.gguf.part").write_bytes(b"x" * 600)
    it._make_room(tmp_path / "wanted.gguf", 1000)
    with pytest.raises(OSError, match="The disk has 1 GB free"):
        it._make_room(tmp_path / "another.gguf", 1000)


@pytest.mark.parametrize("shared, before, after, rests", [
    (False, 900_000_000, 100_000_000, True),
    (False, 900_000_000, 300_000_000, False),
    (False, 250_000_000, 100_000_000, False),  # it was that full from the start
    (True, 4_000_000_000, 500_000_000, True),
    (True, 4_000_000_000, 1_500_000_000, False),
])
async def test_a_machine_rests_when_someone_else_needs_the_memory(machine, monkeypatch, shared, before, after, rests):
    it = await machine()
    it.hardware = replace(it.hardware, shared=shared)
    it.pool = {"ready": True}

    def left(size: int) -> None:
        # On shared memory, the device's own figure leaves room for the person, and may well be 0 while all is fine.
        now = {"free": {"CUDA0": 0 if shared else size}, "ram_free": size if shared else 10**10, "plugged": True}
        monkeypatch.setattr(hardware, "quick_status", lambda hw: now)

    left(before)
    assert it._look(False)["available"]
    left(after)
    assert it._look(False)["warn"] == ("Another program needs the memory" if rests else None)
