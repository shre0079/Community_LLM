"""The manager's screen API, served on 127.0.0.1 and used the way the page uses it."""
import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from test_catalog import REPO, hub  # noqa: F401  (a local stand-in for Hugging Face)
from test_door import hardware_dict, until
from test_lines import FakeEngine, FakeLink

from pool import lines, manager_api, screen
from pool.gateway import Chat
from pool.lines import Station
from pool.manager import Manager, read_hardware

SIGNED = {"X-Pool": "1"}
NUMBER = (int, float)
NONE = type(None)


class Screen:
    """A manager that is not running, its screen, and a browser."""

    def __init__(self, folder: Path):
        self.folder = folder

    async def open(self, sign_in: bool = True) -> None:
        self.manager = m = Manager(self.folder, "Lab", "127.0.0.1", 7443, 7400)
        m.internet = aiohttp.ClientSession()
        app, self.token = manager_api.app(m)
        self.runner = await screen.listen(app, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.browser = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))
        if sign_in:
            await self.post("/api/login", {"token": self.token})

    async def close(self) -> None:
        if self.manager._fetch:
            self.manager._fetch.cancel()
        await self.manager.lines.stop()
        await self.browser.close()
        await self.manager.internet.close()
        await self.runner.cleanup()
        self.manager.store.close()

    async def post(self, path: str, body: dict | None = None, status: int = 200, headers: dict = SIGNED) -> dict:
        async with self.browser.post(self.url + path, json=body or {}, headers=headers) as answer:
            assert answer.status == status, f"{path}: {answer.status} {await answer.text()}"
            return await answer.json()

    async def get(self, path: str, status: int = 200, headers: dict | None = None):
        async with self.browser.get(self.url + path, headers=headers) as answer:
            assert answer.status == status, f"{path}: {answer.status} {await answer.text()}"
            return await answer.json()

    async def state(self) -> dict:
        state = await self.get("/api/state")
        check_contract(state)
        return state

    async def model(self, state: str, timeout: float = 10) -> dict:
        """Waits until the model is in that state."""
        await until(lambda: (self.manager.model_state() or {}).get("state") == state, timeout)
        return (await self.state())["model"]

    def pending(self, name: str = "PC") -> str:
        key = name.encode()
        return self.manager.store.add_pending(name, key, hardware_dict()).id

    def arrive(self, id: str, **changes) -> Station:
        name = self.manager.store.member(id).name
        station = Station(id, name, "127.0.0.1", FakeLink(), read_hardware(hardware_dict()), 7444, rtt_ms=0.4, **changes)
        self.manager.arrived(station)
        return station

    @contextlib.asynccontextmanager
    async def lines_running(self):
        """Builds lines for real, on stand-ins for the machines' engines."""
        async def open_engine(station, line, key):
            async def close():
                pass
            return FakeEngine(), SimpleNamespace(close=close)

        self.manager.lines._open_engine = open_engine
        task = asyncio.create_task(self.manager.lines.run())
        try:
            yield
        finally:
            task.cancel()


def fields(value: dict, **types) -> None:
    for name, kind in types.items():
        assert name in value, f"{name} is missing"
        assert isinstance(value[name], kind), f"{name} is {value[name]!r}"


def check_contract(state: dict) -> None:
    fields(state, pool=dict, pending=list, members=list, model=(dict, NONE), lines=list, chats=list, events=list)
    fields(state["pool"], name=str, link=str)
    for p in state["pending"]:
        fields(p, id=str, name=str, code=str, summary=str, os=str, since=NUMBER)
    for m in state["members"]:
        fields(m, id=str, name=str, online=bool, trusted=bool, summary=str, os=str, free_gb=NUMBER, total_gb=NUMBER,
               link=str, rtt_ms=(*NUMBER, NONE), line=(int, NONE), role=(str, NONE), warn=(str, NONE))
        assert m["role"] in ("lead", "helper", "spare", None)
    if model := state["model"]:
        fields(model, name=str, file=str, quant=str, size_gb=NUMBER, state=str, progress=NUMBER, error=(str, NONE))
        assert model["state"] in ("downloading", "loading", "ready", "waiting", "failed")
        assert 0 <= model["progress"] <= 1
    for line in state["lines"]:
        fields(line, id=int, state=str, progress=NUMBER, stages=list, ms_estimate=NUMBER, ms_measured=(*NUMBER, NONE),
               first_word_ms=(*NUMBER, NONE), chats=int)
        assert line["state"] in ("loading", "ready", "draining", "failed")
        for stage in line["stages"]:
            fields(stage, member=str, name=str, layers=int, role=str)
    for chat in state["chats"]:
        fields(chat, member=str, line=(int, NONE), tokens=int, state=str, moves=int)
    for event in state["events"]:
        fields(event, t=NUMBER, kind=str, text=str)


@pytest.fixture
async def ui(tmp_path, monkeypatch):
    monkeypatch.setattr(lines, "SETTLE", 0)
    it = Screen(tmp_path / "manager")
    await it.open()
    yield it
    await it.close()


# Who may use it


async def test_a_wrong_token_or_no_cookie_is_401(tmp_path):
    it = Screen(tmp_path)
    await it.open(sign_in=False)
    try:
        await it.get("/api/state", 401)
        for token in ("wrong", "", None, 5, "é"):
            await it.post("/api/login", {"token": token}, 401)
        await it.post("/api/accept", {"id": "x"}, 401)
        await it.get("/api/suggested", 401)
        await it.get("/api/state", 401, headers={"Cookie": "pool_7400=guess"})
    finally:
        await it.close()


async def test_the_cookie_is_kept_from_scripts_and_other_sites(ui):
    async with ui.browser.post(ui.url + "/api/login", json={"token": ui.token}, headers=SIGNED) as answer:
        cookie = answer.headers["Set-Cookie"].lower()
    assert cookie.startswith("pool_7400=")
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/" in cookie
    assert ui.token.lower() not in cookie


async def test_other_hosts_origins_and_posts_without_the_header_are_403(ui):
    port = ui.url.rsplit(":", 1)[1]
    await ui.get("/api/state", 403, headers={"Host": f"evil.example:{port}"})
    await ui.get("/api/state", 403, headers={"Origin": "http://evil.example"})
    await ui.get("/api/state", 403, headers={"Origin": "null"})
    await ui.get("/api/state", headers={"Origin": ui.url})
    await ui.get("/api/state", headers={"Host": f"localhost:{port}"})
    await ui.post("/api/stop", status=403, headers={})
    await ui.post("/api/login", {"token": ui.token}, 403, headers={})
    await ui.post("/api/stop", status=403, headers={**SIGNED, "Origin": "http://evil.example"})


# What it shows and does


async def test_state_of_an_empty_pool(ui):
    state = await ui.state()
    assert state["pool"]["name"] == "Lab" and state["pool"]["link"].startswith("pool://127.0.0.1:7443/")
    assert (state["pending"], state["members"], state["model"], state["lines"], state["chats"]) == ([], [], None, [], [])


async def test_a_machine_goes_from_pending_to_online_to_offline(ui):
    id = ui.pending("Asha's laptop")
    state = await ui.state()
    assert [p["name"] for p in state["pending"]] == ["Asha's laptop"] and state["members"] == []
    assert len(state["pending"][0]["code"]) == 7
    await ui.post("/api/accept", {"id": id})
    offline = (await ui.state())["members"][0]
    assert (offline["online"], offline["role"], offline["line"], offline["rtt_ms"]) == (False, None, None, None)
    station = ui.arrive(id)
    online = (await ui.state())["members"][0]
    assert (online["online"], online["role"], online["rtt_ms"]) == (True, "spare", 0.4)
    ui.manager.left(station)
    state = await ui.state()
    assert state["members"][0]["online"] is False and "offline" in state["events"][0]["text"]


async def test_accept_refuse_remove_once_only(ui):
    a, b, c = (ui.pending(n) for n in "abc")
    await ui.post("/api/remove", {"id": a}, 409)
    await ui.post("/api/accept", {"id": a})
    await ui.post("/api/accept", {"id": a}, 409)
    await ui.post("/api/refuse", {"id": a}, 409)
    await ui.post("/api/refuse", {"id": b})
    await ui.post("/api/refuse", {"id": b}, 409)
    await ui.post("/api/accept", {"id": b}, 409)
    ui.arrive(a)
    await ui.post("/api/remove", {"id": a})
    assert a not in ui.manager.stations
    await ui.post("/api/remove", {"id": a}, 409)
    for body in ({"id": "nobody"}, {}):
        assert (await ui.post("/api/accept", body, 409))["error"]
    state = await ui.state()
    assert [p["id"] for p in state["pending"]] == [c] and state["members"] == []


async def test_trust_is_switched_on_and_off(ui):
    id = ui.pending()
    await ui.post("/api/accept", {"id": id})
    station = ui.arrive(id)
    await ui.post("/api/trust", {"id": id, "trusted": True})
    assert station.trusted and (await ui.state())["members"][0]["trusted"] is True
    await ui.post("/api/trust", {"id": id, "trusted": "false"})
    assert not station.trusted and (await ui.state())["members"][0]["trusted"] is False
    await ui.post("/api/trust", {"id": "nobody", "trusted": True}, 404)


async def test_suggested_models(ui):
    suggested = await ui.get("/api/suggested")
    assert suggested and all(set(s) == {"repo", "name", "kind", "note"} for s in suggested)


@pytest.mark.parametrize("settings", [
    {"ctx": 511}, {"ctx": 1_048_577}, {"slots": 0}, {"slots": 17}, {"ctx": "long"}, {"slots": None},
])
async def test_model_settings_out_of_range_are_refused(ui, tiny_model, settings):
    assert (await ui.post("/api/model", {"local": str(tiny_model), **settings}, 400))["error"]
    query = "&".join(f"{k}={v}" for k, v in settings.items())
    await ui.get(f"/api/files?repo={REPO}&{query}", 400)
    assert (await ui.state())["model"] is None


async def test_an_endless_chat_length_is_refused_in_words(ui, tiny_model):
    body = '{"local": "%s", "ctx": 1e999}' % tiny_model
    headers = {**SIGNED, "Content-Type": "application/json"}
    async with ui.browser.post(ui.url + "/api/model", data=body, headers=headers) as answer:
        assert answer.status == 400


async def test_a_local_file_that_does_not_exist(ui, tmp_path):
    for path in (str(tmp_path / "none.gguf"), "relative.gguf", str(tmp_path)):
        assert "no file" in (await ui.post("/api/model", {"local": path}, 400))["error"]
    assert (await ui.state())["model"] is None


async def test_a_chosen_local_file_waits_then_loads_then_is_ready(ui, tiny_model):
    await ui.post("/api/model", {"local": str(tiny_model), "ctx": 4096, "slots": 2})
    model = await ui.model("waiting")
    assert (model["name"], model["file"], model["error"]) == ("Tiny pool test model", "tiny.gguf", None)
    ids = [ui.pending("a"), ui.pending("b")]
    for id in ids:
        await ui.post("/api/accept", {"id": id})
    stations = [ui.arrive(id) for id in ids]
    stations[0].link.gate.clear()
    stations[1].link.gate.clear()
    async with ui.lines_running():
        await ui.model("loading")
        state = await ui.state()
        assert state["lines"] and state["lines"][0]["state"] == "loading"
        assert {m["role"] for m in state["members"]} <= {"lead", "helper", "spare"}
        for station in stations:
            station.link.gate.set()
        await until(lambda: [r.state for r in ui.manager.lines.running.values()] == ["ready", "ready"])
        ui.manager.gateway.chats["c"] = Chat("c", ids[0], {}, state="writing", line_id=1)
        state = await ui.state()
        assert state["model"]["state"] == "ready" and state["model"]["progress"] == 1
        assert [m["role"] for m in state["members"]] == ["lead", "lead"]
        assert state["chats"] == [{"member": "a", "line": 1, "tokens": 0, "state": "writing", "moves": 0}]


async def test_stop_forgets_the_model(ui, tiny_model):
    await ui.post("/api/model", {"local": str(tiny_model)})
    await ui.model("waiting")
    await ui.post("/api/stop")
    assert (await ui.state())["model"] is None
    assert ui.manager.store.get("model") is None and ui.manager.lines.model is None


async def test_a_file_that_is_not_gguf_fails_and_the_model_in_use_stays(ui, tiny_model, tmp_path):
    await ui.post("/api/model", {"local": str(tiny_model)})
    await ui.model("waiting")
    used = ui.manager.model
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"this is not a model" * 1000)
    await ui.post("/api/model", {"local": str(junk)})
    model = await ui.model("failed")
    assert model["file"] == "junk.gguf" and "GGUF" in model["error"]
    assert ui.manager.model is used and ui.manager.lines.model is used
    assert any("can't be used" in e["text"] for e in (await ui.state())["events"])


# Restarting


@contextlib.asynccontextmanager
async def running(folder: Path):
    """The whole manager app, on free ports."""
    manager = Manager(folder, "Lab", "127.0.0.1", 0, 0)
    task = asyncio.create_task(manager.run())
    try:
        await asyncio.sleep(0.05)
        yield manager
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def state_of(manager: Manager) -> str | None:
    return (manager.model_state() or {}).get("state")


async def test_a_restart_keeps_members_and_the_chosen_model(tmp_path, tiny_model):
    async with running(tmp_path) as first:
        member = first.store.add_pending("PC", b"key", hardware_dict())
        await first.decide(member.id, "accepted")
        await first.choose(4096, 3, local=str(tiny_model))
        await until(lambda: state_of(first) == "waiting")
        link = first.join_link
    async with running(tmp_path) as again:
        await until(lambda: state_of(again) == "waiting")
        state = again.state()
        check_contract(state)
        assert [m["name"] for m in state["members"]] == ["PC"] and state["pool"]["link"] == link
        assert (again.model.path, again.model.ctx, again.model.slots) == (tiny_model, 4096, 3)


async def test_a_restart_after_a_failed_choice_still_has_the_model_that_worked(tmp_path, tiny_model):
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"not a model" * 100)
    async with running(tmp_path / "pool") as first:
        await first.choose(4096, 2, local=str(tiny_model))
        await until(lambda: state_of(first) == "waiting")
        await first.choose(4096, 2, local=str(junk))
        await until(lambda: state_of(first) == "failed")
    async with running(tmp_path / "pool") as again:
        await until(lambda: state_of(again) in ("waiting", "failed"))
        assert again.model and again.model.path == tiny_model


# Hugging Face


@pytest.fixture
def online(hub, monkeypatch, tiny_model):  # noqa: F811
    monkeypatch.setenv("POOL_HF_BASE", hub.base)
    hub.add("Tiny-Q8_0.gguf", tiny_model.read_bytes())
    return hub


async def test_files_of_a_model_and_how_they_would_run(ui, online):
    id = ui.pending("big one")
    await ui.post("/api/accept", {"id": id})
    ui.arrive(id)
    found = await ui.get(f"/api/files?repo={REPO}&ctx=4096")
    assert found["repo"] == REPO
    [file] = found["files"]
    fields(file, path=str, quant=str, quality=str, size_gb=NUMBER, need_gb=NUMBER, copies=int, tokens_per_s=(int, NONE),
           machines=list, recommended=bool, fastest=bool, warning=(str, NONE))
    assert (file["path"], file["quant"], file["copies"], file["machines"]) == ("Tiny-Q8_0.gguf", "Q8_0", 1, ["big one"])


async def test_files_of_a_model_that_cannot_be_listed(ui, online, monkeypatch):
    for repo in ("nobody/nothing", "nonsense", ""):
        assert (await ui.get(f"/api/files?repo={repo}", 400))["error"]
    await ui.post("/api/model", {"repo": REPO, "path": "other.gguf"}, 404)
    monkeypatch.setenv("POOL_HF_BASE", "http://127.0.0.1:1")
    assert "reached" in (await ui.get(f"/api/files?repo={REPO}", 502))["error"]


async def test_an_interrupted_download_resumes_and_ends_ready_to_load(ui, online, tiny_model):
    await ui.get(f"/api/files?repo={REPO}")
    online.cut_after = 100_000
    await ui.post("/api/model", {"repo": REPO, "path": "Tiny-Q8_0.gguf", "ctx": 4096})
    await until(lambda: ui.manager.fetching and ui.manager.fetching.error)
    model = (await ui.state())["model"]
    assert model["state"] == "downloading" and "Trying again" in model["error"]
    model = await ui.model("waiting")
    assert (model["name"], model["quant"], model["error"]) == ("Model", "Q8_0", None)
    assert ui.manager.model.path.read_bytes() == tiny_model.read_bytes()
    assert online.ranges[-1].startswith("bytes=") and online.ranges[-1] != "bytes=0-" and online.ranges[-1].endswith("-")


async def test_a_download_that_does_not_match_ends_as_failed(ui, online, tiny_model):
    await ui.get(f"/api/files?repo={REPO}")
    online.files["Tiny-Q8_0.gguf"] = bytes(len(tiny_model.read_bytes()))
    await ui.post("/api/model", {"repo": REPO, "path": "Tiny-Q8_0.gguf"})
    model = await ui.model("failed")
    assert "checksum" in model["error"] and ui.manager.model is None
