"""The promises made to the person using the pool, checked on real llama.cpp processes."""
import os
import ssl
import socket
import time

import psutil
import pytest

from rig import Machine, Manager, hardware, wait

QUESTION = "Tell me about the pool"
LONG = 2500


@pytest.fixture
def pool(tmp_path, engine_dir, tiny_model):
    apps = []

    class Pool:
        manager = Manager(tmp_path / "manager")
        model = tiny_model

        def add(self, name, gb=4, accept=True, **kw):
            m = Machine(tmp_path / name, self.manager.link, name, hardware(gb, **kw))
            apps.append(m)
            if accept:
                self.manager.accept(name)
            return m

        def load(self, lines, ctx=8192, slots=2):
            self.manager.post("/api/model", local=str(tiny_model), ctx=ctx, slots=slots)
            return self.manager.ready(lines)

    p = Pool()
    apps.append(p.manager)
    yield p
    for a in apps:
        a.stop()


def cut_during_reply(machine, victim, after=600, **extra):
    """Chats, and pulls the victim's plug once the reply is under way."""
    done = []

    def watch(reply):
        if len(reply) > after and not done:
            done.append(len(reply))
            victim()

    text = machine.chat(QUESTION, LONG, watch, **extra)
    assert done, "the reply ended before the plug was pulled"
    return text


def holder(pool, line):
    return {s["name"]: s["role"] for s in line["stages"]}


def test_only_accepted_machines_get_in(pool):
    a = pool.add("a")
    pool.load(1)
    stranger = pool.add("stranger", accept=False)
    code = stranger.printed(r"\b(\d{3} \d{3})\b")
    waiting = wait("the request", lambda: pool.manager.state["pending"])
    assert [(w["name"], w["code"]) for w in waiting] == [("stranger", code)]
    assert stranger.refused() == 403
    assert a.refused() == 200
    assert pool.manager.member("stranger") is None

    pool.manager.post("/api/refuse", id=waiting[0]["id"])
    wait("the refusal to arrive", lambda: stranger.get("/api/state")["status"] == "refused")
    assert stranger.refused() == 403


def test_removed_machine_is_locked_out(pool):
    a, b = pool.add("a"), pool.add("b")
    pool.load(2)
    assert b.refused() == 200
    pool.manager.post("/api/remove", id=pool.manager.member("b")["id"])
    wait("b to be locked out", lambda: b.refused() == 403)
    b.stop()
    b.restart()
    wait("b to learn it was removed", lambda: b.get("/api/state")["status"] == "removed")
    assert b.refused() == 403
    assert a.refused() == 200


def test_reply_survives_losing_the_machine_that_writes_it(pool):
    machines = {n: pool.add(n) for n in ("a", "b", "c")}
    pool.load(3 - 1)
    client = machines["c"]
    whole = client.chat(QUESTION, LONG)

    def pull():
        chat = next(c for c in pool.manager.state["chats"] if c["state"] == "writing")
        line = next(x for x in pool.manager.state["lines"] if x["id"] == chat["line"])
        name = line["stages"][-1]["name"]
        if name == "c":
            pytest.skip("the planner put the chat on the asking machine")
        machines[name].vanish()

    assert cut_during_reply(client, pull) == whole


def test_split_line_survives_losing_a_helper(pool):
    small = {n: pool.add(n, gb=0.055) for n in ("a", "b")}
    big = pool.add("big", gb=4, bandwidth=10)
    client = pool.add("client", gb=0.001)
    lines = pool.load(2)
    split = next(x for x in lines if len(x["stages"]) == 2)
    assert set(holder(pool, split)) == {"a", "b"}
    assert sum(s["layers"] for s in split["stages"]) == 12
    whole = client.chat(QUESTION, LONG)
    helper = next(s["name"] for s in split["stages"] if s["role"] == "helper")
    assert cut_during_reply(client, small[helper].vanish) == whole
    assert big.process.poll() is None


def test_half_written_characters_survive_a_move(pool):
    """Hindi letters span several tokens. None may be lost or garbled when the chat changes machine."""
    a, b, client = pool.add("a"), pool.add("b"), pool.add("client", gb=0.001)
    pool.load(2)
    phrase = "नमस्ते दोस्त 👋 "
    grammar = f'root ::= "{phrase * 60}"'

    def pull():
        chat = next(c for c in pool.manager.state["chats"] if c["state"] == "writing")
        line = next(x for x in pool.manager.state["lines"] if x["id"] == chat["line"])
        {"a": a, "b": b}[line["stages"][-1]["name"]].vanish()

    assert cut_during_reply(client, pull, after=300, grammar=grammar) == phrase * 60


def test_chat_waits_when_no_line_is_left(pool):
    a, client = pool.add("a"), pool.add("client", gb=0.001)
    pool.load(1)
    whole = client.chat(QUESTION, LONG)

    def pull():
        a.vanish()
        a.restart()

    assert cut_during_reply(client, pull) == whole


def test_manager_restart_keeps_members_and_model(pool):
    a = pool.add("a")
    pool.load(1)
    before = a.chat(QUESTION, 50)
    pool.manager.vanish()
    pool.manager.start()
    pool.manager.login()
    pool.manager.ready(1)
    assert pool.manager.state["pending"] == []
    assert a.chat(QUESTION, 50) == before


def test_leaving_politely_moves_the_chat(pool):
    a, b, client = pool.add("a"), pool.add("b"), pool.add("client", gb=0.001)
    pool.load(2)
    whole = client.chat(QUESTION, LONG)

    def leave():
        chat = next(c for c in pool.manager.state["chats"] if c["state"] == "writing")
        line = next(x for x in pool.manager.state["lines"] if x["id"] == chat["line"])
        {"a": a, "b": b}[line["stages"][-1]["name"]].post("/api/share", {"on": False}).read()

    assert cut_during_reply(client, leave) == whole
    left = wait("the machine to become free", lambda: next((m for m in pool.manager.state["members"] if m["name"] in "ab" and m["line"] is None), None))
    assert left["online"]


def test_nothing_is_open_except_the_encrypted_ports(pool):
    a, b = pool.add("a", gb=0.055), pool.add("b", gb=0.055)
    pool.load(1)
    engines = 0
    for app, allowed in ((pool.manager, {pool.manager.port}), (a, {a.port}), (b, {b.port})):
        for process in app.family():
            engines += "ggml-rpc-server" in process.name() or "llama-server" in process.name()
            for c in process.net_connections("inet"):
                if c.status == psutil.CONN_LISTEN and c.laddr.ip != "127.0.0.1":
                    assert c.laddr.port in allowed, (process.name(), c.laddr)
        for port in allowed:
            plain = socket.create_connection(("127.0.0.1", port))
            plain.sendall(b"GET / HTTP/1.1\r\n\r\n")
            assert not plain.recv(100).startswith(b"HTTP"), "answered without encryption"
            plain.close()
    assert engines == 2, "expected one helper and one lead engine"
    # A machine port turns away anyone without a certificate from this pool.
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with pytest.raises((ssl.SSLError, ConnectionError)):
        with context.wrap_socket(socket.create_connection(("127.0.0.1", a.port))) as s:
            s.sendall(b"POOL1 rpc\n")
            if s.recv(10) == b"":
                raise ConnectionError


def test_web_pages_cannot_drive_the_screens(pool):
    import urllib.error

    a = pool.add("a")
    for call in (
        lambda: a.post("/v1/chat/completions", {"messages": []}, {"Origin": "https://evil.example"}),
        lambda: a.post("/api/share", {"on": False}, {"Origin": "https://evil.example"}),
        lambda: a.post("/api/share", {"on": False}, {"Host": "evil.example"}),
        lambda: pool.manager.raw("GET", "/api/state", headers={"Cookie": ""}),
        lambda: pool.manager.raw("GET", "/api/state", headers={"Host": "evil.example"}),
        lambda: pool.manager.raw("POST", "/api/stop", {}, headers={"Origin": "https://evil.example"}),
    ):
        with pytest.raises(urllib.error.HTTPError) as e:
            call()
        assert e.value.code in (401, 403)


def test_engines_stop_with_their_app(pool):
    a = pool.add("a")
    pool.load(1)
    engines = [p for p in a.family() if "llama-server" in p.name()]
    assert engines
    os.kill(a.process.pid, 9)
    wait("the engine to stop", lambda: not any(p.is_running() and p.status() != psutil.STATUS_ZOMBIE for p in engines), 10)
