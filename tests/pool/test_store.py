import contextlib
import os
import re
import sqlite3
import stat
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pool import store

ROOT = Path(__file__).parents[2]


def test_vault_seals_and_opens():
    vault = store.Vault(os.urandom(32))
    blob = vault.seal(b"secret words", b"chat 1")
    assert b"secret words" not in blob
    assert vault.open(blob, b"chat 1") == b"secret words"
    assert vault.seal(b"secret words", b"chat 1") != blob


def test_vault_refuses_anything_altered():
    vault = store.Vault(os.urandom(32))
    blob = vault.seal(b"secret words", b"chat 1")
    flipped = bytearray(blob)
    flipped[-1] ^= 1
    for bad, aad, opener in [
        (bytes(flipped), b"chat 1", vault), (blob, b"chat 2", vault), (blob[:5], b"chat 1", vault),
        (b"", b"chat 1", vault), (blob, b"chat 1", store.Vault(os.urandom(32))),
    ]:
        with pytest.raises(ValueError):
            opener.open(bad, aad)


@pytest.mark.parametrize("size", [0, 16, 31, 33])
def test_vault_needs_a_32_byte_key(size):
    with pytest.raises(ValueError):
        store.Vault(bytes(size))


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def db(tmp_path, clock):
    records = store.Store(tmp_path, clock)
    yield records
    records.close()


def test_a_new_machine_waits_to_be_accepted(db):
    member = db.add_pending("Asha's laptop", b"key-a", {"os": "Windows"})
    assert re.fullmatch(r"[0-9a-f]{12}", member.id)
    assert member == store.Member(member.id, "Asha's laptop", b"key-a", "pending", 1000.0, None, {"os": "Windows"}, False)
    assert db.member(member.id) == member
    assert db.member("nope") is None


def test_same_key_is_the_same_member(db):
    first = db.add_pending("a", b"key-a", {})
    db.set_status(first.id, "accepted")
    again = db.add_pending("new name", b"key-a", {"x": 1})
    assert (again.id, again.name, again.status, again.hardware) == (first.id, "a", "accepted", {})
    assert len(db.members()) == 1


@pytest.mark.parametrize("status", ["refused", "removed"])
def test_turned_away_machines_may_ask_again_without_old_trust(db, status):
    first = db.add_pending("a", b"key-a", {})
    db.set_trusted(first.id, True)
    db.set_status(first.id, status)
    assert not db.member(first.id).trusted
    again = db.add_pending("a again", b"key-a", {"x": 1})
    assert (again.id, again.name, again.status, again.trusted) == (first.id, "a again", "pending", False)


def test_members_by_status(db, clock):
    a = db.add_pending("a", b"a", {})
    clock.now += 1
    b = db.add_pending("b", b"b", {})
    db.set_status(b.id, "accepted")
    assert [m.id for m in db.members()] == [a.id, b.id]
    assert [m.id for m in db.members("accepted")] == [b.id]


def test_touch_and_trust(db, clock):
    member = db.add_pending("a", b"a", {"ram": 1})
    clock.now = 2000.0
    db.touch(member.id)
    assert (db.member(member.id).last_seen, db.member(member.id).hardware) == (2000.0, {"ram": 1})
    db.touch(member.id, {"ram": 2})
    db.set_trusted(member.id, True)
    assert (db.member(member.id).hardware, db.member(member.id).trusted) == ({"ram": 2}, True)


def test_mistakes_are_reported(db):
    member = db.add_pending("a", b"a", {})
    with pytest.raises(ValueError):
        db.set_status(member.id, "admin")
    for change in (lambda: db.set_status("nope", "accepted"), lambda: db.touch("nope"), lambda: db.set_trusted("nope", True)):
        with pytest.raises(KeyError):
            change()


def test_records_are_kept(tmp_path):
    first = store.Store(tmp_path)
    member = first.add_pending("a", b"a", {})
    first.close()
    second = store.Store(tmp_path)
    assert second.member(member.id) == member
    second.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_files_are_private(db, tmp_path):
    db.add_pending("a", b"a", {})
    for name in ("store.key", "pool.db", "pool.db-wal"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600, name


def test_a_lost_key_is_not_silently_replaced(tmp_path):
    store.Store(tmp_path).close()
    (tmp_path / "store.key").unlink()
    with pytest.raises(ValueError):
        store.Store(tmp_path)
    assert not (tmp_path / "store.key").exists()


def test_events_newest_first(db, clock):
    db.log("join", "a asked to join", "abc")
    clock.now += 5
    db.log("model", "model loaded")
    assert db.events() == [
        {"t": 1005.0, "kind": "model", "text": "model loaded", "member": None},
        {"t": 1000.0, "kind": "join", "text": "a asked to join", "member": "abc"},
    ]
    assert len(db.events(limit=1)) == 1


def test_settings(db):
    assert db.get("model") is None
    assert db.get("model", 3) == 3
    db.put("model", {"path": "x", "ctx": 8192})
    db.put("model", {"path": "y"})
    assert db.get("model") == {"path": "y"}
    db.put("model", None)
    assert db.get("model", 3) is None


def test_a_chat_is_saved_piece_by_piece(db):
    db.chat_start("c1", "abc", [1, 2, 300000])
    assert db.chat("c1") == store.ChatRecord("c1", "abc", [1, 2, 300000], [], None, {})
    db.chat_append("c1", [5], "Hi")
    db.chat_append("c1", [], "नमस्ते 👋")
    db.chat_append("c1", [6, 7], "")
    db.chat_finish("c1", "stop")
    assert db.chat("c1") == store.ChatRecord(
        "c1", "abc", [1, 2, 300000], [([5], "Hi"), ([], "नमस्ते 👋"), ([6, 7], "")], "stop", {}
    )
    assert db.chat("c2") is None


def test_chat_mistakes_are_reported(db):
    db.chat_start("c1", "abc", [])
    with pytest.raises(ValueError):
        db.chat_start("c1", "xyz", [9])
    with pytest.raises(KeyError):
        db.chat_append("nope", [1], "x")
    with pytest.raises(KeyError):
        db.chat_finish("nope", "stop")


def test_nothing_readable_reaches_the_disk(db, tmp_path):
    words = "the launch code is swordfish " * 4
    tokens = list(range(70000, 70050))
    db.chat_start("c1", "abc", tokens)
    for _ in range(50):
        db.chat_append("c1", tokens, words)

    def check():
        disk = b"".join(p.read_bytes() for p in tmp_path.glob("pool.db*"))
        assert b"c1" in disk
        for secret in (b"swordfish", "swordfish".encode("utf-16-le"), b"70000, 70001", b"70000,70001",
                       struct.pack("<2I", 70000, 70001), struct.pack(">2I", 70000, 70001)):
            assert secret not in disk

    assert (tmp_path / "pool.db-wal").stat().st_size > 0
    check()
    db.close()
    check()


@pytest.mark.parametrize("damage", [
    "UPDATE pieces SET data=CAST(substr(data,1,length(data)-1)||"
    "CASE WHEN substr(data,-1)=x'00' THEN x'01' ELSE x'00' END AS BLOB) WHERE n=1",
    "UPDATE pieces SET data='not even a blob' WHERE n=1",
    "UPDATE pieces SET data=(SELECT data FROM pieces WHERE chat_id='c2' AND n=1) WHERE chat_id='c1' AND n=1",
    "UPDATE pieces SET data=(SELECT data FROM pieces WHERE chat_id='c1' AND n=0) WHERE chat_id='c1' AND n=1",
    "UPDATE pieces SET data=(SELECT prompt FROM chats WHERE id='c1') WHERE chat_id='c1' AND n=0",
    "DELETE FROM pieces WHERE chat_id='c1' AND n=0",
    "UPDATE chats SET prompt=(SELECT prompt FROM chats WHERE id='c2') WHERE id='c1'",
])
def test_tampering_is_noticed(db, tmp_path, damage):
    for chat in ("c1", "c2"):
        db.chat_start(chat, "abc", [1])
        db.chat_append(chat, [2], "two")
        db.chat_append(chat, [3], "three")
    with contextlib.closing(sqlite3.connect(tmp_path / "pool.db")) as other, other:
        other.execute(damage)
    with pytest.raises(ValueError):
        db.chat("c1")


def test_saved_pieces_survive_a_killed_process(tmp_path):
    script = (
        "import sys, time\n"
        "from pool import store\n"
        "db = store.Store(sys.argv[1])\n"
        "db.chat_start('c1', 'abc', [1])\n"
        "for n in range(500):\n"
        "    db.chat_append('c1', [n], str(n))\n"
        "print('saved', flush=True)\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE, cwd=ROOT)
    try:
        assert child.stdout.readline().strip() == b"saved"
    finally:
        child.kill()
        child.wait()
        child.stdout.close()
    records = store.Store(tmp_path)
    assert records.chat("c1").pieces == [([n], str(n)) for n in range(500)]
    records.close()


def test_appending_is_fast(db):
    db.chat_start("c1", "abc", [1])
    times = []
    for n in range(500):
        start = time.perf_counter()
        db.chat_append("c1", [n], "word ")
        times.append(time.perf_counter() - start)
    median = statistics.median(times) * 1000
    print(f"\nchat_append median {median:.3f} ms")
    assert median < 1


def test_purge_deletes_only_chats_left_alone_long_enough(db, tmp_path, clock):
    for chat in ("old", "busy"):
        db.chat_start(chat, "abc", [1])
        db.chat_append(chat, [2], "x")
    clock.now += 100
    db.chat_append("busy", [3], "y")
    db.chat_start("new", "abc", [1])
    assert db.purge(50) == 1
    assert db.chat("old") is None
    assert db.chat("busy") and db.chat("new")
    with contextlib.closing(sqlite3.connect(tmp_path / "pool.db")) as other:
        assert other.execute("SELECT COUNT(*) FROM pieces WHERE chat_id='old'").fetchone() == (0,)


def test_chat_settings_are_kept_and_unreadable(tmp_path):
    db = store.Store(tmp_path)
    db.chat_start("c1", "abc", [1], {"stop": ["marmalade"]})
    assert db.chat("c1").request == {"stop": ["marmalade"]}
    assert not any(b"marmalade" in f.read_bytes() for f in tmp_path.iterdir())


def test_the_end_of_a_chat_can_be_taken_back(tmp_path):
    db = store.Store(tmp_path)
    db.chat_start("c1", "abc", [1])
    for n, word in enumerate("abc"):
        db.chat_append("c1", [n], word)
    db.chat_keep("c1", 1)
    db.chat_append("c1", [-1, -1], "x")
    assert db.chat("c1").pieces == [([0], "a"), ([-1, -1], "x")]
