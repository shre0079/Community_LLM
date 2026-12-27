import os
import re
import stat

import pytest

from pool import store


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
