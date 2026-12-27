import os
import stat

import pytest

from pool import backup, ca, store

PASSPHRASE = "correct horse battery"


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """A manager folder with some records, and its backup taken while the store is still open."""
    folder = tmp_path_factory.mktemp("manager")
    authority = ca.Authority.load_or_create(folder, "Lab")
    records = store.Store(folder)
    member = records.add_pending("a", b"key-a", {})
    records.chat_start("c1", member.id, [1, 2])
    records.chat_append("c1", [3], "hello")
    blob = backup.export_backup(folder, PASSPHRASE)
    records.close()
    return folder, authority.ca_pem, member, blob


def test_restore(saved, tmp_path):
    _, ca_pem, member, blob = saved
    target = tmp_path / "new"
    backup.import_backup(blob, PASSPHRASE, target)
    assert sorted(os.listdir(target)) == ["ca.key", "ca.pem", "pool.db", "store.key"]
    assert ca.Authority.load_or_create(target, "Lab").ca_pem == ca_pem
    records = store.Store(target)
    assert records.member(member.id) == member
    assert records.chat("c1").pieces == [([3], "hello")]
    records.close()


def test_backup_shows_nothing(saved):
    folder, _, _, blob = saved
    for secret in (b"PRIVATE KEY", b"CERTIFICATE", b"SQLite", b"key-a", (folder / "store.key").read_bytes()):
        assert secret not in blob


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_restored_files_are_private(saved, tmp_path):
    backup.import_backup(saved[3], PASSPHRASE, tmp_path)
    for name in ("ca.key", "store.key", "pool.db"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600, name


def test_wrong_passphrase_writes_nothing(saved, tmp_path):
    with pytest.raises(ValueError, match="passphrase"):
        backup.import_backup(saved[3], "wrong", tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_damaged_or_foreign_files_are_refused(saved, tmp_path):
    blob = saved[3]
    flipped = blob[:-1] + bytes([blob[-1] ^ 1])
    for bad in (flipped, blob[:40], b"", b"PK\x03\x04 some other file" * 10):
        with pytest.raises(ValueError):
            backup.import_backup(bad, PASSPHRASE, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_never_restores_over_existing_files(saved, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="empty"):
        backup.import_backup(saved[3], PASSPHRASE, tmp_path)
    assert os.listdir(tmp_path) == ["keep.txt"]


def test_export_needs_a_passphrase_and_a_complete_folder(saved, tmp_path):
    with pytest.raises(ValueError):
        backup.export_backup(saved[0], "")
    with pytest.raises(ValueError):
        backup.export_backup(tmp_path, PASSPHRASE)
    assert os.listdir(tmp_path) == []


def test_passphrase_typed_on_another_system_still_works(saved, tmp_path):
    blob = backup.export_backup(saved[0], "caf\u00e9")
    backup.import_backup(blob, "cafe\u0301", tmp_path)
    assert (tmp_path / "pool.db").exists()


def test_export_leaves_no_copies_behind(saved):
    before = sorted(os.listdir(saved[0]))
    backup.export_backup(saved[0], PASSPHRASE)
    assert sorted(os.listdir(saved[0])) == before
