"""The manager's keys and records in one passphrase-protected file."""
import contextlib
import io
import os
import sqlite3
import tempfile
import unicodedata
import zipfile
from pathlib import Path

from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from pool.ca import write_private
from pool.store import Vault

MAGIC = b"POOL-BACKUP-1\n"
SALT_SIZE = 16
FILES = ("ca.key", "ca.pem", "store.key", "pool.db")


def _vault(passphrase: str, salt: bytes) -> Vault:
    typed = unicodedata.normalize("NFC", passphrase).encode()
    return Vault(Scrypt(salt=salt, length=32, n=2**16, r=8, p=1).derive(typed))


def _database_copy(path: Path) -> bytes:
    """A consistent copy, even while the manager is writing."""
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        copy = Path(folder) / "pool.db"
        with contextlib.closing(sqlite3.connect(path)) as source, contextlib.closing(sqlite3.connect(copy)) as target:
            source.backup(target)
        return copy.read_bytes()


def export_backup(dir: Path, passphrase: str) -> bytes:
    if not passphrase:
        raise ValueError("choose a passphrase for the backup")
    dir = Path(dir)
    missing = [name for name in FILES if not (dir / name).is_file()]
    if missing:
        raise ValueError(f"nothing to back up: {dir} has no {', '.join(missing)}")
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.writestr(name, _database_copy(dir / name) if name == "pool.db" else (dir / name).read_bytes())
    header = MAGIC + os.urandom(SALT_SIZE)
    return header + _vault(passphrase, header[len(MAGIC):]).seal(packed.getvalue(), header)


def import_backup(blob: bytes, passphrase: str, dir: Path) -> None:
    """Restores into a new or empty folder."""
    dir = Path(dir)
    if dir.exists() and any(dir.iterdir()):
        raise ValueError(f"{dir} is not empty; restore into a new folder")
    size = len(MAGIC) + SALT_SIZE
    header, sealed = blob[:size], blob[size:]
    if not header.startswith(MAGIC) or not sealed:
        raise ValueError("this is not a pool backup")
    try:
        packed = _vault(passphrase, header[len(MAGIC):]).open(sealed, header)
    except ValueError as e:
        raise ValueError("wrong passphrase, or the backup is damaged") from e
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        for name in FILES:
            write_private(dir / name, archive.read(name))
