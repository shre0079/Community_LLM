"""The manager's records: members, chats, settings and activity."""
import json
import os
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from pool.ca import write_private

STATUSES = ("pending", "accepted", "refused", "removed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
    id TEXT PRIMARY KEY, name TEXT, public_key BLOB UNIQUE, status TEXT,
    added REAL, last_seen REAL, hardware TEXT, trusted INTEGER);
CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, kind TEXT, text TEXT, member TEXT);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Member:
    id: str
    name: str
    public_key: bytes
    status: str
    added: float
    last_seen: float | None
    hardware: dict
    trusted: bool


def _member(row: tuple) -> Member:
    return Member(*row[:6], json.loads(row[6]), bool(row[7]))


def _key(dir: Path) -> bytes:
    path = dir / "store.key"
    if not path.exists():
        if (dir / "pool.db").exists():
            raise ValueError(f"{path} is missing; restore it from a backup")
        write_private(path, os.urandom(32))
    return path.read_bytes()


class Vault:
    """AES-256-GCM. aad says what a blob belongs to, so it cannot be moved elsewhere unnoticed."""

    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError("the key must be 32 bytes")
        self._cipher = AESGCM(key)

    def seal(self, data: bytes, aad: bytes) -> bytes:
        nonce = os.urandom(12)
        return nonce + self._cipher.encrypt(nonce, data, aad)

    def open(self, blob: bytes, aad: bytes) -> bytes:
        try:
            return self._cipher.decrypt(blob[:12], blob[12:], aad)
        except (InvalidTag, ValueError) as e:
            raise ValueError("this data is damaged or was altered") from e


class Store:
    """pool.db in dir. Every change is on its way to disk when the call returns."""

    def __init__(self, dir: Path, clock: Callable[[], float] = time.time):
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        self._vault = Vault(_key(dir))
        self._clock = clock
        os.close(os.open(dir / "pool.db", os.O_CREAT | os.O_RDWR, 0o600))  # the -wal file copies this mode
        self._db = sqlite3.connect(dir / "pool.db", isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def add_pending(self, name: str, public_key: bytes, hardware: dict) -> Member:
        """A known key is the same member; one that was turned away goes back to pending."""
        row = self._db.execute("SELECT id, status FROM members WHERE public_key=?", (public_key,)).fetchone()
        if not row:
            member_id = secrets.token_hex(6)
            self._db.execute(
                "INSERT INTO members VALUES (?,?,?,'pending',?,NULL,?,0)",
                (member_id, name, public_key, self._clock(), json.dumps(hardware)),
            )
            return self.member(member_id)
        if row[1] in ("refused", "removed"):
            self._change(row[0], "status='pending', name=?, hardware=?", name, json.dumps(hardware))
        return self.member(row[0])

    def member(self, id: str) -> Member | None:
        row = self._db.execute("SELECT * FROM members WHERE id=?", (id,)).fetchone()
        return _member(row) if row else None

    def members(self, status: str | None = None) -> list[Member]:
        rows = self._db.execute(
            "SELECT * FROM members WHERE status=IFNULL(?, status) ORDER BY added, rowid", (status,)
        )
        return [_member(row) for row in rows]

    def _change(self, id: str, assignments: str, *values) -> None:
        if not self._db.execute(f"UPDATE members SET {assignments} WHERE id=?", (*values, id)).rowcount:
            raise KeyError(id)

    def set_status(self, id: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        trust = ", trusted=0" if status in ("refused", "removed") else ""
        self._change(id, f"status=?{trust}", status)

    def touch(self, id: str, hardware: dict | None = None) -> None:
        self._change(id, "last_seen=?, hardware=IFNULL(?, hardware)", self._clock(),
                     None if hardware is None else json.dumps(hardware))

    def set_trusted(self, id: str, trusted: bool) -> None:
        self._change(id, "trusted=?", int(trusted))

    def log(self, kind: str, text: str, member_id: str | None = None) -> None:
        self._db.execute(
            "INSERT INTO events (t, kind, text, member) VALUES (?,?,?,?)", (self._clock(), kind, text, member_id)
        )

    def events(self, limit: int = 100) -> list[dict]:
        rows = self._db.execute("SELECT t, kind, text, member FROM events ORDER BY n DESC LIMIT ?", (limit,))
        return [dict(zip(("t", "kind", "text", "member"), row)) for row in rows]

    def get(self, key: str, default=None):
        row = self._db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key: str, value) -> None:
        self._db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value)))
