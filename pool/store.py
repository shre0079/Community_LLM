"""The manager's records: members, chats, settings and activity."""
import json
import os
import secrets
import sqlite3
import struct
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
CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, member_id TEXT, updated REAL, prompt BLOB, finished TEXT);
CREATE TABLE IF NOT EXISTS pieces (chat_id TEXT, n INTEGER, data BLOB, PRIMARY KEY (chat_id, n)) WITHOUT ROWID;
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


@dataclass
class ChatRecord:
    id: str
    member_id: str
    prompt: list[int]
    pieces: list[tuple[list[int], str]]
    finished: str | None
    request: dict


def _pack(tokens: list[int], text: str = "") -> bytes:
    return struct.pack(f"<{len(tokens) + 1}i", len(tokens), *tokens) + text.encode("utf-8", "surrogatepass")


def _unpack(data: bytes) -> tuple[list[int], str]:
    (count,) = struct.unpack_from("<i", data)
    tokens = list(struct.unpack_from(f"<{count}i", data, 4))
    return tokens, data[4 + 4 * count:].decode("utf-8", "surrogatepass")


def _belongs_to(chat_id: str, n: int) -> bytes:
    """What a blob is: piece n of a chat, or its prompt when n is -1."""
    return f"{n} {chat_id}".encode()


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

    def chat_start(self, chat_id: str, member_id: str, prompt: list[int], request: dict | None = None) -> None:
        """`request` holds the settings needed to go on with the chat later."""
        sealed = self._vault.seal(_pack(prompt, json.dumps(request or {})), _belongs_to(chat_id, -1))
        try:
            self._db.execute(
                "INSERT INTO chats VALUES (?,?,?,?,NULL)", (chat_id, member_id, self._clock(), sealed)
            )
        except sqlite3.IntegrityError as e:
            raise ValueError(f"chat {chat_id} already exists") from e

    def chat_append(self, chat_id: str, tokens: list[int], text: str) -> None:
        """Saves the next piece of a reply. An empty token list means only the text is known."""
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._chat_change(chat_id, "updated=?", self._clock())
            (n,) = self._db.execute("SELECT IFNULL(MAX(n)+1, 0) FROM pieces WHERE chat_id=?", (chat_id,)).fetchone()
            sealed = self._vault.seal(_pack(tokens, text), _belongs_to(chat_id, n))
            self._db.execute("INSERT INTO pieces VALUES (?,?,?)", (chat_id, n, sealed))

    def chat_keep(self, chat_id: str, pieces: int) -> None:
        """Forgets all but the first `pieces` pieces."""
        self._db.execute("DELETE FROM pieces WHERE chat_id=? AND n>=?", (chat_id, pieces))

    def chat_finish(self, chat_id: str, reason: str) -> None:
        self._chat_change(chat_id, "finished=?, updated=?", reason, self._clock())

    def _chat_change(self, chat_id: str, assignments: str, *values) -> None:
        if not self._db.execute(f"UPDATE chats SET {assignments} WHERE id=?", (*values, chat_id)).rowcount:
            raise KeyError(chat_id)

    def _opened(self, blob: bytes, chat_id: str, n: int) -> tuple[list[int], str]:
        return _unpack(self._vault.open(blob, _belongs_to(chat_id, n)))

    def chat(self, chat_id: str) -> ChatRecord | None:
        """Raises ValueError if the saved chat was altered."""
        row = self._db.execute("SELECT member_id, CAST(prompt AS BLOB), finished FROM chats WHERE id=?", (chat_id,)).fetchone()
        if not row:
            return None
        rows = self._db.execute("SELECT n, CAST(data AS BLOB) FROM pieces WHERE chat_id=? ORDER BY n", (chat_id,)).fetchall()
        if [n for n, _ in rows] != list(range(len(rows))):
            raise ValueError("pieces of this chat are missing")
        pieces = [self._opened(data, chat_id, n) for n, data in rows]
        prompt, request = self._opened(row[1], chat_id, -1)
        return ChatRecord(chat_id, row[0], prompt, pieces, row[2], json.loads(request))

    def purge(self, max_age_s: float) -> int:
        """Deletes chats not written to for that long. Returns how many."""
        cutoff = self._clock() - max_age_s
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute("DELETE FROM pieces WHERE chat_id IN (SELECT id FROM chats WHERE updated<?)", (cutoff,))
            return self._db.execute("DELETE FROM chats WHERE updated<?", (cutoff,)).rowcount
