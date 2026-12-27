"""The manager's records: members, chats, settings and activity."""
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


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
