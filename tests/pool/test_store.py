import os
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
