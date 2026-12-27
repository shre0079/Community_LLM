import os
import stat

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from pool import ca

posix = pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")


def test_new_keys_are_p256_and_different():
    a, b = ca.new_key(), ca.new_key()
    assert isinstance(a.curve, ec.SECP256R1)
    assert a.private_numbers() != b.private_numbers()


def test_key_is_created_once_and_read_back(tmp_path):
    path = tmp_path / "sub" / "me.key"
    first = ca.load_or_create_key(path)
    assert path.read_bytes().startswith(b"-----BEGIN PRIVATE KEY-----")
    assert ca.load_or_create_key(path).private_numbers() == first.private_numbers()
    assert os.listdir(path.parent) == ["me.key"]


@posix
def test_key_file_is_private(tmp_path):
    ca.load_or_create_key(tmp_path / "me.key")
    assert stat.S_IMODE((tmp_path / "me.key").stat().st_mode) == 0o600


def test_damaged_key_is_not_silently_replaced(tmp_path):
    (tmp_path / "me.key").write_bytes(b"rubbish")
    with pytest.raises(ValueError):
        ca.load_or_create_key(tmp_path / "me.key")
    assert (tmp_path / "me.key").read_bytes() == b"rubbish"
