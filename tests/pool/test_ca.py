import base64
import os
import stat

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import Encoding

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


def test_csr_gives_back_the_public_key():
    key = ca.new_key()
    assert ca.csr_public_key(ca.make_csr(key)) == ca.public_bytes(key)


def test_csr_with_a_broken_signature_is_refused():
    pem = ca.make_csr(ca.new_key())
    der = bytearray(x509.load_pem_x509_csr(pem).public_bytes(Encoding.DER))
    der[-1] ^= 1
    broken = b"-----BEGIN CERTIFICATE REQUEST-----\n" + base64.encodebytes(bytes(der)) + b"-----END CERTIFICATE REQUEST-----\n"
    with pytest.raises(ValueError):
        ca.csr_public_key(broken)


@pytest.mark.parametrize("key", [ec.generate_private_key(ec.SECP384R1()), rsa.generate_private_key(65537, 2048)])
def test_csr_with_another_kind_of_key_is_refused(key):
    pem = x509.CertificateSigningRequestBuilder().subject_name(x509.Name([])).sign(key, hashes.SHA256()).public_bytes(Encoding.PEM)
    with pytest.raises(ValueError):
        ca.csr_public_key(pem)


@pytest.mark.parametrize("junk", [b"", b"hello", b"-----BEGIN CERTIFICATE REQUEST-----\nAAAA\n-----END CERTIFICATE REQUEST-----\n"])
def test_junk_is_not_a_csr(junk):
    with pytest.raises(ValueError):
        ca.csr_public_key(junk)
