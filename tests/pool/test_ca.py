import base64
import datetime
import os
import re
import stat

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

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


def test_authority_is_created_once(tmp_path):
    first = ca.Authority.load_or_create(tmp_path, "Lab")
    again = ca.Authority.load_or_create(tmp_path, "Lab")
    assert first.ca_pem == again.ca_pem == (tmp_path / "ca.pem").read_bytes()
    certificate = x509.load_pem_x509_certificate(first.ca_pem)
    assert first.fingerprint == certificate.fingerprint(hashes.SHA256()).hex()
    assert certificate.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    assert (certificate.not_valid_after_utc - certificate.not_valid_before_utc).days >= 3650


@posix
def test_authority_key_is_private(tmp_path):
    ca.Authority.load_or_create(tmp_path, "Lab")
    assert stat.S_IMODE((tmp_path / "ca.key").stat().st_mode) == 0o600


def test_authority_recovers_if_only_the_key_was_written(tmp_path):
    ca.load_or_create_key(tmp_path / "ca.key")
    assert ca.Authority.load_or_create(tmp_path, "Lab").ca_pem


def test_authority_refuses_to_pair_a_certificate_with_another_key(tmp_path):
    ca.Authority.load_or_create(tmp_path, "Lab")
    (tmp_path / "ca.key").unlink()
    with pytest.raises(ValueError):
        ca.Authority.load_or_create(tmp_path, "Lab")
    with pytest.raises(ValueError):
        ca.Authority.load_or_create(tmp_path, "Lab")


@pytest.fixture
def authority(tmp_path):
    return ca.Authority.load_or_create(tmp_path / "authority", "Lab")


def names_in(pem: bytes) -> list[str]:
    san = x509.load_pem_x509_certificate(pem).extensions.get_extension_for_class(x509.SubjectAlternativeName)
    return [n.value for n in san.value]


def test_issued_certificate_names_the_member_and_cannot_sign(authority):
    key = ca.new_key()
    pem = authority.issue(ca.make_csr(key), "abc123")
    certificate = x509.load_pem_x509_certificate(pem)
    assert names_in(pem) == ["pool:abc123"]
    assert ca.public_bytes(key) == certificate.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    assert not certificate.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    usage = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert set(usage) == {ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH}
    assert certificate.not_valid_before_utc < datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=4)
    certificate.verify_directly_issued_by(x509.load_pem_x509_certificate(authority.ca_pem))


def test_request_cannot_choose_its_identity(authority):
    greedy = (
        x509.CertificateSigningRequestBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "manager")]))
        .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier("pool:manager")]), False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .sign(ca.new_key(), hashes.SHA256())
        .public_bytes(Encoding.PEM)
    )
    pem = authority.issue(greedy, "abc123")
    certificate = x509.load_pem_x509_certificate(pem)
    assert names_in(pem) == ["pool:abc123"]
    assert certificate.subject.rfc4514_string() == "CN=abc123"
    assert not certificate.extensions.get_extension_for_class(x509.BasicConstraints).value.ca


@pytest.mark.parametrize("member_id", ["", "a b", "a\n", "x" * 65])
def test_odd_member_ids_are_refused(authority, member_id):
    with pytest.raises(ValueError):
        authority.issue(ca.make_csr(ca.new_key()), member_id)


def test_expires_in(authority):
    csr = ca.make_csr(ca.new_key())
    assert 24 * 3600 - 60 < ca.expires_in(authority.issue(csr, "a")) <= 24 * 3600
    assert ca.expires_in(authority.issue(csr, "a", hours=-0.05)) < 0


def test_pairing_code():
    one, two = ca.public_bytes(ca.new_key()), ca.public_bytes(ca.new_key())
    code = ca.pairing_code("ab" * 32, one)
    assert re.fullmatch(r"\d{3} \d{3}", code)
    assert ca.pairing_code("ab" * 32, one) == code
    assert len({code, ca.pairing_code("cd" * 32, one), ca.pairing_code("ab" * 32, two)}) == 3


@pytest.mark.parametrize("host", ["10.0.0.5", "pool.local", "fe80::1", "::1"])
def test_link_round_trip(host):
    link = ca.make_link(host, 7443, "ab" * 32)
    assert ca.parse_link(f"  {link}\n") == ca.Link(host, 7443, "ab" * 32)
    assert ("[" in link) == (":" in host)


@pytest.mark.parametrize("text", [
    "", "hello", "http://10.0.0.5:7443/" + "ab" * 32, "pool://10.0.0.5/" + "ab" * 32, "pool://10.0.0.5:7443",
    "pool://10.0.0.5:7443/abcd", "pool://10.0.0.5:0/" + "ab" * 32, "pool://10.0.0.5:70000/" + "ab" * 32,
    "pool://:7443/" + "ab" * 32, "pool://fe80::1:7443/" + "ab" * 32, "pool://[::1:7443/" + "ab" * 32,
    "pool://me@10.0.0.5:7443/" + "ab" * 32, "pool://10.0.0.5:7443/" + "zz" * 32,
])
def test_bad_links_are_explained(text):
    with pytest.raises(ValueError, match="pool://"):
        ca.parse_link(text)


def test_check_ca(authority, tmp_path):
    ca.check_ca(authority.ca_pem, authority.fingerprint)
    ca.check_ca(authority.ca_pem, authority.fingerprint.upper())
    other = ca.Authority.load_or_create(tmp_path / "other", "Lab")
    for pem in (other.ca_pem, b"junk", authority.ca_pem + other.ca_pem):
        with pytest.raises(ValueError):
            ca.check_ca(pem, authority.fingerprint)
