import asyncio
import base64
import datetime
import os
import re
import ssl
import stat

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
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
    assert names_in(pem) == ["pool:abc123", "abc123.pool"]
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
    assert names_in(pem) == ["pool:abc123", "abc123.pool"]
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


def test_pairing_code(tmp_path):
    for name in "ab":
        (tmp_path / name).mkdir()
    one, two = ca.public_bytes(ca.new_key()), ca.public_bytes(ca.new_key())
    pool = ca.Authority.load_or_create(tmp_path / "a", "A")
    other = ca.Authority.load_or_create(tmp_path / "b", "A")
    code = pool.pairing_code(one)
    assert re.fullmatch(r"\d{3} \d{3}", code)
    assert ca.Authority.load_or_create(tmp_path / "a", "A").pairing_code(one) == code
    assert len({code, other.pairing_code(one), pool.pairing_code(two)}) == 3  # needs the pool's secret key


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


def identity(authority, folder, member_id, hours=24, key=None):
    key_path, cert_path = folder / f"{member_id}.key", folder / f"{member_id}.pem"
    key = key or ca.load_or_create_key(key_path)
    cert_path.write_bytes(authority.issue(ca.make_csr(key), member_id, hours))
    return cert_path, key_path


async def meet(server_ctx, client_ctx, name=None):
    """Returns (who the server saw, who the client saw), or raises if either side refuses."""
    seen = asyncio.get_running_loop().create_future()

    async def serve(reader, writer):
        seen.set_result(ca.peer_id(writer.get_extra_info("ssl_object")))
        writer.write(b"hi")
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0, ssl=server_ctx)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1], ssl=client_ctx, server_hostname=name)
        try:
            if await reader.read(2) != b"hi":
                raise ConnectionError("turned away")
            assert writer.get_extra_info("ssl_object").version() == "TLSv1.3"
            return await seen, ca.peer_id(writer.get_extra_info("ssl_object"))
        finally:
            writer.close()
    finally:
        server.close()


@pytest.fixture
def server(authority, tmp_path):
    return ca.server_context(authority.ca_pem, *identity(authority, tmp_path, "manager"), require_client=True)


async def test_both_sides_learn_who_the_other_is(authority, server, tmp_path):
    client = ca.client_context(authority.ca_pem, *identity(authority, tmp_path, "abc"))
    assert await meet(server, client) == ("abc", "manager")


async def test_tls_itself_can_insist_on_the_manager(authority, server, tmp_path):
    strict = ca.client_context(authority.ca_pem, *identity(authority, tmp_path, "abc"), check_host=True)
    assert await meet(server, strict, ca.host_of("manager")) == ("abc", "manager")
    impostor = ca.server_context(authority.ca_pem, *identity(authority, tmp_path, "def"), require_client=True)
    with pytest.raises(ssl.SSLCertVerificationError):
        await meet(impostor, strict, ca.host_of("manager"))


async def test_certificate_is_optional_only_when_asked(authority, server, tmp_path):
    anonymous = ca.client_context(authority.ca_pem)
    with pytest.raises(OSError):
        await meet(server, anonymous)
    open_door = ca.server_context(authority.ca_pem, *identity(authority, tmp_path, "manager"), require_client=False)
    assert await meet(open_door, anonymous) == (None, "manager")


@pytest.mark.parametrize("require", [True, False])
async def test_certificate_from_another_authority_is_refused(authority, tmp_path, require):
    other = ca.Authority.load_or_create(tmp_path / "other", "Lab")
    (tmp_path / "fake").mkdir()
    stranger = identity(other, tmp_path / "fake", "abc")
    mine = ca.server_context(authority.ca_pem, *identity(authority, tmp_path, "manager"), require_client=require)
    with pytest.raises(OSError):
        await meet(mine, ca.client_context(authority.ca_pem, *stranger))
    theirs = ca.server_context(other.ca_pem, *identity(other, tmp_path / "fake", "manager"), require_client=require)
    with pytest.raises(ssl.SSLCertVerificationError):
        await meet(theirs, ca.client_context(authority.ca_pem))


async def test_expired_certificates_are_refused(authority, server, tmp_path):
    with pytest.raises(OSError):
        await meet(server, ca.client_context(authority.ca_pem, *identity(authority, tmp_path, "abc", hours=-0.05)))
    stale = ca.server_context(authority.ca_pem, *identity(authority, tmp_path, "manager", hours=-0.05), require_client=False)
    with pytest.raises(ssl.SSLCertVerificationError):
        await meet(stale, ca.client_context(authority.ca_pem))


async def test_a_member_cannot_make_certificates(authority, server, tmp_path):
    member_pem, member_key = identity(authority, tmp_path, "abc")
    signer = ca.load_or_create_key(member_key)
    forged_key = ca.new_key()
    now = datetime.datetime.now(datetime.timezone.utc)
    forged = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([]))
        .issuer_name(x509.load_pem_x509_certificate(member_pem.read_bytes()).subject)
        .public_key(forged_key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier("pool:manager")]), True)
        .sign(signer, hashes.SHA256())
    )
    chain, key_path = tmp_path / "forged.pem", tmp_path / "forged.key"
    chain.write_bytes(forged.public_bytes(Encoding.PEM) + member_pem.read_bytes())
    key_path.write_bytes(forged_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    with pytest.raises(OSError):
        await meet(server, ca.client_context(authority.ca_pem, chain, key_path))


async def test_renewed_certificate_is_used_by_new_connections(authority, server, tmp_path):
    cert, key = identity(authority, tmp_path, "abc", hours=-0.05)
    client = ca.client_context(authority.ca_pem, cert, key)
    with pytest.raises(OSError):
        await meet(server, client)
    identity(authority, tmp_path, "abc")
    client.load_cert_chain(cert, key)
    assert await meet(server, client) == ("abc", "manager")

    identity(authority, tmp_path, "manager", hours=-0.05)
    server.load_cert_chain(tmp_path / "manager.pem", tmp_path / "manager.key")
    with pytest.raises(ssl.SSLCertVerificationError):
        await meet(server, client)


def test_no_session_tickets_so_every_connection_shows_a_certificate(server):
    assert server.num_tickets == 0
