"""The pool's certificate authority: keys, certificates, TLS settings and pairing codes."""
import datetime
import hmac
import os
import re
import ssl
import tempfile
from pathlib import Path
from typing import NamedTuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

CLOCK_SLACK = datetime.timedelta(minutes=5)
CA_LIFETIME = datetime.timedelta(days=3653)
MANAGER_ID = "manager"


def write_private(path: Path, data: bytes) -> None:
    """Writes a file only this user can read. It appears complete or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".new-")  # mkstemp creates it 0600
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def new_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def load_or_create_key(path: Path) -> ec.EllipticCurvePrivateKey:
    """Reads the PEM key at path, making a new one if there is none."""
    if not path.exists():
        pem = new_key().private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
        write_private(path, pem)
    return serialization.load_pem_private_key(path.read_bytes(), password=None)


def public_bytes(key: ec.EllipticCurvePrivateKey) -> bytes:
    """The public half of a key, as DER SubjectPublicKeyInfo."""
    return _der(key.public_key())


def _der(public_key) -> bytes:
    return public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def make_csr(key: ec.EllipticCurvePrivateKey) -> bytes:
    request = x509.CertificateSigningRequestBuilder().subject_name(x509.Name([]))
    return request.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)


def _csr_key(csr_pem: bytes) -> ec.EllipticCurvePublicKey:
    try:
        request = x509.load_pem_x509_csr(csr_pem)
        key = request.public_key()
        signed = request.is_signature_valid
    except Exception as e:  # the parser raises several unrelated types
        raise ValueError("not a certificate request") from e
    if not signed:
        raise ValueError("the certificate request has a bad signature")
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("the key must be P-256")
    return key


def csr_public_key(csr_pem: bytes) -> bytes:
    """The key a request asks to have certified, after checking the request is signed with it."""
    return _der(_csr_key(csr_pem))


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name[:64] or "pool")])


def _usage(**allowed: bool) -> x509.KeyUsage:
    names = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment",
             "key_agreement", "key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
    return x509.KeyUsage(**{n: allowed.get(n, False) for n in names})


def _self_signed(key: ec.EllipticCurvePrivateKey, name: str) -> bytes:
    certificate = (
        x509.CertificateBuilder()
        .subject_name(_name(name))
        .issuer_name(_name(name))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(_now() - CLOCK_SLACK)
        .not_valid_after(_now() + CA_LIFETIME)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(_usage(key_cert_sign=True, crl_sign=True), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM)


class Authority:
    """Signs the certificates of one pool."""

    def __init__(self, key: ec.EllipticCurvePrivateKey, ca_pem: bytes):
        self._key = key
        self._certificate = x509.load_pem_x509_certificate(ca_pem)
        if _der(self._certificate.public_key()) != public_bytes(key):
            raise ValueError("ca.key does not belong to ca.pem")
        self.ca_pem = ca_pem
        self.fingerprint = self._certificate.fingerprint(hashes.SHA256()).hex()

    @classmethod
    def load_or_create(cls, dir: Path, name: str) -> "Authority":
        key_path, certificate_path = Path(dir) / "ca.key", Path(dir) / "ca.pem"
        if certificate_path.exists() and not key_path.exists():
            raise ValueError(f"{key_path} is missing; restore it from a backup")
        key = load_or_create_key(key_path)
        if not certificate_path.exists():
            write_private(certificate_path, _self_signed(key, name))
        return cls(key, certificate_path.read_bytes())

    def issue(self, csr_pem: bytes, member_id: str, hours: float = 24) -> bytes:
        """Certifies the request's key as member_id. Nothing else in the request is used."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", member_id):
            raise ValueError("bad member id")
        key = _csr_key(csr_pem)
        certificate = (
            x509.CertificateBuilder()
            .subject_name(_name(member_id))
            .issuer_name(self._certificate.subject)
            .public_key(key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(_now() - CLOCK_SLACK)
            .not_valid_after(_now() + datetime.timedelta(hours=hours))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(_usage(digital_signature=True), critical=True)
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
            )
            .add_extension(_identity(member_id), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key()), critical=False)
            .sign(self._key, hashes.SHA256())
        )
        return certificate.public_bytes(serialization.Encoding.PEM)

    def pairing_code(self, public_der: bytes) -> str:
        """Six digits for one machine's key, shown on both screens so the manager accepts the one it means to.

        Only the manager can work them out, so nobody can search for a key that has someone else's code.
        """
        secret = self._key.private_numbers().private_value.to_bytes(32, "big")
        digest = hmac.digest(secret, b"pool pairing\0" + public_der, "sha256")
        digits = f"{int.from_bytes(digest, 'big') % 1_000_000:06d}"
        return f"{digits[:3]} {digits[3:]}"


def _identity(member_id: str) -> x509.SubjectAlternativeName:
    """The name others check: as an address for ordinary HTTPS clients, and as an id for peer_id."""
    return x509.SubjectAlternativeName([x509.UniformResourceIdentifier(f"pool:{member_id}"), x509.DNSName(host_of(member_id))])


def host_of(member_id: str) -> str:
    """The host name in a member's certificate. It exists only for checking who answered, not in any DNS."""
    return f"{member_id}.pool"


def expires_in(cert_pem: bytes) -> float:
    """Seconds until a certificate stops being valid; negative once it has."""
    return (x509.load_pem_x509_certificate(cert_pem).not_valid_after_utc - _now()).total_seconds()


class Link(NamedTuple):
    host: str
    port: int
    fingerprint: str


def make_link(host: str, port: int, fingerprint: str) -> str:
    return f"pool://[{host}]:{port}/{fingerprint}" if ":" in host else f"pool://{host}:{port}/{fingerprint}"


def parse_link(text: str) -> Link:
    found = re.fullmatch(
        r"pool://(?:\[([0-9A-Fa-f:.]+(?:%[\w.-]+)?)\]|([^\s:/@\[\]?#]+)):([0-9]{1,5})/([0-9A-Fa-f]{64})/?", text.strip()
    )
    if not found or not 0 < int(found[3]) < 65536:
        raise ValueError("That is not a pool link. Copy the whole line that starts with pool:// from the manager.")
    return Link(found[1] or found[2], int(found[3]), found[4].lower())


def _only_certificate(ca_pem: bytes) -> x509.Certificate:
    """A second certificate slipped into the same file would be trusted too, so refuse that."""
    try:
        certificates = x509.load_pem_x509_certificates(ca_pem)
    except ValueError as e:
        raise ValueError("the pool's certificate is damaged") from e
    if len(certificates) != 1:
        raise ValueError("expected exactly one pool certificate")
    return certificates[0]


def check_ca(ca_pem: bytes, fingerprint: str) -> None:
    """Raises ValueError unless ca_pem is the authority named in the pool link."""
    if _only_certificate(ca_pem).fingerprint(hashes.SHA256()).hex() != fingerprint.lower():
        raise ValueError("This is not the pool named in the link. Check the link with your manager.")


def _context(protocol: int, ca_pem: bytes) -> ssl.SSLContext:
    """TLS 1.3 that trusts this pool's authority and nothing else."""
    context = ssl.SSLContext(protocol)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_verify_locations(cadata=_only_certificate(ca_pem).public_bytes(serialization.Encoding.DER))
    return context


def server_context(ca_pem: bytes, cert_path: Path, key_path: Path, require_client: bool) -> ssl.SSLContext:
    """Call load_cert_chain on the result again after renewing the certificate."""
    context = _context(ssl.PROTOCOL_TLS_SERVER, ca_pem)
    context.load_cert_chain(cert_path, key_path)
    context.verify_mode = ssl.CERT_REQUIRED if require_client else ssl.CERT_OPTIONAL
    context.num_tickets = 0  # a resumed session would skip checking the certificate again
    return context


def client_context(
    ca_pem: bytes, cert_path: Path | None = None, key_path: Path | None = None, check_host: bool = False
) -> ssl.SSLContext:
    """Accepts any certificate of this pool, so the caller must check peer_id.

    With check_host, pass server_hostname=host_of(member_id) when connecting and TLS itself refuses anyone else.
    """
    context = _context(ssl.PROTOCOL_TLS_CLIENT, ca_pem)
    context.check_hostname = check_host
    if cert_path:
        context.load_cert_chain(cert_path, key_path)
    return context


def peer_id(ssl_object) -> str | None:
    """The member id in the other side's verified certificate, if it showed one."""
    certificate = ssl_object.getpeercert() or {}
    ids = [v[5:] for k, v in certificate.get("subjectAltName", ()) if k == "URI" and v.startswith("pool:")]
    return ids[0] if len(ids) == 1 else None
