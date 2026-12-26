from __future__ import annotations

import base64
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
    load_pem_private_key,
)

from tomefile.errors import tome_error
from tomefile.manifest import ID_RE

PAYLOAD = "checksums.sha256"


def write_sign_key(path: Path) -> str:
    if path.exists():
        raise tome_error(
            "create a signing key",
            f"{path} already exists",
            "a new path for the Ed25519 private key",
            "overwriting a signing key would make existing signatures unverifiable with the old public key",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    path.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    path.chmod(0o600)
    return public_key_b64(path)


def public_key_b64(path: Path) -> str:
    try:
        loaded = load_pem_private_key(path.read_bytes(), password=None)
    except (OSError, ValueError) as exc:
        raise tome_error(
            "read the signing key",
            f"cannot read signing key {path}",
            "a readable Ed25519 PEM PKCS#8 private key",
            "the public key is derived from that private key",
        ) from exc
    if not isinstance(loaded, Ed25519PrivateKey):
        raise tome_error(
            "read the signing key",
            "signing key must be an Ed25519 PEM PKCS#8 key",
            "an Ed25519 private key in PEM PKCS#8 form",
            "tomefile signatures use Ed25519 only",
        )
    public = loaded.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(public).decode("ascii")


def trust_signer(config_root: Path, signer: str, public_b64: str) -> Path:
    if ID_RE.fullmatch(signer) is None:
        raise tome_error(
            "trust a signer",
            "signer must be a reverse-DNS id",
            "a signer such as com.tomefile",
            "the trust store looks up the publisher by that id",
        )
    try:
        public = base64.b64decode(public_b64, validate=True)
    except ValueError as exc:
        raise tome_error(
            "trust a signer",
            "public key is not valid base64",
            "a base64-encoded 32-byte Ed25519 public key",
            "the trust store compares that key with signature.json",
        ) from exc
    if len(public) != 32:
        raise tome_error(
            "trust a signer",
            "public key must be 32 bytes",
            "a base64-encoded 32-byte Ed25519 public key",
            "Ed25519 public keys have a fixed size",
        )
    path = config_root / "trusted" / signer
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(public_b64.strip() + "\n", encoding="utf-8")
    return path


def list_trusted(config_root: Path) -> list[tuple[str, str]]:
    root = config_root / "trusted"
    if not root.is_dir():
        return []
    found: list[tuple[str, str]] = []
    for path in sorted(root.iterdir()):
        if path.is_file():
            found.append((path.name, path.read_text(encoding="utf-8").strip()))
    return found


def remove_trusted(config_root: Path, signer: str) -> None:
    path = config_root / "trusted" / signer
    if not path.is_file():
        raise tome_error(
            "remove a trusted signer",
            f"{signer} is not in the trust store",
            "a signer previously added with tomefile trust add",
            "there is nothing to remove",
        )
    path.unlink()


def sign_checksums(checksums: bytes, key_path: Path, signer: str) -> bytes:
    if ID_RE.fullmatch(signer) is None:
        raise tome_error(
            "sign the archive",
            "signer must be a reverse-DNS id",
            "a signer such as com.example",
            "the signature records who published the file",
        )
    try:
        loaded = load_pem_private_key(key_path.read_bytes(), password=None)
    except (OSError, ValueError) as exc:
        raise tome_error(
            "sign the archive",
            f"cannot read signing key {key_path}",
            "a readable Ed25519 PEM PKCS#8 private key",
            "signing needs the private key bytes",
        ) from exc
    if not isinstance(loaded, Ed25519PrivateKey):
        raise tome_error(
            "sign the archive",
            "signing key must be an Ed25519 PEM PKCS#8 key",
            "an Ed25519 private key in PEM PKCS#8 form",
            "tomefile signatures use Ed25519 only",
        )
    public = loaded.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    signature = loaded.sign(checksums)
    if len(public) != 32 or len(signature) != 64:
        raise tome_error(
            "sign the archive",
            "unexpected Ed25519 key size",
            "a 32-byte public key and a 64-byte signature",
            "the key material is not a valid Ed25519 pair",
        )
    body = {
        "algorithm": "ed25519",
        "signer": signer,
        "public_key": base64.b64encode(public).decode("ascii"),
        "payload": PAYLOAD,
        "signature": base64.b64encode(signature).decode("ascii"),
    }
    return (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def verify_signature(
    checksums: bytes,
    signature_file: bytes,
    *,
    config_root: Path,
    require_trusted: bool,
) -> list[str]:
    try:
        body = json.loads(signature_file.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise tome_error(
            "verify the signature",
            "signature.json is not UTF-8 JSON",
            "a UTF-8 JSON object with algorithm, signer, public_key, payload, and signature",
            "the signature file cannot be parsed",
        ) from exc
    if not isinstance(body, dict):
        raise tome_error(
            "verify the signature",
            "signature.json must be an object",
            "a JSON object, not a list or string",
            "the signature fields live on one object",
        )
    if body.get("algorithm") != "ed25519" or body.get("payload") != PAYLOAD:
        raise tome_error(
            "verify the signature",
            "unsupported signature",
            "algorithm ed25519 and payload checksums.sha256",
            "this reader only checks that signature form",
        )
    signer = body.get("signer")
    if not isinstance(signer, str) or ID_RE.fullmatch(signer) is None:
        raise tome_error(
            "verify the signature",
            "signature signer is invalid",
            "signer to be a reverse-DNS id",
            "the trust store looks up the publisher by that id",
        )
    public_text = body.get("public_key")
    signature_text = body.get("signature")
    if not isinstance(public_text, str) or not isinstance(signature_text, str):
        raise tome_error(
            "verify the signature",
            "signature encoding is invalid",
            "public_key and signature as base64 strings",
            "the signature bytes cannot be decoded",
        )
    try:
        public = base64.b64decode(public_text)
        signature = base64.b64decode(signature_text)
    except ValueError as exc:
        raise tome_error(
            "verify the signature",
            "signature encoding is invalid",
            "public_key and signature as base64 strings",
            "the signature bytes cannot be decoded",
        ) from exc
    if len(public) != 32 or len(signature) != 64:
        raise tome_error(
            "verify the signature",
            "bad signature key length",
            "a 32-byte public key and a 64-byte signature",
            "Ed25519 keys and signatures have fixed sizes",
        )
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(signature, checksums)
    except InvalidSignature as exc:
        raise tome_error(
            "verify the signature",
            "signature does not match checksums.sha256",
            "a signature made over the current checksums.sha256",
            "the archive or the signature was changed after signing",
        ) from exc
    trusted = _trusted_key(config_root, signer)
    if require_trusted:
        if trusted != public_text:
            raise tome_error(
                "verify the signature",
                f"signer {signer} is not trusted",
                f"~/.config/tomefile/trusted/{signer} to contain the same public key",
                "--require-signature accepts only publishers in the local trust store",
            )
        return []
    if trusted != public_text:
        return [f"signer {signer} is not in the trust store"]
    return []


def _trusted_key(config_root: Path, signer: str) -> str | None:
    path = config_root / "trusted" / signer
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8").strip()
