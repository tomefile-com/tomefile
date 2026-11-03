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

from tomefile.errors import TomeError
from tomefile.manifest import ID_RE

PAYLOAD = "checksums.sha256"


def sign_checksums(checksums: bytes, key_path: Path, signer: str) -> bytes:
    if ID_RE.fullmatch(signer) is None:
        raise TomeError("signer must be a reverse-DNS id")
    try:
        loaded = load_pem_private_key(key_path.read_bytes(), password=None)
    except (OSError, ValueError) as exc:
        raise TomeError(f"cannot read signing key {key_path}") from exc
    if not isinstance(loaded, Ed25519PrivateKey):
        raise TomeError("signing key must be an Ed25519 PEM PKCS#8 key")
    public = loaded.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    signature = loaded.sign(checksums)
    if len(public) != 32 or len(signature) != 64:
        raise TomeError("unexpected Ed25519 key size")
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
        raise TomeError("signature.json is not UTF-8 JSON") from exc
    if not isinstance(body, dict):
        raise TomeError("signature.json must be an object")
    if body.get("algorithm") != "ed25519" or body.get("payload") != PAYLOAD:
        raise TomeError("unsupported signature")
    signer = body.get("signer")
    if not isinstance(signer, str) or ID_RE.fullmatch(signer) is None:
        raise TomeError("signature signer is invalid")
    public_text = body.get("public_key")
    signature_text = body.get("signature")
    if not isinstance(public_text, str) or not isinstance(signature_text, str):
        raise TomeError("signature encoding is invalid")
    try:
        public = base64.b64decode(public_text)
        signature = base64.b64decode(signature_text)
    except ValueError as exc:
        raise TomeError("signature encoding is invalid") from exc
    if len(public) != 32 or len(signature) != 64:
        raise TomeError("bad signature key length")
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(signature, checksums)
    except InvalidSignature as exc:
        raise TomeError("signature does not match checksums.sha256") from exc
    trusted = _trusted_key(config_root, signer)
    if require_trusted:
        if trusted != public_text:
            raise TomeError(f"signer {signer} is not trusted")
        return []
    if trusted != public_text:
        return [f"signer {signer} is not in the trust store"]
    return []


def _trusted_key(config_root: Path, signer: str) -> str | None:
    path = config_root / "trusted" / signer
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8").strip()
