from __future__ import annotations

import base64
import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tomefile.errors import tome_error

KEY_HEADER = "tomefile-key-v1"
NONCE_SIZE = 12
KEY_SIZE = 32
PLAIN_DB = "knowledge/vectors.db"
LOCKED_DB = "knowledge/vectors.db.enc"


def write_key(path: Path) -> None:
    if path.exists():
        raise tome_error(
            "create a key file",
            f"{path} already exists",
            "a new path for the key file",
            "overwriting a key would make existing encrypted files unreadable",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    secret = base64.b64encode(os.urandom(KEY_SIZE)).decode("ascii")
    path.write_text(f"{KEY_HEADER}\n{secret}\n", encoding="utf-8")
    path.chmod(0o600)


def load_key(path: Path) -> bytes:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise tome_error(
            "read the key file",
            f"cannot read {path}",
            "a readable tomefile key file",
            "encrypted knowledge cannot be opened without the key",
        ) from exc
    if len(lines) != 2 or lines[0] != KEY_HEADER:
        raise tome_error(
            "read the key file",
            f"{path} is not a tomefile key file",
            f"a file whose first line is {KEY_HEADER}",
            "the key file format is fixed so a random file is not treated as a key",
        )
    try:
        key = base64.b64decode(lines[1], validate=True)
    except ValueError as exc:
        raise tome_error(
            "read the key file",
            f"{path} does not contain a valid key",
            "a base64-encoded 32-byte key",
            "the key bytes cannot be decoded",
        ) from exc
    if len(key) != KEY_SIZE:
        raise tome_error(
            "read the key file",
            f"{path} does not contain a 32-byte key",
            "a base64-encoded 32-byte key",
            "AES-256 needs a 32-byte key",
        )
    return key


def encrypt_bytes(key: bytes, plaintext: bytes) -> bytes:
    nonce = os.urandom(NONCE_SIZE)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, None)


def decrypt_bytes(key: bytes, blob: bytes) -> bytes:
    if len(blob) <= NONCE_SIZE:
        raise tome_error(
            "decrypt the knowledge",
            "the encrypted database is truncated",
            "a nonce plus AES-GCM ciphertext",
            "the encrypted member is not a complete ciphertext",
        )
    nonce = blob[:NONCE_SIZE]
    try:
        return AESGCM(key).decrypt(nonce, blob[NONCE_SIZE:], None)
    except InvalidTag as exc:
        raise tome_error(
            "decrypt the knowledge",
            "the key does not open this file",
            "the same key file that was used to encrypt the knowledge",
            "a wrong or damaged key cannot decrypt the database",
        ) from exc


def lock_database(members: dict[str, object], key: bytes | None) -> dict[str, object]:
    locked = dict(members)
    plaintext = locked.pop(PLAIN_DB, None)
    locked.pop(LOCKED_DB, None)
    if not isinstance(plaintext, bytes):
        raise tome_error(
            "encrypt the knowledge",
            "knowledge/vectors.db is missing",
            "a plaintext knowledge database to encrypt",
            "there is nothing to lock",
        )
    if key is None:
        locked[PLAIN_DB] = plaintext
        return locked
    locked[LOCKED_DB] = encrypt_bytes(key, plaintext)
    return locked


def unlock_database(members: dict[str, bytes], key: bytes | None, *, encrypted: bool) -> bytes:
    if not encrypted:
        payload = members.get(PLAIN_DB)
        if payload is None:
            raise tome_error(
                "open the knowledge",
                "knowledge/vectors.db is missing",
                "a plaintext knowledge database",
                "this file is not marked encrypted",
            )
        return payload
    if key is None:
        raise tome_error(
            "open the knowledge",
            "this .tome is encrypted and --key was not given",
            "--key pointing at the company key file",
            "the knowledge stays locked without that key",
        )
    blob = members.get(LOCKED_DB)
    if blob is None:
        raise tome_error(
            "open the knowledge",
            "knowledge/vectors.db.enc is missing",
            "an encrypted knowledge member",
            "the manifest says the file is encrypted",
        )
    return decrypt_bytes(key, blob)
