from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from tomefile.build import build_tome


def plain_cli(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def fake_embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [byte / 255 for byte in digest[:8]]


def write_key(directory: Path) -> tuple[Path, str]:
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    path = directory / "publisher.pem"
    path.write_bytes(pem)
    public = base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
    return path, public


def build_sample(
    root: Path,
    *,
    text: str = "alpha knowledge about leave.\n",
    filename: str = "handbook.txt",
    sign: bool = False,
    redistribute_embed: bool = True,
    embed_model: bool = False,
    package_id: str = "com.example.handbook",
    top_k: int = 3,
    query_prefix: str = "",
    passage_prefix: str = "",
    chunk_size: int = 500,
    chunk_overlap: int = 0,
    embed=fake_embed,
    system_prompt: str | None = None,
) -> Path:
    source = root / "docs"
    source.mkdir()
    (source / filename).write_text(text, encoding="utf-8")
    (source / "skip.pdf").write_bytes(b"%PDF")
    model = root / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = root / "handbook.tome"
    key = None
    if sign:
        key, _public = write_key(root)
    build_tome(
        source,
        output,
        package_id=package_id,
        revision=2,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=embed,
        knowledge_license="internal",
        top_k=top_k,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        redistribute_embed=redistribute_embed,
        system_prompt=system_prompt,
        embed_model=embed_model,
        sign_key=key,
        cache_root=root / "cache",
    )
    return output
