from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from tomefile.archive import SIGNATURE, read_archive, verify_checksums
from tomefile.database import read_meta
from tomefile.errors import TomeError
from tomefile.hashing import sha256_bytes, sha256_file
from tomefile.manifest import Manifest, ModelRef, assert_meta, parse_manifest
from tomefile.models import cache_model_bytes, cache_model_file, cached_model
from tomefile.signing import verify_signature


@dataclass
class Prepared:
    manifest: Manifest
    db_path: Path
    embed_path: Path
    chat_path: Path | None
    archive_sha: str


def prepare(
    path: Path,
    *,
    cache_root: Path,
    config_root: Path,
    require_signature: bool,
    llm: Path | None,
    engine: str,
) -> Prepared:
    if engine not in {"internal", "ollama"}:
        raise TomeError("--engine must be internal or ollama")
    suffix = path.suffix.lower()
    if suffix not in {".tome", ".tbox"}:
        raise TomeError("file must end in .tome or .tbox")
    archive_sha, members = read_archive(path)
    checksums = verify_checksums(members)
    _check_signature(members, checksums, config_root, require_signature)
    manifest = parse_manifest(members["manifest.json"])
    expected = "data_tome" if suffix == ".tome" else "tomebox"
    if manifest.type != expected:
        raise TomeError(f"{suffix} files must have type {expected}")
    _check_embedded_embed(manifest, members)
    db_path = _extract(members, cache_root / archive_sha)
    embed_path = _resolve_embed(manifest, members, cache_root)
    assert_meta(manifest, read_meta(db_path), sha256_file(embed_path))
    chat_path = None
    if engine == "internal":
        chat_path = _resolve_chat(manifest, members, cache_root, llm, suffix)
    elif llm is not None:
        raise TomeError("--llm cannot be combined with --engine ollama")
    return Prepared(manifest, db_path, embed_path, chat_path, archive_sha)


def _check_signature(
    members: dict[str, bytes],
    checksums: bytes,
    config_root: Path,
    require_signature: bool,
) -> None:
    if SIGNATURE not in members:
        if require_signature:
            raise TomeError("archive is unsigned")
        print("warning: unsigned archive", file=sys.stderr)
        return
    for warning in verify_signature(
        checksums,
        members[SIGNATURE],
        config_root=config_root,
        require_trusted=require_signature,
    ):
        print(f"warning: {warning}", file=sys.stderr)


def _check_embedded_embed(manifest: Manifest, members: dict[str, bytes]) -> None:
    if not isinstance(manifest.embed, str):
        return
    member = members.get(manifest.embed)
    if member is None:
        raise TomeError(f"{manifest.embed} is missing")
    if sha256_bytes(member) != manifest.embedding_sha256:
        raise TomeError("models/embed.gguf does not match embedding.sha256")


def _extract(members: dict[str, bytes], dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "checksums.sha256", "knowledge/vectors.db"):
        if name not in members:
            raise TomeError(f"{name} is missing")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(members[name])
    if SIGNATURE in members:
        (dest / SIGNATURE).write_bytes(members[SIGNATURE])
    return dest / "knowledge" / "vectors.db"


def _resolve_embed(manifest: Manifest, members: dict[str, bytes], cache_root: Path) -> Path:
    if isinstance(manifest.embed, ModelRef):
        cached = cached_model(cache_root, manifest.embed.sha256)
        if cached is None:
            raise TomeError(
                f"missing model {manifest.embed.filename} sha256 {manifest.embed.sha256}"
            )
        return cached
    return cache_model_bytes(
        members[manifest.embed],
        manifest.embedding_sha256,
        Path(manifest.embed).name,
        cache_root,
    )


def _resolve_chat(
    manifest: Manifest,
    members: dict[str, bytes],
    cache_root: Path,
    llm: Path | None,
    suffix: str,
) -> Path:
    if suffix == ".tome":
        if llm is None:
            raise TomeError("--llm is required when serving a .tome with the internal engine")
        _, cached = cache_model_file(llm, cache_root)
        return cached
    expected = _chat_sha(manifest, members)
    if llm is not None:
        digest, cached = cache_model_file(llm, cache_root)
        if digest != expected:
            raise TomeError(f"--llm sha256 {digest} does not match models.chat {expected}")
        return cached
    if isinstance(manifest.chat, ModelRef):
        cached = cached_model(cache_root, manifest.chat.sha256)
        if cached is None:
            raise TomeError(
                f"missing model {manifest.chat.filename} sha256 {manifest.chat.sha256}"
            )
        return cached
    assert isinstance(manifest.chat, str)
    return cache_model_bytes(members[manifest.chat], expected, Path(manifest.chat).name, cache_root)


def _chat_sha(manifest: Manifest, members: dict[str, bytes]) -> str:
    if isinstance(manifest.chat, ModelRef):
        return manifest.chat.sha256
    if isinstance(manifest.chat, str):
        member = members.get(manifest.chat)
        if member is None:
            raise TomeError(f"{manifest.chat} is missing")
        return sha256_bytes(member)
    raise TomeError("models.chat is missing")
