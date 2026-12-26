from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from tomefile.archive import SIGNATURE, scan_archive, verify_hashes
from tomefile.database import read_meta
from tomefile.errors import tome_error
from tomefile.hashing import sha256_file
from tomefile.manifest import Manifest, ModelRef, assert_meta, parse_manifest
from tomefile.models import cache_model_archive, cache_model_file, cached_model
from tomefile.signing import verify_signature


@dataclass
class Prepared:
    manifest: Manifest
    db_path: Path
    embed_path: Path
    chat_path: Path | None
    rerank_path: Path | None
    archive_sha: str


def prepare(
    path: Path,
    *,
    cache_root: Path,
    config_root: Path,
    require_signature: bool,
    llm: Path | None,
    require_chat: bool = True,
    reranker: Path | None = None,
    key: bytes | None = None,
) -> Prepared:
    suffix = path.suffix.lower()
    if suffix not in {".tome", ".tbox"}:
        raise tome_error(
            "open the .tome",
            "file must end in .tome",
            "a path ending in .tome",
            "this reader opens tomefile archives only",
        )
    archive_sha, hashes, members = scan_archive(path)
    if "checksums.sha256" not in members:
        raise tome_error(
            "open the .tome",
            "checksums.sha256 is missing",
            "a checksums.sha256 member that lists every other member",
            "without checksums the file cannot be checked for damage",
        )
    checksums = verify_hashes(members["checksums.sha256"], hashes)
    _check_signature(members, checksums, config_root, require_signature)
    if "manifest.json" not in members:
        raise tome_error(
            "open the .tome",
            "manifest.json is missing",
            "manifest.json, checksums.sha256, and the knowledge database in the archive",
            "serve and inspect need those members",
        )
    manifest = parse_manifest(members["manifest.json"])
    _check_embedded_embed(manifest, hashes)
    db_path = _extract(members, cache_root / archive_sha, manifest, key)
    embed_path = _resolve_embed(path, manifest, hashes, cache_root)
    assert_meta(manifest, read_meta(db_path), sha256_file(embed_path))
    chat_path = _resolve_chat(path, manifest, hashes, cache_root, llm) if require_chat else None
    rerank_path = _resolve_rerank(path, manifest, hashes, cache_root, reranker)
    return Prepared(manifest, db_path, embed_path, chat_path, rerank_path, archive_sha)


def _check_signature(
    members: dict[str, bytes],
    checksums: bytes,
    config_root: Path,
    require_signature: bool,
) -> None:
    if SIGNATURE not in members:
        if require_signature:
            raise tome_error(
            "open the .tome",
            "archive is unsigned",
            "a signature.json written with --sign, because --require-signature is set",
            "this open refuses unsigned files",
        )
        print("warning: unsigned archive", file=sys.stderr)
        return
    for warning in verify_signature(
        checksums,
        members[SIGNATURE],
        config_root=config_root,
        require_trusted=require_signature,
    ):
        print(f"warning: {warning}", file=sys.stderr)


def _check_embedded_embed(manifest: Manifest, hashes: dict[str, str]) -> None:
    if not isinstance(manifest.embed, str):
        return
    digest = hashes.get(manifest.embed)
    if digest is None:
        raise tome_error(
            "open the .tome",
            f"{manifest.embed} is missing",
            "the archive to contain the embedded embedding model",
            "serve cannot embed queries without those weights",
        )
    if digest != manifest.embedding_sha256:
        raise tome_error(
            "open the .tome",
            "models/embed.gguf does not match embedding.sha256",
            "the embedded embedder bytes to match the manifest hash",
            "a different embedder would retrieve the wrong chunks",
        )


def _extract(members: dict[str, bytes], dest: Path, manifest: Manifest, key: bytes | None) -> Path:
    from tomefile.crypto import unlock_database

    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "checksums.sha256"):
        if name not in members:
            raise tome_error(
            "open the .tome",
            f"{name} is missing",
            "manifest.json, checksums.sha256, and the knowledge database in the archive",
            "serve and inspect need those members",
        )
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(members[name])
    db_bytes = unlock_database(members, key, encrypted=manifest.encrypted)
    db_target = dest / "knowledge" / "vectors.db"
    db_target.parent.mkdir(parents=True, exist_ok=True)
    db_target.write_bytes(db_bytes)
    if SIGNATURE in members:
        (dest / SIGNATURE).write_bytes(members[SIGNATURE])
    return dest / "knowledge" / "vectors.db"


def _resolve_embed(archive: Path, manifest: Manifest, hashes: dict[str, str], cache_root: Path) -> Path:
    if isinstance(manifest.embed, ModelRef):
        cached = cached_model(cache_root, manifest.embed.sha256)
        if cached is None:
            raise tome_error(
                "open the .tome",
                f"missing model {manifest.embed.filename} sha256 {manifest.embed.sha256}",
                "that embedder already present in ~/.cache/tomefile/models",
                "this file references the embedder by hash and does not contain the weights",
            )
        return cached
    if manifest.embed not in hashes:
        raise tome_error(
            "open the .tome",
            f"{manifest.embed} is missing",
            "the archive to contain the embedded embedding model",
            "serve cannot embed queries without those weights",
        )
    return cache_model_archive(
        archive,
        manifest.embed,
        manifest.embedding_sha256,
        Path(manifest.embed).name,
        cache_root,
    )


def _resolve_chat(
    archive: Path,
    manifest: Manifest,
    hashes: dict[str, str],
    cache_root: Path,
    llm: Path | None,
) -> Path:
    if manifest.chat is None:
        if llm is None:
            raise tome_error(
            "serve the .tome",
            "the file has no chat model, and --llm was not given",
            "either a .tome that already contains models/chat.gguf, or --llm pointing at a chat GGUF",
            "serve needs a chat model to answer. This file only has knowledge and the embedder",
        )
        _, cached = cache_model_file(llm, cache_root)
        return cached
    expected = _chat_sha(manifest, hashes)
    if llm is not None:
        digest, cached = cache_model_file(llm, cache_root)
        if digest != expected:
            raise tome_error(
            "serve the .tome",
            f"--llm sha256 {digest} does not match models.chat {expected}",
            "--llm pointing at the same chat GGUF named in the file",
            "a different chat model would ignore the model this file was packed with",
        )
        return cached
    if isinstance(manifest.chat, ModelRef):
        cached = cached_model(cache_root, manifest.chat.sha256)
        if cached is None:
            raise tome_error(
                "serve the .tome",
                f"missing model {manifest.chat.filename} sha256 {manifest.chat.sha256}",
                "that chat model already present in ~/.cache/tomefile/models, or --llm pointing at the same file",
                "this file references the chat model by hash and does not contain the weights",
            )
        return cached
    assert isinstance(manifest.chat, str)
    return cache_model_archive(archive, manifest.chat, expected, Path(manifest.chat).name, cache_root)


def _resolve_rerank(
    archive: Path,
    manifest: Manifest,
    hashes: dict[str, str],
    cache_root: Path,
    reranker: Path | None,
) -> Path | None:
    if manifest.rerank is None:
        if reranker is None:
            return None
        digest, cached = cache_model_file(reranker, cache_root)
        return cached
    expected = manifest.rerank_sha256
    if reranker is not None:
        digest, cached = cache_model_file(reranker, cache_root)
        if digest != expected:
            raise tome_error(
            "serve the .tome",
            f"--reranker sha256 {digest} does not match rerank.sha256 {expected}",
            "--reranker pointing at the same reranker named in the file",
            "a different reranker would reorder chunks with the wrong model",
        )
        return cached
    if isinstance(manifest.rerank, ModelRef):
        cached = cached_model(cache_root, manifest.rerank.sha256)
        if cached is None:
            raise tome_error(
                "serve the .tome",
                f"missing model {manifest.rerank.filename} sha256 {manifest.rerank.sha256}",
                "that reranker already present in ~/.cache/tomefile/models, or --reranker pointing at the same file",
                "this file references the reranker by hash and does not contain the weights",
            )
        return cached
    if manifest.rerank not in hashes:
        raise tome_error(
            "serve the .tome",
            f"{manifest.rerank} is missing",
            "the archive to contain the embedded reranker",
            "serve cannot rerank without those weights",
        )
    if hashes[manifest.rerank] != expected:
        raise tome_error(
            "serve the .tome",
            "models/rerank.gguf does not match rerank.sha256",
            "the embedded reranker bytes to match the manifest hash",
            "a mismatched reranker would score the wrong model",
        )
    return cache_model_archive(
        archive,
        manifest.rerank,
        expected,
        Path(manifest.rerank).name,
        cache_root,
    )


def _chat_sha(manifest: Manifest, hashes: dict[str, str]) -> str:
    if isinstance(manifest.chat, ModelRef):
        return manifest.chat.sha256
    if isinstance(manifest.chat, str):
        digest = hashes.get(manifest.chat)
        if digest is None:
            raise tome_error(
            "serve the .tome",
            f"{manifest.chat} is missing",
            "the archive to contain the embedded chat model",
            "serve cannot answer without those weights",
        )
        return digest
    raise tome_error(
            "serve the .tome",
            "models.chat is missing",
            "a chat model in the file or --llm",
            "serve needs a chat model to answer",
        )
