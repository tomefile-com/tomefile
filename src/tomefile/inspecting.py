from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from tomefile.archive import CHECKSUMS, EXCLUDED, SIGNATURE, _safe_name, parse_checksums
from tomefile.database import database_stats, list_chunks
from tomefile.errors import TomeError
from tomefile.hashing import sha256_file
from tomefile.manifest import LicenseGrant, Manifest, ModelRef, parse_manifest
from tomefile.signing import verify_signature

DATABASE = "knowledge/vectors.db"
LOADED = {CHECKSUMS, SIGNATURE, "manifest.json", DATABASE}


def inspect_archive(path: Path, *, chunks: bool = False) -> str:
    archive_sha = sha256_file(path)
    size = path.stat().st_size
    sizes, small = _read_archive(path)
    if CHECKSUMS not in small:
        raise TomeError("checksums.sha256 is missing")
    listed = parse_checksums(small[CHECKSUMS])
    hashed = {name: digest for name, (_size, digest) in sizes.items() if name not in EXCLUDED}
    if set(listed) != set(hashed):
        raise TomeError("checksums.sha256 does not match the archive members")
    for name, digest in listed.items():
        if hashed[name] != digest:
            raise TomeError(f"checksum mismatch for {name}")
    if "manifest.json" not in small or DATABASE not in small:
        raise TomeError("manifest.json or knowledge/vectors.db is missing")
    manifest = parse_manifest(small["manifest.json"])
    stats, chunk_rows = _stats(small[DATABASE], chunks=chunks)
    return _report(path, size, archive_sha, sizes, small, manifest, stats, chunk_rows)


def _read_archive(path: Path) -> tuple[dict[str, tuple[int, str]], dict[str, bytes]]:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise TomeError(f"{path} is not a ZIP archive") from exc
    sizes: dict[str, tuple[int, str]] = {}
    small: dict[str, bytes] = {}
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if not infos:
            raise TomeError(f"{path} is empty")
        for info in infos:
            name = info.filename
            if info.compress_type != zipfile.ZIP_STORED:
                raise TomeError(f"{name} is compressed; members must use store method")
            if not _safe_name(name):
                raise TomeError(f"unsafe member {name}")
            if name in sizes:
                raise TomeError(f"duplicate member {name}")
            digest = hashlib.sha256()
            kept: list[bytes] = []
            with archive.open(info, "r") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                    if name in LOADED:
                        kept.append(block)
            sizes[name] = (info.file_size, digest.hexdigest())
            if name in LOADED:
                small[name] = b"".join(kept)
    return sizes, small


def _stats(
    database: bytes, *, chunks: bool
) -> tuple[dict[str, object], list[tuple[int, str, int, int, str]]]:
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(database)
        rows = list_chunks(db_path) if chunks else []
        return database_stats(db_path), rows


def _report(
    path: Path,
    size: int,
    archive_sha: str,
    sizes: dict[str, tuple[int, str]],
    small: dict[str, bytes],
    manifest: Manifest,
    stats: dict[str, object],
    chunk_rows: list[tuple[int, str, int, int, str]],
) -> str:
    sources = stats["sources"]
    assert isinstance(sources, list)
    lines = [
        f"file: {path.name}",
        f"bytes: {size}",
        f"sha256: {archive_sha}",
        f"type: {manifest.type}",
        f"id: {manifest.id}",
        f"name: {manifest.name}",
        f"revision: {manifest.revision}",
        f"signature: {_signature(small)}",
        f"embedding: {manifest.embedding_id}",
        f"dimensions: {manifest.dimensions}",
        f"metric: {manifest.metric}",
        f"embed: {_model(manifest.embed)}",
        f"chat: {_model(manifest.chat)}",
        f"chunks: {stats['chunks']}",
        f"sources: {len(sources)}",
        f"characters: {stats['characters']}",
        f"graph_nodes: {_count(stats['graph_nodes'])}",
        f"graph_edges: {_count(stats['graph_edges'])}",
        f"chunk_size: {manifest.chunk_size}",
        f"top_k: {manifest.retrieve_top_k}",
        f"knowledge: {_grant(manifest.knowledge)}",
        f"embed_license: {_grant(manifest.embed_license)}",
    ]
    if manifest.chat_license is not None:
        lines.append(f"chat_license: {_grant(manifest.chat_license)}")
    lines.append(f"builder: {manifest.builder} {manifest.builder_version}")
    lines.append(f"chunker: {manifest.chunker}")
    if manifest.recommended_llm:
        lines.append(f"recommended_llm: {manifest.recommended_llm}")
    for name in sorted(sizes):
        lines.append(f"member: {name} {sizes[name][0]}")
    for source, chunks, characters in sources:
        lines.append(f"source: {source} chunks={chunks} characters={characters}")
    report = "\n".join(lines)
    if not chunk_rows:
        return report
    blocks = [report]
    for chunk_id, source, start, end, text in chunk_rows:
        blocks.append(f"chunk: {chunk_id} source={source} start={start} end={end}\n{text}\nendchunk: {chunk_id}")
    return "\n".join(blocks)


def _signature(small: dict[str, bytes]) -> str:
    raw = small.get(SIGNATURE)
    if raw is None:
        return "unsigned"
    verify_signature(small[CHECKSUMS], raw, config_root=Path("/"), require_trusted=False)
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TomeError("signature.json is not UTF-8 JSON") from exc
    return f"ed25519 {body['signer']}"


def _model(value: str | ModelRef | None) -> str:
    if value is None:
        return "none"
    if isinstance(value, str):
        return value
    return f"reference {value.filename} {value.sha256}"


def _grant(grant: LicenseGrant) -> str:
    commercial = str(grant.commercial).lower()
    redistribute = str(grant.redistribute).lower()
    attribution = str(grant.attribution).lower()
    return f"{grant.name} commercial={commercial} redistribute={redistribute} attribution={attribution}"


def _count(value: object) -> str:
    if value is None:
        return "absent"
    return str(value)
