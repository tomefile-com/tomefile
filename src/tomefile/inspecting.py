from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from tomefile.archive import CHECKSUMS, EXCLUDED, SIGNATURE, _safe_name, parse_checksums
from tomefile.database import database_stats, list_chunks
from tomefile.errors import tome_error
from tomefile.hashing import sha256_file
from tomefile.manifest import LicenseGrant, Manifest, ModelRef, parse_manifest
from tomefile.signing import verify_signature

DATABASE = "knowledge/vectors.db"
LOCKED = "knowledge/vectors.db.enc"
LOADED = {CHECKSUMS, SIGNATURE, "manifest.json", DATABASE, LOCKED}


def inspect_archive(path: Path, *, chunks: bool = False, key: bytes | None = None, styled: bool = False) -> str:
    opened = _inspect_open(path, key=key, chunks=chunks)
    if opened["locked"]:
        report = _locked_report(
            path,
            int(opened["bytes"]),
            str(opened["sha256"]),
            opened["sizes"],
            opened["small"],
            opened["manifest"],
        )
        return _style_report(report) if styled else report
    report = _report(
        path,
        int(opened["bytes"]),
        str(opened["sha256"]),
        opened["sizes"],
        opened["small"],
        opened["manifest"],
        opened["stats"],
        opened["chunk_rows"],
    )
    return _style_report(report) if styled else report


def inspect_archive_data(path: Path, *, chunks: bool = True, key: bytes | None = None) -> dict[str, object]:
    opened = _inspect_open(path, key=key, chunks=chunks)
    manifest = opened["manifest"]
    assert isinstance(manifest, Manifest)
    sizes = opened["sizes"]
    assert isinstance(sizes, dict)
    body: dict[str, object] = {
        "file": path.name,
        "path": str(path),
        "bytes": opened["bytes"],
        "sha256": opened["sha256"],
        "type": manifest.type,
        "id": manifest.id,
        "name": manifest.name,
        "revision": manifest.revision,
        "signature": _signature(opened["small"]),
        "encryption": "aes-256-gcm" if manifest.encrypted else "none",
        "locked": opened["locked"],
        "embedding": manifest.embedding_id,
        "dimensions": manifest.dimensions,
        "embed": _model(manifest.embed),
        "chat": _model(manifest.chat),
        "rerank": _model(manifest.rerank),
        "members": [{"name": name, "bytes": sizes[name][0]} for name in sorted(sizes)],
    }
    if opened["locked"]:
        return body
    stats = opened["stats"]
    assert isinstance(stats, dict)
    sources = stats["sources"]
    assert isinstance(sources, list)
    body.update(
        {
            "metric": manifest.metric,
            "query_prefix": manifest.query_prefix,
            "passage_prefix": manifest.passage_prefix,
            "chunks": stats["chunks"],
            "sources_count": len(sources),
            "characters": stats["characters"],
            "graph_nodes": stats["graph_nodes"],
            "graph_edges": stats["graph_edges"],
            "keyword_index": stats["keyword_index"],
            "chunk_size": manifest.chunk_size,
            "chunk_overlap": manifest.chunk_overlap,
            "top_k": manifest.retrieve_top_k,
            "rerank_candidates": manifest.retrieve_candidates,
            "rerank_id": manifest.rerank_id,
            "knowledge": _grant(manifest.knowledge),
            "embed_license": _grant(manifest.embed_license),
            "builder": f"{manifest.builder} {manifest.builder_version}",
            "chunker": manifest.chunker,
            "recommended_llm": manifest.recommended_llm,
            "system_prompt": manifest.system_prompt,
            "sources": [
                {"source": source, "chunks": count, "characters": characters}
                for source, count, characters in sources
            ],
            "chunk_rows": [
                {
                    "id": chunk_id,
                    "source": source,
                    "start": start,
                    "end": end,
                    "text": text,
                    "added": added,
                    "meta": meta,
                }
                for chunk_id, source, start, end, text, added, meta in opened["chunk_rows"]
            ],
        }
    )
    if manifest.chat_license is not None:
        body["chat_license"] = _grant(manifest.chat_license)
    if manifest.rerank_license is not None:
        body["rerank_license"] = _grant(manifest.rerank_license)
    return body


def _inspect_open(path: Path, *, key: bytes | None, chunks: bool) -> dict[str, object]:
    archive_sha = sha256_file(path)
    size = path.stat().st_size
    sizes, small = _read_archive(path)
    if CHECKSUMS not in small:
        raise tome_error(
            "inspect the .tome",
            "checksums.sha256 is missing",
            "a checksums.sha256 member that lists every other member",
            "without checksums the file cannot be checked for damage",
        )
    listed = parse_checksums(small[CHECKSUMS])
    hashed = {name: digest for name, (_size, digest) in sizes.items() if name not in EXCLUDED}
    if set(listed) != set(hashed):
        raise tome_error(
            "inspect the .tome",
            "checksums.sha256 does not match the archive members",
            "checksums.sha256 to list exactly the members in the ZIP",
            "a missing or extra member means the file was changed after it was written",
        )
    for name, digest in listed.items():
        if hashed[name] != digest:
            raise tome_error(
                "inspect the .tome",
                f"checksum mismatch for {name}",
                f"{name} to match the sha256 recorded in checksums.sha256",
                "the member bytes changed after the archive was written",
            )
    if "manifest.json" not in small:
        raise tome_error(
            "inspect the .tome",
            "manifest.json is missing",
            "a .tome with manifest.json",
            "inspect reports the manifest",
        )
    manifest = parse_manifest(small["manifest.json"])
    opened: dict[str, object] = {
        "bytes": size,
        "sha256": archive_sha,
        "sizes": sizes,
        "small": small,
        "manifest": manifest,
        "locked": False,
        "stats": {},
        "chunk_rows": [],
    }
    if manifest.encrypted and key is None:
        opened["locked"] = True
        return opened
    from tomefile.crypto import unlock_database

    database = unlock_database(small, key, encrypted=manifest.encrypted)
    stats, chunk_rows = _stats(database, chunks=chunks)
    opened["stats"] = stats
    opened["chunk_rows"] = chunk_rows
    return opened


def _read_archive(path: Path) -> tuple[dict[str, tuple[int, str]], dict[str, bytes]]:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise tome_error(
            f"inspect {path}",
            f"{path} is not a ZIP archive",
            "a .tome file written by tomefile build or pack",
            "the path is not a readable ZIP",
        ) from exc
    sizes: dict[str, tuple[int, str]] = {}
    small: dict[str, bytes] = {}
    try:
        with archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                raise tome_error(
                f"inspect {path}",
                f"{path} is empty",
                "a .tome with manifest.json, checksums.sha256, and knowledge/vectors.db",
                "an empty archive has nothing to inspect",
            )
            for info in infos:
                name = info.filename
                if info.compress_type != zipfile.ZIP_STORED:
                    raise tome_error(
                    f"inspect {path}",
                    f"{name} is compressed; members must use store method",
                    "every ZIP member stored without compression",
                    "tomefile archives are store-only so hashes stay stable",
                )
                if not _safe_name(name):
                    raise tome_error(
                    f"inspect {path}",
                    f"unsafe member {name}",
                    "relative member paths without '..' or absolute names",
                    "unsafe paths could write outside the archive",
                )
                if name in sizes:
                    raise tome_error(
                    f"inspect {path}",
                    f"duplicate member {name}",
                    "each member name to appear once",
                    "two copies of the same name make the archive ambiguous",
                )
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
    except zipfile.BadZipFile as exc:
        raise tome_error(
            f"inspect {path}",
            f"{path} is damaged: {exc}",
            "an intact .tome whose members can be read",
            "a ZIP CRC or member read failed, so the file is not safe to use",
        ) from exc
    return sizes, small


def _locked_report(
    path: Path,
    size: int,
    archive_sha: str,
    sizes: dict[str, tuple[int, str]],
    small: dict[str, bytes],
    manifest: Manifest,
) -> str:
    lines = [
        f"file: {path.name}",
        f"bytes: {size}",
        f"sha256: {archive_sha}",
        f"type: {manifest.type}",
        f"id: {manifest.id}",
        f"name: {manifest.name}",
        f"revision: {manifest.revision}",
        f"signature: {_signature(small)}",
        "encryption: aes-256-gcm",
        "knowledge: locked",
        f"embedding: {manifest.embedding_id}",
        f"dimensions: {manifest.dimensions}",
    ]
    for name in sorted(sizes):
        lines.append(f"member: {name} {sizes[name][0]}")
    return "\n".join(lines)


def _stats(
    database: bytes, *, chunks: bool
) -> tuple[dict[str, object], list[tuple[int, str, int, int, str, str, str]]]:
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
        f"encryption: {'aes-256-gcm' if manifest.encrypted else 'none'}",
        f"embedding: {manifest.embedding_id}",
        f"dimensions: {manifest.dimensions}",
        f"metric: {manifest.metric}",
        f"query_prefix: {manifest.query_prefix}",
        f"passage_prefix: {manifest.passage_prefix}",
        f"embed: {_model(manifest.embed)}",
        f"chat: {_model(manifest.chat)}",
        f"rerank: {_model(manifest.rerank)}",
        f"chunks: {stats['chunks']}",
        f"sources: {len(sources)}",
        f"characters: {stats['characters']}",
        f"graph_nodes: {_count(stats['graph_nodes'])}",
        f"graph_edges: {_count(stats['graph_edges'])}",
        f"keyword_index: {'yes' if stats['keyword_index'] else 'no'}",
        f"chunk_size: {manifest.chunk_size}",
        f"chunk_overlap: {manifest.chunk_overlap}",
        f"top_k: {manifest.retrieve_top_k}",
        f"rerank_candidates: {manifest.retrieve_candidates}",
        f"knowledge: {_grant(manifest.knowledge)}",
        f"embed_license: {_grant(manifest.embed_license)}",
    ]
    if manifest.chat_license is not None:
        lines.append(f"chat_license: {_grant(manifest.chat_license)}")
    if manifest.rerank_license is not None:
        lines.append(f"rerank_license: {_grant(manifest.rerank_license)}")
    if manifest.rerank_id:
        lines.append(f"rerank_id: {manifest.rerank_id}")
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
    for chunk_id, source, start, end, text, added, meta in chunk_rows:
        stamp = f" added={added}" if added else ""
        extra = f" meta={meta}" if meta else ""
        blocks.append(
            f"chunk: {chunk_id} source={source} start={start} end={end}{stamp}{extra}\n{text}\nendchunk: {chunk_id}"
        )
    return "\n".join(blocks)


def _style_report(report: str) -> str:
    from tomefile.term import BOLD, CYAN, DIM, YELLOW, field, paint

    lines = report.splitlines()
    styled: list[str] = []
    header: dict[str, str] = {}
    rows: list[tuple[str, str]] = []
    extras: list[str] = []
    in_chunk = False
    for line in lines:
        if line.startswith("chunk:") or in_chunk:
            extras.append(line)
            in_chunk = not line.startswith("endchunk:")
            continue
        if ": " in line or line.endswith(":"):
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if key in {"file", "revision", "signature", "encryption"}:
                header[key] = value
            rows.append((key, value))
            continue
        extras.append(line)
    name = header.get("file", "tome")
    revision = header.get("revision", "?")
    signature = header.get("signature", "unsigned")
    encryption = header.get("encryption", "none")
    sign_tone = YELLOW if signature == "unsigned" else CYAN
    enc_label = "encrypted" if encryption != "none" else "plain"
    enc_tone = CYAN if encryption != "none" else DIM
    styled.append(
        f"{paint(name, BOLD)}  rev {revision}  {paint(signature, sign_tone)}  {paint(enc_label, enc_tone)}"
    )
    styled.append("")
    styled.extend(field(key, value, width=16) for key, value in rows)
    if extras:
        styled.append("")
        styled.extend(extras)
    return "\n".join(styled)


def _signature(small: dict[str, bytes]) -> str:
    raw = small.get(SIGNATURE)
    if raw is None:
        return "unsigned"
    verify_signature(small[CHECKSUMS], raw, config_root=Path("/"), require_trusted=False)
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise tome_error(
            "inspect the .tome",
            "signature.json is not UTF-8 JSON",
            "a UTF-8 JSON signature object",
            "inspect cannot name the signer from a broken signature file",
        ) from exc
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
