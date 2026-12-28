from __future__ import annotations

import tempfile
from pathlib import Path

from tomefile import __version__
from tomefile.archive import (
    CHECKSUMS,
    SIGNATURE,
    CopiedMember,
    MemberData,
    checksum_document,
    scan_archive,
    verify_hashes,
    write_archive,
)
from tomefile.chunking import Chunk
from tomefile.database import create_database, graph_row_count, list_chunk_vectors, list_chunks
from tomefile.errors import tome_error
from tomefile.manifest import Manifest, ModelRef, default_name, default_signer, parse_manifest, require_id
from tomefile.signing import sign_checksums, verify_signature


def merge_tomes(
    left: Path,
    right: Path,
    output: Path,
    *,
    package_id: str,
    name: str | None = None,
    prefix_left: str = "",
    prefix_right: str = "",
    key: bytes | None = None,
    sign_key: Path | None = None,
    signer: str | None = None,
    config_root: Path,
) -> None:
    package_id = require_id(package_id, "id")
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "merge the .tome files",
            "output must end in .tome",
            "--output pointing at a .tome file",
            "merge writes one archive",
        )
    left_members, left_manifest, left_hashes = _open_tome(left, config_root, key)
    right_members, right_manifest, right_hashes = _open_tome(right, config_root, key)
    _require_same_embedder(left_manifest, right_manifest)
    left_rows = _prefixed(_chunks(left_members), prefix_left)
    right_rows = _prefixed(_chunks(right_members), prefix_right)
    _require_unique_sources(left_rows, right_rows)
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    next_id = 1
    for rows, members in ((left_rows, left_members), (right_rows, right_members)):
        stored = _vectors(members)
        for chunk_id, source, start, end, text, added, meta in rows:
            vector = stored.get(chunk_id)
            if vector is None:
                raise tome_error(
                    "merge the .tome files",
                    f"chunk {chunk_id} has no stored embedding",
                    "one vector for every chunk",
                    "merge copies the vectors already in the files",
                )
            if len(vector) != left_manifest.dimensions:
                raise tome_error(
                    "merge the .tome files",
                    "a stored vector has a different size",
                    f"vectors of length {left_manifest.dimensions}",
                    "both files must use the same embedder",
                )
            chunks.append(Chunk(next_id, text, source, start, end, added, meta))
            vectors.append(vector)
            next_id += 1
    chat, chat_license, chat_member = _pick_model(
        "chat",
        left,
        right,
        left_manifest.chat,
        right_manifest.chat,
        left_hashes,
        right_hashes,
        left_manifest.chat_license,
        right_manifest.chat_license,
    )
    rerank, rerank_license, rerank_member = _pick_model(
        "rerank",
        left,
        right,
        left_manifest.rerank,
        right_manifest.rerank,
        left_hashes,
        right_hashes,
        left_manifest.rerank_license,
        right_manifest.rerank_license,
    )
    embed, embed_member = _pick_embed(left, right, left_manifest, right_manifest, left_hashes, right_hashes)
    _warn_kept_left(left_manifest, right_manifest)
    updated = Manifest(
        type="data_tome",
        id=package_id,
        revision=1,
        name=default_name(package_id) if not name else name,
        embed=embed,
        chat=chat,
        rerank=rerank,
        embedding_id=left_manifest.embedding_id,
        embedding_sha256=left_manifest.embedding_sha256,
        dimensions=left_manifest.dimensions,
        recommended_llm=left_manifest.recommended_llm or right_manifest.recommended_llm,
        builder="tomefile",
        builder_version=__version__,
        chunker=left_manifest.chunker,
        knowledge=left_manifest.knowledge,
        embed_license=left_manifest.embed_license,
        chat_license=chat_license,
        rerank_license=rerank_license,
        rerank_id=left_manifest.rerank_id or right_manifest.rerank_id,
        rerank_sha256=left_manifest.rerank_sha256 or right_manifest.rerank_sha256,
        chunk_size=left_manifest.chunk_size,
        chunk_overlap=left_manifest.chunk_overlap,
        retrieve_top_k=left_manifest.retrieve_top_k,
        retrieve_candidates=left_manifest.retrieve_candidates,
        system_prompt=left_manifest.system_prompt,
        query_prefix=left_manifest.query_prefix,
        passage_prefix=left_manifest.passage_prefix,
        metric=left_manifest.metric,
        encrypted=key is not None,
    )
    with tempfile.TemporaryDirectory() as temporary:
        database_path = Path(temporary) / "vectors.db"
        create_database(
            database_path,
            chunks,
            vectors,
            {
                "package_id": package_id,
                "revision": "1",
                "metric": "cosine",
                "embedding_id": updated.embedding_id,
                "embedding_sha256": updated.embedding_sha256,
            },
            dimension=updated.dimensions,
        )
        outgoing: dict[str, MemberData] = {
            "manifest.json": updated.dumps(),
            "knowledge/vectors.db": database_path.read_bytes(),
        }
        if embed_member is not None:
            outgoing["models/embed.gguf"] = embed_member
        if chat_member is not None:
            outgoing["models/chat.gguf"] = chat_member
        if rerank_member is not None:
            outgoing["models/rerank.gguf"] = rerank_member
        if key is not None:
            from tomefile.crypto import lock_database

            outgoing = lock_database(outgoing, key)  # type: ignore[assignment]
            outgoing["manifest.json"] = updated.dumps()
    if SIGNATURE in left_members or SIGNATURE in right_members:
        from tomefile.term import warn

        warn("dropped the input signatures")
    if _had_graph(left_members) or _had_graph(right_members):
        from tomefile.term import warn

        warn("graph tables were cleared because knowledge changed")
    checksums = checksum_document(outgoing)
    outgoing[CHECKSUMS] = checksums
    if sign_key is not None:
        outgoing[SIGNATURE] = sign_checksums(checksums, sign_key, signer or default_signer(package_id))
    write_archive(output, outgoing)


def _open_tome(
    source: Path, config_root: Path, key: bytes | None
) -> tuple[dict[str, MemberData], Manifest, dict[str, str]]:
    if source.suffix.lower() != ".tome":
        raise tome_error(
            "merge the .tome files",
            f"{source} must end in .tome",
            "two existing .tome files",
            "merge reads knowledge from .tome archives",
        )
    _digest, hashes, loaded = scan_archive(source)
    if CHECKSUMS not in loaded:
        raise tome_error(
            "merge the .tome files",
            f"{source} has no checksums.sha256",
            "a checksums.sha256 member that lists every other member",
            "without checksums the file cannot be checked for damage",
        )
    checksums = verify_hashes(loaded[CHECKSUMS], hashes)
    if SIGNATURE in loaded:
        for warning in verify_signature(
            checksums,
            loaded[SIGNATURE],
            config_root=config_root,
            require_trusted=False,
        ):
            from tomefile.term import warn

            warn(warning)
    manifest = parse_manifest(loaded["manifest.json"])
    from tomefile.crypto import unlock_database

    members: dict[str, MemberData] = {
        name: CopiedMember(source, name) for name in hashes if name not in loaded
    }
    members.update(loaded)
    members["knowledge/vectors.db"] = unlock_database(loaded, key, encrypted=manifest.encrypted)
    return members, manifest, hashes


def _require_same_embedder(left: Manifest, right: Manifest) -> None:
    checks = (
        ("embedding sha256", left.embedding_sha256, right.embedding_sha256),
        ("embedding id", left.embedding_id, right.embedding_id),
        ("dimensions", left.dimensions, right.dimensions),
        ("query prefix", left.query_prefix, right.query_prefix),
        ("passage prefix", left.passage_prefix, right.passage_prefix),
        ("metric", left.metric, right.metric),
    )
    for label, first, second in checks:
        if first != second:
            raise tome_error(
                "merge the .tome files",
                f"the files have a different {label}",
                "both files built with the same embedder, prefixes, and metric",
                "vectors from different embedders cannot share one index",
            )


def _chunks(members: dict[str, MemberData]) -> list[tuple[int, str, int, int, str, str, str]]:
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(_database_bytes(members))
        return list_chunks(db_path)


def _vectors(members: dict[str, MemberData]) -> dict[int, list[float]]:
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(_database_bytes(members))
        return list_chunk_vectors(db_path)


def _database_bytes(members: dict[str, MemberData]) -> bytes:
    database = members["knowledge/vectors.db"]
    if not isinstance(database, bytes):
        raise tome_error(
            "merge the .tome files",
            "knowledge/vectors.db is missing",
            "a plaintext knowledge database",
            "merge rewrites the unlocked indexes",
        )
    return database


def _prefixed(
    rows: list[tuple[int, str, int, int, str, str, str]], prefix: str
) -> list[tuple[int, str, int, int, str, str, str]]:
    cleaned = prefix.strip().lstrip("/")
    if cleaned and not cleaned.endswith("/"):
        cleaned += "/"
    if not cleaned:
        return rows
    return [
        (chunk_id, cleaned + source, start, end, text, added, meta)
        for chunk_id, source, start, end, text, added, meta in rows
    ]


def _require_unique_sources(
    left: list[tuple[int, str, int, int, str, str, str]],
    right: list[tuple[int, str, int, int, str, str, str]],
) -> None:
    left_sources = {row[1] for row in left}
    right_sources = {row[1] for row in right}
    clash = sorted(left_sources & right_sources)
    if clash:
        raise tome_error(
            "merge the .tome files",
            "both files contain " + ", ".join(clash),
            "unique source paths, or --prefix-left / --prefix-right",
            "inspect and citations use the source path as the document name",
        )


def _model_digest(value: str | ModelRef | None, hashes: dict[str, str]) -> str | None:
    if value is None:
        return None
    if isinstance(value, ModelRef):
        return value.sha256
    return hashes.get(value)


def _pick_embed(
    left: Path,
    right: Path,
    left_manifest: Manifest,
    right_manifest: Manifest,
    left_hashes: dict[str, str],
    right_hashes: dict[str, str],
) -> tuple[str | ModelRef, CopiedMember | None]:
    if isinstance(left_manifest.embed, str) and left_manifest.embed in left_hashes:
        return "models/embed.gguf", CopiedMember(left, left_manifest.embed)
    if isinstance(right_manifest.embed, str) and right_manifest.embed in right_hashes:
        return "models/embed.gguf", CopiedMember(right, right_manifest.embed)
    if isinstance(left_manifest.embed, ModelRef):
        return left_manifest.embed, None
    if isinstance(right_manifest.embed, ModelRef):
        return right_manifest.embed, None
    raise tome_error(
        "merge the .tome files",
        "neither file names an embedder",
        "models.embed in both manifests",
        "serve needs the embedder identity",
    )


def _pick_model(
    kind: str,
    left: Path,
    right: Path,
    left_value: str | ModelRef | None,
    right_value: str | ModelRef | None,
    left_hashes: dict[str, str],
    right_hashes: dict[str, str],
    left_license: object,
    right_license: object,
) -> tuple[str | ModelRef | None, object, CopiedMember | None]:
    left_digest = _model_digest(left_value, left_hashes)
    right_digest = _model_digest(right_value, right_hashes)
    if left_digest and right_digest and left_digest != right_digest:
        raise tome_error(
            "merge the .tome files",
            f"the files have different {kind} models",
            f"the same {kind} model, or a {kind} model in only one file",
            "serve can load only one chat model and one reranker",
        )
    packed_name = f"models/{kind}.gguf"
    if isinstance(left_value, str) and left_value in left_hashes:
        return packed_name, left_license, CopiedMember(left, left_value)
    if isinstance(right_value, str) and right_value in right_hashes:
        return packed_name, right_license if left_value is None else left_license, CopiedMember(right, right_value)
    if left_value is not None:
        return left_value, left_license, None
    if right_value is not None:
        return right_value, right_license, None
    return None, None, None


def _warn_kept_left(left: Manifest, right: Manifest) -> None:
    from tomefile.term import warn

    if left.system_prompt != right.system_prompt:
        warn("system prompts differ; keeping the prompt from the first file")
    if left.retrieve_top_k != right.retrieve_top_k:
        warn("top_k differs; keeping top_k from the first file")
    if left.knowledge.name != right.knowledge.name:
        warn("knowledge licenses differ; keeping the license from the first file")


def _had_graph(members: dict[str, MemberData]) -> bool:
    database = members.get("knowledge/vectors.db")
    if not isinstance(database, bytes):
        return False
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(database)
        return graph_row_count(db_path) > 0
