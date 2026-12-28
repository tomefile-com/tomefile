from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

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
from tomefile.chunking import Chunk, Document, archive_day, chunk_documents, discover_documents
from tomefile.metadata import split_document
from tomefile.database import create_database, graph_row_count, list_chunk_vectors, list_chunks
from tomefile.errors import tome_error
from tomefile.manifest import Manifest, default_signer, parse_manifest
from tomefile.signing import sign_checksums, verify_signature


def add_knowledge(
    source: Path,
    knowledge: Path,
    output: Path,
    *,
    embed: Callable[[str], list[float]],
    sign_key: Path | None = None,
    signer: str | None = None,
    config_root: Path,
    key: bytes | None = None,
    trace: bool = False,
    batch_size: int = 0,
) -> int:
    members, manifest = _open_tome(source, config_root, key)
    incoming = _read_knowledge(knowledge)
    if not incoming:
        raise tome_error(
            "add knowledge",
            f"{knowledge} has no .txt or .md text",
            "a UTF-8 .txt or .md file, or a directory that contains such files",
            "only those files can be indexed",
        )
    kept = [row for row in _rows(members) if row[1] not in {item.source for item in incoming}]
    return _rewrite(
        members,
        manifest,
        kept,
        incoming,
        output,
        embed=embed,
        sign_key=sign_key,
        signer=signer,
        task="add knowledge",
        key=key,
        trace=trace,
        batch_size=batch_size,
    )


def remove_knowledge(
    source: Path,
    document: str,
    output: Path,
    *,
    sign_key: Path | None = None,
    signer: str | None = None,
    config_root: Path,
    key: bytes | None = None,
    trace: bool = False,
) -> int:
    members, manifest = _open_tome(source, config_root, key)
    rows = _rows(members)
    kept = [row for row in rows if row[1] != document]
    if len(kept) == len(rows):
        raise tome_error(
            "remove knowledge",
            f"{document} is not in the file",
            "a source path shown by tomefile inspect",
            "remove deletes one indexed document by that path",
        )
    return _rewrite(
        members,
        manifest,
        kept,
        [],
        output,
        embed=None,
        sign_key=sign_key,
        signer=signer,
        task="remove knowledge",
        key=key,
        trace=trace,
        batch_size=0,
    )


def _open_tome(source: Path, config_root: Path, key: bytes | None) -> tuple[dict[str, MemberData], Manifest]:
    if source.suffix.lower() != ".tome":
        raise tome_error(
            "change knowledge",
            "file must end in .tome",
            "an existing .tome",
            "knowledge is stored inside the archive",
        )
    _digest, hashes, loaded = scan_archive(source)
    if CHECKSUMS not in loaded:
        raise tome_error(
            "change knowledge",
            "checksums.sha256 is missing",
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
    return members, manifest


def _read_knowledge(path: Path) -> list[Document]:
    if path.is_file():
        if path.suffix.lower() not in {".txt", ".md"}:
            raise tome_error(
                "add knowledge",
                f"{path} is not a .txt or .md file",
                "a UTF-8 .txt or .md file",
                "other file types are not indexed",
            )
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise tome_error(
                "add knowledge",
                f"{path.name} is not valid UTF-8",
                "a UTF-8 text file",
                "the index stores decoded text",
            ) from exc
        body, meta = split_document(path, text, task="add knowledge")
        return [Document(path.name, body, meta)]
    if path.is_dir():
        return discover_documents(path)
    raise tome_error(
        "add knowledge",
        f"{path} does not exist",
        "an existing file or directory",
        "there is nothing to add",
    )


def _database_bytes(members: dict[str, MemberData]) -> bytes:
    database = members["knowledge/vectors.db"]
    if not isinstance(database, bytes):
        raise tome_error(
            "change knowledge",
            "knowledge/vectors.db is missing",
            "a plaintext knowledge database",
            "add and remove rewrite the unlocked index",
        )
    return database


def _rows(members: dict[str, MemberData]) -> list[tuple[int, str, int, int, str, str, str]]:
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(_database_bytes(members))
        return list_chunks(db_path)


def _vectors(members: dict[str, MemberData]) -> dict[int, list[float]]:
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(_database_bytes(members))
        return list_chunk_vectors(db_path)


def _had_graph_rows(members: dict[str, MemberData]) -> bool:
    database = members["knowledge/vectors.db"]
    if not isinstance(database, bytes):
        return False
    with tempfile.TemporaryDirectory() as temporary:
        db_path = Path(temporary) / "vectors.db"
        db_path.write_bytes(database)
        return graph_row_count(db_path) > 0


def _rewrite(
    members: dict[str, MemberData],
    manifest: Manifest,
    kept: list[tuple[int, str, int, int, str, str]],
    incoming: list[Document],
    output: Path,
    *,
    embed: Callable[[str], list[float]] | None,
    sign_key: Path | None,
    signer: str | None,
    task: str,
    key: bytes | None,
    trace: bool = False,
    batch_size: int = 0,
) -> int:
    if output.suffix.lower() != ".tome":
        raise tome_error(
            task,
            "output must end in .tome",
            "--output pointing at a .tome file",
            "knowledge changes write one archive",
        )
    stored = _vectors(members)
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    next_id = 1
    for chunk_id, source, start, end, text, added, meta in kept:
        vector = stored.get(chunk_id)
        if vector is None:
            raise tome_error(
                task,
                f"chunk {chunk_id} has no stored embedding",
                "one vector for every kept chunk",
                "unchanged chunks keep the vectors already in the file",
            )
        chunks.append(Chunk(next_id, text, source, start, end, added, meta))
        vectors.append(vector)
        next_id += 1
    new_chunks = chunk_documents(
        incoming,
        manifest.chunk_size,
        manifest.chunk_overlap,
        added=archive_day(),
    )
    revision = manifest.revision + 1
    if trace:
        from tomefile.debug import indexed_chunks, knowledge_change

        knowledge_change(task.split()[0], kept=len(kept), incoming=len(new_chunks), revision=revision)
        indexed_chunks(chunks + [
            Chunk(next_id + offset, chunk.text, chunk.source, chunk.start, chunk.end)
            for offset, chunk in enumerate(new_chunks)
        ])
    if new_chunks:
        if embed is None:
            raise tome_error(
                task,
                "new chunks need an embedder",
                "the embedding worker from the .tome",
                "added documents cannot be indexed without vectors",
            )
        from tomefile.embedding import embed_texts

        new_vectors = embed_texts(
            embed,
            [manifest.passage_prefix + chunk.text for chunk in new_chunks],
            batch_size=batch_size,
            task=task,
        )
        for chunk, vector in zip(new_chunks, new_vectors):
            chunks.append(Chunk(next_id, chunk.text, chunk.source, chunk.start, chunk.end, chunk.added, chunk.meta))
            vectors.append(vector)
            next_id += 1
    updated = Manifest(
        type="data_tome",
        id=manifest.id,
        revision=revision,
        name=manifest.name,
        embed=manifest.embed,
        chat=manifest.chat,
        rerank=manifest.rerank,
        embedding_id=manifest.embedding_id,
        embedding_sha256=manifest.embedding_sha256,
        dimensions=manifest.dimensions,
        recommended_llm=manifest.recommended_llm,
        builder=manifest.builder,
        builder_version=manifest.builder_version,
        chunker=manifest.chunker,
        knowledge=manifest.knowledge,
        embed_license=manifest.embed_license,
        chat_license=manifest.chat_license,
        rerank_license=manifest.rerank_license,
        rerank_id=manifest.rerank_id,
        rerank_sha256=manifest.rerank_sha256,
        chunk_size=manifest.chunk_size,
        chunk_overlap=manifest.chunk_overlap,
        retrieve_top_k=manifest.retrieve_top_k,
        retrieve_candidates=manifest.retrieve_candidates,
        system_prompt=manifest.system_prompt,
        query_prefix=manifest.query_prefix,
        passage_prefix=manifest.passage_prefix,
        metric=manifest.metric,
        encrypted=manifest.encrypted,
    )
    if vectors and len(vectors[0]) != manifest.dimensions:
        raise tome_error(
            task,
            "the embedder returned a different vector size",
            f"vectors of length {manifest.dimensions}",
            "the file is bound to the embedder that built it",
        )
    with tempfile.TemporaryDirectory() as temporary:
        database_path = Path(temporary) / "vectors.db"
        create_database(
            database_path,
            chunks,
            vectors,
            {
                "package_id": manifest.id,
                "revision": str(revision),
                "metric": "cosine",
                "embedding_id": manifest.embedding_id,
                "embedding_sha256": manifest.embedding_sha256,
            },
            dimension=manifest.dimensions,
        )
        outgoing: dict[str, MemberData] = {
            name: data
            for name, data in members.items()
            if name not in {CHECKSUMS, SIGNATURE, "manifest.json", "knowledge/vectors.db", "knowledge/vectors.db.enc"}
        }
        outgoing["manifest.json"] = updated.dumps()
        outgoing["knowledge/vectors.db"] = database_path.read_bytes()
        if manifest.encrypted:
            from tomefile.crypto import lock_database

            if key is None:
                raise tome_error(
                    task,
                    "this .tome is encrypted and --key was not given",
                    "--key pointing at the company key file",
                    "the rewritten knowledge must be locked with the same key",
                )
            outgoing = lock_database(outgoing, key)  # type: ignore[assignment]
            outgoing["manifest.json"] = updated.dumps()
    if SIGNATURE in members and sign_key is None:
        from tomefile.term import warn

        warn("dropped the input signature")
    if _had_graph_rows(members):
        from tomefile.term import warn

        warn("graph tables were cleared because knowledge changed")
    checksums = checksum_document(outgoing)
    outgoing[CHECKSUMS] = checksums
    if sign_key is not None:
        outgoing[SIGNATURE] = sign_checksums(checksums, sign_key, signer or default_signer(manifest.id))
    write_archive(output, outgoing)
    return revision


