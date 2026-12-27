from __future__ import annotations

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
from tomefile.errors import tome_error
from tomefile.hashing import sha256_file
from tomefile.manifest import SHA_RE, LicenseGrant, Manifest, ModelRef, default_signer, parse_manifest
from tomefile.models import cache_model_file, cached_model, remembered_name
from tomefile.signing import sign_checksums, verify_signature


def pack_tome(
    source: Path,
    output: Path,
    *,
    llm: str | None,
    chat_license: str | None,
    cache_root: Path,
    config_root: Path,
    chat_commercial: bool = False,
    embed: bool = False,
    redistributable: bool = False,
    reranker: str | None = None,
    rerank_id: str | None = None,
    rerank_license: str | None = None,
    embed_reranker: bool = False,
    rerank_candidates: int | None = None,
    sign_key: Path | None = None,
    signer: str | None = None,
    key: bytes | None = None,
) -> None:
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "pack the .tome",
            "output must end in .tome",
            "--output pointing at a .tome file",
            "pack writes one archive, not another extension",
        )
    if llm is None and reranker is None:
        raise tome_error(
            "pack the .tome",
            "pack needs --llm or --reranker",
            "--llm and/or --reranker pointing at a GGUF or sha256:<hex>",
            "pack adds a chat model or a reranker to an existing file",
        )
    if llm is not None and not chat_license:
        raise tome_error(
            "pack the .tome",
            "--chat-license must not be empty",
            "--chat-license naming the chat model license",
            "the manifest records the chat model license",
        )
    if reranker is not None and (not rerank_id or not rerank_license):
        raise tome_error(
            "pack the .tome",
            "--rerank-id and --rerank-license are required with --reranker",
            "--rerank-id and --rerank-license for the reranker being packed",
            "serve later checks which reranker the file expects",
        )
    if embed and not redistributable:
        raise tome_error(
            "pack the .tome",
            "--embed requires --redistributable",
            "both --embed and --redistributable when packing chat weights into the file",
            "embedding model bytes is allowed only when the license grant says they may be redistributed",
        )
    if embed_reranker and reranker is None:
        raise tome_error(
            "pack the .tome",
            "--embed-reranker requires --reranker",
            "--reranker together with --embed-reranker",
            "there is no reranker file to copy into the archive",
        )
    if rerank_candidates is not None and rerank_candidates < 1:
        raise tome_error(
            "pack the .tome",
            "--rerank-candidates must be an integer >= 1",
            "--rerank-candidates 1 or higher",
            "the reranker first scores this many vector hits",
        )
    _, hashes, members = scan_archive(source)
    if CHECKSUMS not in members:
        raise tome_error(
            "pack the .tome",
            "checksums.sha256 is missing",
            "a checksums.sha256 member that lists every other member",
            "without checksums the file cannot be checked for damage",
        )
    checksums = verify_hashes(members[CHECKSUMS], hashes)
    if SIGNATURE in members:
        for warning in verify_signature(
            checksums,
            members[SIGNATURE],
            config_root=config_root,
            require_trusted=False,
        ):
            from tomefile.term import warn

            warn(warning)
        if sign_key is None:
            from tomefile.term import warn

            warn("dropped the input signature")
    manifest = parse_manifest(members["manifest.json"])
    if source.suffix.lower() != ".tome":
        raise tome_error(
            "pack the .tome",
            "pack requires a .tome",
            "an existing .tome from tomefile build",
            "pack adds models to a knowledge archive",
        )
    from tomefile.crypto import lock_database, unlock_database

    database = unlock_database(members, key, encrypted=manifest.encrypted)

    chat = manifest.chat
    chat_grant = manifest.chat_license
    chat_payload: MemberData | None = None
    if llm is not None:
        digest, filename, cached_chat = _resolve_model(llm, cache_root, "--llm")
        chat = "models/chat.gguf" if embed else ModelRef(digest, filename)
        chat_grant = LicenseGrant(chat_license or "", chat_commercial, redistributable, True)
        chat_payload = cached_chat if embed else None
    elif isinstance(chat, str) and chat in hashes:
        chat_payload = CopiedMember(source, chat)

    rerank = manifest.rerank
    rerank_grant = manifest.rerank_license
    packed_rerank_id = manifest.rerank_id
    packed_rerank_sha = manifest.rerank_sha256
    rerank_payload: MemberData | None = None
    candidates = manifest.retrieve_candidates if rerank_candidates is None else rerank_candidates
    if reranker is not None:
        digest, filename, cached_rerank = _resolve_model(reranker, cache_root, "--reranker")
        rerank = "models/rerank.gguf" if embed_reranker else ModelRef(digest, filename)
        rerank_grant = LicenseGrant(rerank_license or "", True, True, True)
        packed_rerank_id = rerank_id or ""
        packed_rerank_sha = digest
        rerank_payload = cached_rerank if embed_reranker else None
    elif isinstance(rerank, str) and rerank in hashes:
        rerank_payload = CopiedMember(source, rerank)

    packed = Manifest(
        type="data_tome",
        id=manifest.id,
        revision=manifest.revision,
        name=manifest.name,
        embed=manifest.embed,
        chat=chat,
        rerank=rerank,
        embedding_id=manifest.embedding_id,
        embedding_sha256=manifest.embedding_sha256,
        dimensions=manifest.dimensions,
        recommended_llm=manifest.recommended_llm,
        builder=manifest.builder,
        builder_version=manifest.builder_version,
        chunker=manifest.chunker,
        knowledge=manifest.knowledge,
        embed_license=manifest.embed_license,
        chat_license=chat_grant,
        rerank_license=rerank_grant,
        rerank_id=packed_rerank_id,
        rerank_sha256=packed_rerank_sha,
        chunk_size=manifest.chunk_size,
        chunk_overlap=manifest.chunk_overlap,
        retrieve_top_k=manifest.retrieve_top_k,
        retrieve_candidates=candidates,
        system_prompt=manifest.system_prompt,
        query_prefix=manifest.query_prefix,
        passage_prefix=manifest.passage_prefix,
        metric=manifest.metric,
        encrypted=manifest.encrypted,
    )
    outgoing: dict[str, MemberData] = {
        "manifest.json": packed.dumps(),
        "knowledge/vectors.db": database,
    }
    if isinstance(manifest.embed, str):
        if manifest.embed not in hashes:
            raise tome_error(
                "pack the .tome",
                f"{manifest.embed} is missing",
                "the source archive to contain the embedded embedding model",
                "pack keeps the embedder that built the file",
            )
        outgoing[manifest.embed] = CopiedMember(source, manifest.embed)
    if isinstance(chat, str):
        if chat_payload is None:
            raise tome_error(
            "pack the .tome",
            f"{chat} is missing",
            "the source archive to contain the embedded chat model",
            "the packed file cannot keep a chat path that is not in the ZIP",
        )
        outgoing[chat] = chat_payload
    if isinstance(rerank, str):
        if rerank_payload is None:
            raise tome_error(
            "pack the .tome",
            f"{rerank} is missing",
            "the source archive to contain the embedded reranker",
            "the packed file cannot keep a rerank path that is not in the ZIP",
        )
        rerank_digest = sha256_file(rerank_payload) if isinstance(rerank_payload, Path) else hashes.get(rerank, "")
        if packed_rerank_sha and rerank_digest != packed_rerank_sha:
            raise tome_error(
            "pack the .tome",
            "models/rerank.gguf does not match rerank.sha256",
            "the embedded reranker bytes to match the manifest hash",
            "a mismatched reranker would score the wrong model",
        )
        outgoing[rerank] = rerank_payload
    if manifest.encrypted:
        if key is None:
            raise tome_error(
                "pack the .tome",
                "this .tome is encrypted and --key was not given",
                "--key pointing at the company key file",
                "pack must rewrite the locked knowledge with the same key",
            )
        outgoing = lock_database(outgoing, key)  # type: ignore[assignment]
        outgoing["manifest.json"] = packed.dumps()
    document = checksum_document(outgoing)
    outgoing[CHECKSUMS] = document
    if sign_key is not None:
        outgoing[SIGNATURE] = sign_checksums(document, sign_key, signer or default_signer(manifest.id))
    write_archive(output, outgoing)


def _resolve_model(value: str, cache_root: Path, flag: str) -> tuple[str, str, Path]:
    if value.startswith("sha256:"):
        digest = value.split(":", 1)[1].lower()
        if SHA_RE.fullmatch(digest) is None:
            raise tome_error(
            "pack the .tome",
            f"{flag} sha256 value must be 64 hex characters",
            f"{flag} as a file path or sha256:<64 hex chars>",
            "a hash reference must name one cached model exactly",
        )
        cached = cached_model(cache_root, digest)
        if cached is None:
            raise tome_error(
            "pack the .tome",
            f"{digest} is not in the model cache",
            "that sha256 to already exist under ~/.cache/tomefile/models",
            "a hash reference cannot be packed until the weights are cached",
        )
        return digest, remembered_name(cache_root, digest), cached
    path = Path(value)
    if not path.is_file():
        raise tome_error(
            "pack the .tome",
            f"{value} is not a file or sha256:<hex>",
            "a readable GGUF path or sha256:<hex> of a cached model",
            "pack needs the model bytes or a cache hit",
        )
    digest, cached = cache_model_file(path, cache_root)
    return digest, path.name, cached
