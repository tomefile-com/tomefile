from __future__ import annotations

import sys
from pathlib import Path

from tomefile.archive import CHECKSUMS, SIGNATURE, checksum_document, read_archive, verify_checksums, write_archive
from tomefile.errors import TomeError
from tomefile.manifest import SHA_RE, LicenseGrant, Manifest, ModelRef, default_signer, parse_manifest
from tomefile.models import cache_model_file, cached_model, remembered_name
from tomefile.signing import sign_checksums, verify_signature


def pack_tome(
    source: Path,
    output: Path,
    *,
    llm: str,
    chat_license: str,
    cache_root: Path,
    config_root: Path,
    chat_commercial: bool = False,
    embed: bool = False,
    redistributable: bool = False,
    sign_key: Path | None = None,
    signer: str | None = None,
) -> None:
    if output.suffix.lower() != ".tbox":
        raise TomeError("output must end in .tbox")
    if not chat_license:
        raise TomeError("--chat-license must not be empty")
    if embed and not redistributable:
        raise TomeError("--embed requires --redistributable")
    _, members = read_archive(source)
    checksums = verify_checksums(members)
    if SIGNATURE in members:
        for warning in verify_signature(
            checksums,
            members[SIGNATURE],
            config_root=config_root,
            require_trusted=False,
        ):
            print(f"warning: {warning}", file=sys.stderr)
        if sign_key is None:
            print("warning: dropped the input signature", file=sys.stderr)
    manifest = parse_manifest(members["manifest.json"])
    if manifest.type != "data_tome" or source.suffix.lower() != ".tome":
        raise TomeError("pack requires a .tome")
    digest, filename, cached_chat = _resolve_llm(llm, cache_root)
    chat_bytes = cached_chat.read_bytes() if embed else None
    packed = Manifest(
        type="tomebox",
        id=manifest.id,
        revision=manifest.revision,
        name=manifest.name,
        embed=manifest.embed,
        chat="models/chat.gguf" if embed else ModelRef(digest, filename),
        embedding_id=manifest.embedding_id,
        embedding_sha256=manifest.embedding_sha256,
        dimensions=manifest.dimensions,
        recommended_llm=manifest.recommended_llm,
        builder=manifest.builder,
        builder_version=manifest.builder_version,
        chunker=manifest.chunker,
        knowledge=manifest.knowledge,
        embed_license=manifest.embed_license,
        chat_license=LicenseGrant(chat_license, chat_commercial, redistributable, True),
        chunk_size=manifest.chunk_size,
        retrieve_top_k=manifest.retrieve_top_k,
        system_prompt=manifest.system_prompt,
        metric=manifest.metric,
    )
    outgoing: dict[str, bytes] = {
        "manifest.json": packed.dumps(),
        "knowledge/vectors.db": members["knowledge/vectors.db"],
    }
    if isinstance(manifest.embed, str):
        outgoing[manifest.embed] = members[manifest.embed]
    if chat_bytes is not None:
        outgoing["models/chat.gguf"] = chat_bytes
    document = checksum_document(outgoing)
    outgoing[CHECKSUMS] = document
    if sign_key is not None:
        outgoing[SIGNATURE] = sign_checksums(document, sign_key, signer or default_signer(manifest.id))
    write_archive(output, outgoing)


def _resolve_llm(llm: str, cache_root: Path) -> tuple[str, str, Path]:
    if llm.startswith("sha256:"):
        digest = llm.split(":", 1)[1].lower()
        if SHA_RE.fullmatch(digest) is None:
            raise TomeError("--llm sha256 value must be 64 hex characters")
        cached = cached_model(cache_root, digest)
        if cached is None:
            raise TomeError(f"{digest} is not in the model cache")
        return digest, remembered_name(cache_root, digest), cached
    path = Path(llm)
    if not path.is_file():
        raise TomeError(f"{llm} is not a file or sha256:<hex>")
    digest, cached = cache_model_file(path, cache_root)
    return digest, path.name, cached
