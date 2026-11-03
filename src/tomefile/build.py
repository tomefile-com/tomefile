from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from tomefile import __version__
from tomefile.archive import CHECKSUMS, SIGNATURE, checksum_document, write_archive
from tomefile.chunking import Chunk, chunk_documents, discover_documents
from tomefile.database import create_database
from tomefile.errors import TomeError
from tomefile.hashing import sha256_file
from tomefile.manifest import (
    CHUNK_SIZE,
    TOP_K,
    LicenseGrant,
    Manifest,
    ModelRef,
    default_name,
    default_signer,
    require_id,
)
from tomefile.models import cache_model_file, cached_model
from tomefile.signing import sign_checksums


def build_tome(
    input_dir: Path,
    output: Path,
    *,
    package_id: str,
    revision: int,
    model: Path,
    embed_id: str,
    embed_license_name: str,
    embed: Callable[[str], list[float]],
    name: str | None = None,
    knowledge_license: str = "internal",
    knowledge_commercial: bool = False,
    knowledge_redistribute: bool = False,
    attribution: bool = True,
    redistribute_embed: bool = True,
    embed_model: bool = False,
    recommended_llm: str = "",
    sign_key: Path | None = None,
    signer: str | None = None,
    cache_root: Path,
) -> None:
    package_id = require_id(package_id, "id")
    if revision < 1:
        raise TomeError("revision must be an integer >= 1")
    if output.suffix.lower() != ".tome":
        raise TomeError("output must end in .tome")
    if not embed_id:
        raise TomeError("--embed-id must not be empty")
    if not embed_license_name:
        raise TomeError("--embed-license must not be empty")
    if embed_model and not redistribute_embed:
        raise TomeError("--embed-model requires a redistributable embedding license")
    documents = discover_documents(input_dir)
    chunks = chunk_documents(documents, CHUNK_SIZE)
    if not chunks:
        raise TomeError("no text to index")
    vectors = [_embed_chunk(embed, chunk) for chunk in chunks]
    dimension = len(vectors[0])
    digest = sha256_file(model)
    already_cached = cached_model(cache_root, digest)
    if not redistribute_embed and already_cached is None:
        raise TomeError(
            f"embedding model is not redistributable and {digest} is not in the model cache"
        )
    include_model = redistribute_embed and (embed_model or already_cached is None)
    if already_cached is None and redistribute_embed:
        cache_model_file(model, cache_root)
    manifest = Manifest(
        type="data_tome",
        id=package_id,
        revision=revision,
        name=name or default_name(package_id),
        embed="models/embed.gguf" if include_model else ModelRef(digest, model.name),
        chat=None,
        embedding_id=embed_id,
        embedding_sha256=digest,
        dimensions=dimension,
        recommended_llm=recommended_llm,
        builder="tomefile",
        builder_version=__version__,
        chunker="fixed-size",
        knowledge=LicenseGrant(
            knowledge_license or "internal",
            knowledge_commercial,
            knowledge_redistribute,
            attribution,
        ),
        embed_license=LicenseGrant(embed_license_name, True, redistribute_embed, attribution),
        chat_license=None,
        chunk_size=CHUNK_SIZE,
        retrieve_top_k=TOP_K,
    )
    with tempfile.TemporaryDirectory() as temporary:
        database_path = Path(temporary) / "vectors.db"
        create_database(
            database_path,
            chunks,
            vectors,
            {
                "package_id": package_id,
                "revision": str(revision),
                "metric": "cosine",
                "embedding_id": embed_id,
                "embedding_sha256": digest,
            },
        )
        members: dict[str, bytes] = {
            "manifest.json": manifest.dumps(),
            "knowledge/vectors.db": database_path.read_bytes(),
        }
    if include_model:
        members["models/embed.gguf"] = model.read_bytes()
    _finish_archive(output, members, sign_key, signer or default_signer(package_id))


def _embed_chunk(embed: Callable[[str], list[float]], chunk: Chunk) -> list[float]:
    try:
        vector = embed(chunk.text)
    except Exception as exc:
        raise TomeError(f"embedder rejected {chunk.source}: {exc}") from exc
    if not vector:
        raise TomeError(f"embedder rejected {chunk.source}: empty vector")
    return [float(value) for value in vector]


def _finish_archive(
    output: Path,
    members: dict[str, bytes],
    sign_key: Path | None,
    signer: str,
) -> None:
    checksums = checksum_document(members)
    members[CHECKSUMS] = checksums
    if sign_key is not None:
        members[SIGNATURE] = sign_checksums(checksums, sign_key, signer)
    write_archive(output, members)
