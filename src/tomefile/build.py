from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from tomefile import __version__
from tomefile.archive import CHECKSUMS, SIGNATURE, checksum_document, scan_archive, write_archive
from tomefile.chunking import Chunk, archive_day, chunk_documents, discover_documents
from tomefile.database import create_database
from tomefile.errors import tome_error
from tomefile.hashing import sha256_file
from tomefile.manifest import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_PROMPT,
    RERANK_CANDIDATES,
    TOP_K,
    LicenseGrant,
    Manifest,
    ModelRef,
    default_name,
    default_signer,
    parse_manifest,
    require_id,
    require_system_prompt,
)
from tomefile.models import cache_model_file, cached_model
from tomefile.signing import sign_checksums


def next_revision(output: Path, package_id: str, requested: int | None) -> int:
    if requested is not None:
        if requested < 1:
            raise tome_error(
                "build the .tome",
                "revision must be an integer >= 1",
                "--revision 1 or higher",
                "revision identifies this build of the same package id",
            )
        return requested
    if not output.exists():
        return 1
    _digest, _hashes, members = scan_archive(output, load={"manifest.json"})
    if "manifest.json" not in members:
        raise tome_error(
            "build the .tome",
            f"{output} exists but has no manifest.json",
            "a new --output path, or a valid existing .tome with the same --id",
            "the next revision is read from the file that will be replaced",
        )
    manifest = parse_manifest(members["manifest.json"])
    if manifest.id != package_id:
        raise tome_error(
            "build the .tome",
            f"{output} already exists with id {manifest.id}",
            f"--id {manifest.id}, or a different --output path",
            "an omitted --revision continues the revision of the existing output file",
        )
    return manifest.revision + 1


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
    top_k: int = TOP_K,
    query_prefix: str = "",
    passage_prefix: str = "",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    key: bytes | None = None,
    trace: bool = False,
    batch_size: int = 0,
    system_prompt: str | None = None,
) -> None:
    package_id = require_id(package_id, "id")
    if revision < 1:
        raise tome_error(
            "build the .tome",
            "revision must be an integer >= 1",
            "--revision 1 or higher",
            "revision identifies this build of the same package id",
        )
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "build the .tome",
            "output must end in .tome",
            "--output pointing at a .tome file",
            "build writes one archive, not a folder or another extension",
        )
    if not embed_id:
        raise tome_error(
            "build the .tome",
            "--embedder-id must not be empty",
            "--embedder-id naming the embedding model, for example intfloat/multilingual-e5-small",
            "serve later checks that the same embedder is used",
        )
    if not embed_license_name:
        raise tome_error(
            "build the .tome",
            "--embedder-license must not be empty",
            "--embedder-license such as mit",
            "the manifest records the embedder license",
        )
    if embed_model and not redistribute_embed:
        raise tome_error(
            "build the .tome",
            "--embed-model requires a redistributable embedding license",
            "either drop --embed-model or allow embed redistribute",
            "a non-redistributable embedder stays a hash reference, not bytes in the archive",
        )
    system_prompt = require_system_prompt(system_prompt or DEFAULT_PROMPT, "build the .tome")
    if top_k < 1:
        raise tome_error(
            "build the .tome",
            "--top-k must be an integer >= 1",
            "--top-k 1 or higher",
            "serve returns this many chunks unless a later flag overrides it",
        )
    if chunk_size < 1:
        raise tome_error(
            "build the .tome",
            "--chunk-size must be an integer >= 1",
            "--chunk-size 1 or higher",
            "documents are cut into windows of this many characters",
        )
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise tome_error(
            "build the .tome",
            "--chunk-overlap must be >= 0 and < --chunk-size",
            "overlap smaller than chunk size",
            "overlap equal to the window would never advance",
        )
    documents = discover_documents(input_dir)
    chunks = chunk_documents(documents, chunk_size, chunk_overlap, added=archive_day())
    if trace:
        from tomefile.debug import build_start, indexed_chunks

        build_start(
            input_dir=str(input_dir),
            package_id=package_id,
            revision=revision,
            documents=len(documents),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            passage_prefix=passage_prefix,
        )
        indexed_chunks(chunks)
    if chunks:
        from tomefile.embedding import embed_texts

        vectors = embed_texts(
            embed,
            [passage_prefix + chunk.text for chunk in chunks],
            batch_size=batch_size,
            task="build the .tome",
        )
        dimension = len(vectors[0])
    else:
        vectors = []
        dimension = len(_embed_chunk(embed, Chunk(0, "tomefile", "", 0, 8), passage_prefix))
    digest = sha256_file(model)
    already_cached = cached_model(cache_root, digest)
    if not redistribute_embed and already_cached is None:
        raise tome_error(
            "build the .tome",
            f"embedding model is not redistributable and {digest} is not in the model cache",
            "the embedder already cached from an earlier redistributable build",
            "a non-redistributable embedder cannot be copied into a new cache entry",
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
        rerank=None,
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
        rerank_license=None,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieve_top_k=top_k,
        retrieve_candidates=RERANK_CANDIDATES,
        system_prompt=system_prompt,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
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
                "revision": str(revision),
                "metric": "cosine",
                "embedding_id": embed_id,
                "embedding_sha256": digest,
            },
            dimension=dimension,
        )
        members: dict[str, bytes] = {
            "manifest.json": manifest.dumps(),
            "knowledge/vectors.db": database_path.read_bytes(),
        }
    if include_model:
        members["models/embed.gguf"] = model.read_bytes()
    if key is not None:
        from tomefile.crypto import lock_database

        members = lock_database(members, key)
        members["manifest.json"] = manifest.dumps()
    _finish_archive(output, members, sign_key, signer or default_signer(package_id))


def _embed_chunk(embed: Callable[[str], list[float]], chunk: Chunk, passage_prefix: str) -> list[float]:
    try:
        vector = embed(passage_prefix + chunk.text)
    except Exception as exc:
        raise tome_error(
            "build the .tome",
            f"embedder rejected {chunk.source}: {exc}",
            "the embedding worker to return a vector for every chunk",
            "a failed chunk would leave the index incomplete",
        ) from exc
    if not vector:
        raise tome_error(
            "build the .tome",
            f"embedder rejected {chunk.source}: empty vector",
            "a non-empty embedding vector",
            "an empty vector cannot be stored in sqlite-vec",
        )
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
