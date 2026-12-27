from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from tomefile.errors import tome_error

SCHEMA_VERSION = "1"
OLD_DEFAULT_PROMPT = "Answer using the context: {context}\n\nQuestion: {query}"
DEFAULT_PROMPT = (
    "Use only the context. Answer the question directly. "
    "If the answer is not in the context, say that the documents do not contain this information. "
    "If sources disagree, prefer the newer added date.\n\n"
    "Context:\n{context}\n\n"
    "Question: {query}"
)
EMPTY_PROMPT = "Answer the question.\n\nQuestion: {query}"
NO_HITS_PROMPT = (
    "No relevant documents were found. "
    "Say that the documents do not contain this information.\n\n"
    "Question: {query}"
)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 0
TOP_K = 3
RERANK_CANDIDATES = 24
ID_RE = re.compile(r"^[a-z0-9]+(\.[a-z0-9-]+)+$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class LicenseGrant:
    name: str
    commercial: bool
    redistribute: bool
    attribution: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "commercial": self.commercial,
            "redistribute": self.redistribute,
            "attribution": self.attribution,
        }


@dataclass
class ModelRef:
    sha256: str
    filename: str

    def to_json(self) -> dict[str, str]:
        return {"sha256": self.sha256, "filename": self.filename}


def default_name(package_id: str) -> str:
    return package_id.split(".")[-1]


def default_signer(package_id: str) -> str:
    return ".".join(package_id.split(".")[:2])



def _manifest_error(problem: str) -> Exception:
    return tome_error(
        "read the .tome manifest",
        problem,
        "a manifest.json that matches the tomefile format",
        "serve, inspect, and pack refuse a file whose manifest cannot be trusted",
    )


def require_id(value: str, field: str) -> str:
    if not isinstance(value, str) or ID_RE.fullmatch(value) is None:
        raise _manifest_error(
        f"{field} must be a reverse-DNS id",
    )
    return value


def require_system_prompt(value: str, task: str) -> str:
    if "{context}" not in value or "{query}" not in value:
        raise tome_error(
            task,
            "--system-prompt must contain {context} and {query}",
            "a prompt template with both {context} and {query}",
            "the gateway fills those two placeholders with the retrieved chunks and the user question",
        )
    return value


@dataclass
class Manifest:
    type: str
    id: str
    revision: int
    name: str
    embed: str | ModelRef
    chat: str | ModelRef | None
    rerank: str | ModelRef | None
    embedding_id: str
    embedding_sha256: str
    dimensions: int
    recommended_llm: str
    builder: str
    builder_version: str
    chunker: str
    knowledge: LicenseGrant
    embed_license: LicenseGrant
    chat_license: LicenseGrant | None
    rerank_license: LicenseGrant | None
    rerank_id: str = ""
    rerank_sha256: str = ""
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    retrieve_top_k: int = TOP_K
    retrieve_candidates: int = RERANK_CANDIDATES
    system_prompt: str = DEFAULT_PROMPT
    query_prefix: str = ""
    passage_prefix: str = ""
    metric: str = "cosine"
    database: str = "knowledge/vectors.db"
    encrypted: bool = False

    def to_json(self) -> dict[str, Any]:
        models: dict[str, Any] = {"embed": _model_json(self.embed)}
        if self.chat is not None:
            models["chat"] = _model_json(self.chat)
        if self.rerank is not None:
            models["rerank"] = _model_json(self.rerank)
        license_body: dict[str, Any] = {
            "knowledge": self.knowledge.to_json(),
            "embed": self.embed_license.to_json(),
        }
        if self.chat_license is not None:
            license_body["chat"] = self.chat_license.to_json()
        if self.rerank_license is not None:
            license_body["rerank"] = self.rerank_license.to_json()
        body: dict[str, Any] = {
            "type": self.type,
            "id": self.id,
            "revision": self.revision,
            "name": self.name,
            "models": models,
            "embedding": {
                "id": self.embedding_id,
                "sha256": self.embedding_sha256,
                "dimensions": self.dimensions,
                "metric": self.metric,
                "query_prefix": self.query_prefix,
                "passage_prefix": self.passage_prefix,
            },
            "database": self.database,
            "encryption": (
                {"algorithm": "aes-256-gcm", "member": "knowledge/vectors.db.enc"}
                if self.encrypted
                else None
            ),
            "rag_settings": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "retrieve_top_k": self.retrieve_top_k,
                "retrieve_candidates": self.retrieve_candidates,
                "system_prompt": self.system_prompt,
            },
            "compatibility": {"recommended_llm": self.recommended_llm},
            "provenance": {
                "builder": self.builder,
                "builder_version": self.builder_version,
                "chunker": self.chunker,
            },
            "license": license_body,
        }
        if self.rerank is not None:
            body["rerank"] = {"id": self.rerank_id, "sha256": self.rerank_sha256}
        if not self.encrypted:
            body.pop("encryption", None)
        return body

    def dumps(self) -> bytes:
        return (json.dumps(self.to_json(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    def chat_sha256(self) -> str | None:
        if isinstance(self.chat, ModelRef):
            return self.chat.sha256
        return None

    def embed_filename(self) -> str:
        if isinstance(self.embed, ModelRef):
            return self.embed.filename
        return self.embed


def _model_json(value: str | ModelRef) -> str | dict[str, str]:
    if isinstance(value, str):
        return value
    return value.to_json()


def parse_manifest(data: bytes) -> Manifest:
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _manifest_error(
        "manifest.json is not UTF-8 JSON",
    ) from exc
    if not isinstance(body, dict):
        raise _manifest_error(
        "manifest.json must be an object",
    )
    package_type = _string(body, "type")
    if package_type != "data_tome":
        raise _manifest_error(
        "type must be data_tome",
    )
    package_id = require_id(_string(body, "id"), "id")
    revision = body.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise _manifest_error(
        "revision must be an integer >= 1",
    )
    name = _string(body, "name")
    models = body.get("models")
    if not isinstance(models, dict) or "embed" not in models:
        raise _manifest_error(
        "models.embed is required",
    )
    embed = _parse_model(models["embed"], "models.embed")
    chat = _parse_model(models["chat"], "models.chat") if "chat" in models else None
    rerank = _parse_model(models["rerank"], "models.rerank") if "rerank" in models else None
    embedding = body.get("embedding")
    if not isinstance(embedding, dict):
        raise _manifest_error(
        "embedding is required",
    )
    embedding_id = _string(embedding, "id", "embedding")
    embedding_sha = _sha(_string(embedding, "sha256", "embedding"), "embedding.sha256")
    dimensions = embedding.get("dimensions")
    if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions < 1:
        raise _manifest_error(
        "embedding.dimensions must be a positive integer",
    )
    metric = _string(embedding, "metric", "embedding")
    if metric != "cosine":
        raise _manifest_error(
        "embedding.metric must be cosine",
    )
    query_prefix = _prefix(embedding, "query_prefix")
    passage_prefix = _prefix(embedding, "passage_prefix")
    if isinstance(embed, ModelRef) and embed.sha256 != embedding_sha:
        raise _manifest_error(
        "models.embed.sha256 must equal embedding.sha256",
    )
    database = _string(body, "database")
    if database != "knowledge/vectors.db":
        raise _manifest_error(
        "database must be knowledge/vectors.db",
    )
    rag = body.get("rag_settings")
    if not isinstance(rag, dict):
        raise _manifest_error(
        "rag_settings is required",
    )
    chunk_size = rag.get("chunk_size")
    overlap = rag.get("chunk_overlap", CHUNK_OVERLAP)
    top_k = rag.get("retrieve_top_k")
    candidates = rag.get("retrieve_candidates", RERANK_CANDIDATES)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise _manifest_error(
        "rag_settings.chunk_size must be a positive integer",
    )
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0 or overlap >= chunk_size:
        raise _manifest_error(
        "rag_settings.chunk_overlap must be >= 0 and < chunk_size",
    )
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise _manifest_error(
        "rag_settings.retrieve_top_k must be a positive integer",
    )
    if not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
        raise _manifest_error(
        "rag_settings.retrieve_candidates must be a positive integer",
    )
    prompt = _string(rag, "system_prompt", "rag_settings")
    compatibility = body.get("compatibility")
    recommended = ""
    if compatibility is not None:
        if not isinstance(compatibility, dict):
            raise _manifest_error(
        "compatibility must be an object",
    )
        recommended = _string(compatibility, "recommended_llm", "compatibility")
    provenance = body.get("provenance")
    if not isinstance(provenance, dict):
        raise _manifest_error(
        "provenance is required",
    )
    builder = _string(provenance, "builder", "provenance")
    builder_version = _string(provenance, "builder_version", "provenance")
    chunker = _string(provenance, "chunker", "provenance")
    license_body = body.get("license")
    if not isinstance(license_body, dict):
        raise _manifest_error(
        "license is required",
    )
    knowledge = _license(license_body.get("knowledge"), "license.knowledge")
    embed_license = _license(license_body.get("embed"), "license.embed")
    chat_license = None
    if chat is not None:
        chat_license = _license(license_body.get("chat"), "license.chat")
    elif "chat" in license_body:
        raise _manifest_error(
        "license.chat requires models.chat",
    )
    rerank_license = None
    rerank_id = ""
    rerank_sha256 = ""
    if rerank is not None:
        rerank_license = _license(license_body.get("rerank"), "license.rerank")
        rerank_body = body.get("rerank")
        if not isinstance(rerank_body, dict):
            raise _manifest_error(
        "rerank is required when models.rerank is present",
    )
        rerank_id = _string(rerank_body, "id", "rerank")
        rerank_sha256 = _sha(_string(rerank_body, "sha256", "rerank"), "rerank.sha256")
        if isinstance(rerank, ModelRef) and rerank.sha256 != rerank_sha256:
            raise _manifest_error(
        "models.rerank.sha256 must equal rerank.sha256",
    )
    elif "rerank" in license_body or "rerank" in body:
        raise _manifest_error(
        "rerank metadata requires models.rerank",
    )
    encrypted = False
    encryption = body.get("encryption")
    if encryption is not None:
        if not isinstance(encryption, dict):
            raise _manifest_error(
        "encryption must be an object",
    )
        if encryption.get("algorithm") != "aes-256-gcm" or encryption.get("member") != "knowledge/vectors.db.enc":
            raise _manifest_error(
        "encryption must be aes-256-gcm over knowledge/vectors.db.enc",
    )
        encrypted = True
    return Manifest(
        type=package_type,
        id=package_id,
        revision=revision,
        name=name,
        embed=embed,
        chat=chat,
        rerank=rerank,
        embedding_id=embedding_id,
        embedding_sha256=embedding_sha,
        dimensions=dimensions,
        recommended_llm=recommended,
        builder=builder,
        builder_version=builder_version,
        chunker=chunker,
        knowledge=knowledge,
        embed_license=embed_license,
        chat_license=chat_license,
        rerank_license=rerank_license,
        rerank_id=rerank_id,
        rerank_sha256=rerank_sha256,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        retrieve_top_k=top_k,
        retrieve_candidates=candidates,
        system_prompt=prompt,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        metric=metric,
        database=database,
        encrypted=encrypted,
    )


def assert_meta(manifest: Manifest, meta: dict[str, str], embed_sha: str) -> None:
    if embed_sha != manifest.embedding_sha256:
        raise _manifest_error(
        "embedding file sha256 does not match the manifest",
    )
    expected = {
        "schema_version": SCHEMA_VERSION,
        "package_id": manifest.id,
        "revision": str(manifest.revision),
        "dimensions": str(manifest.dimensions),
        "metric": "cosine",
        "embedding_id": manifest.embedding_id,
        "embedding_sha256": manifest.embedding_sha256,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise _manifest_error(
        f"tome_meta {key} does not match the manifest",
    )
    if "vec_version" not in meta or not meta["vec_version"]:
        raise _manifest_error(
        "tome_meta vec_version is missing",
    )


def _parse_model(value: Any, field: str) -> str | ModelRef:
    if isinstance(value, str):
        if not value or value.startswith("/") or ".." in value.split("/"):
            raise _manifest_error(
        f"{field} path is unsafe",
    )
        return value
    if isinstance(value, dict):
        sha = _sha(_string(value, "sha256", field), f"{field}.sha256")
        filename = _string(value, "filename", field)
        if "/" in filename or filename in {".", ".."}:
            raise _manifest_error(
        f"{field}.filename must be a file name",
    )
        return ModelRef(sha, filename)
    raise _manifest_error(
        f"{field} must be a path or a sha256 reference",
    )


def _license(value: Any, field: str) -> LicenseGrant:
    if not isinstance(value, dict):
        raise _manifest_error(
        f"{field} is required",
    )
    for key in ("name", "commercial", "redistribute", "attribution"):
        if key not in value:
            raise _manifest_error(
        f"{field}.{key} is required",
    )
    name = value["name"]
    if not isinstance(name, str) or not name:
        raise _manifest_error(
        f"{field}.name must be a non-empty string",
    )
    flags: list[bool] = []
    for key in ("commercial", "redistribute", "attribution"):
        flag = value[key]
        if not isinstance(flag, bool):
            raise _manifest_error(
        f"{field}.{key} must be a boolean",
    )
        flags.append(flag)
    return LicenseGrant(name, flags[0], flags[1], flags[2])


def _prefix(embedding: dict[str, Any], key: str) -> str:
    if key not in embedding:
        return ""
    value = embedding[key]
    if not isinstance(value, str):
        raise _manifest_error(
        f"embedding.{key} must be a string",
    )
    return value


def _string(body: dict[str, Any], key: str, parent: str | None = None) -> str:
    value = body.get(key)
    label = f"{parent}.{key}" if parent else key
    if not isinstance(value, str):
        raise _manifest_error(
        f"{label} must be a string",
    )
    if value == "" and key != "recommended_llm":
        raise _manifest_error(
        f"{label} must not be empty",
    )
    return value


def _sha(value: str, field: str) -> str:
    lowered = value.lower()
    if SHA_RE.fullmatch(lowered) is None:
        raise _manifest_error(
        f"{field} must be a sha256 hex digest",
    )
    return lowered
