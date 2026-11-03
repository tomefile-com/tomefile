from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from tomefile.errors import TomeError

SCHEMA_VERSION = "1"
DEFAULT_PROMPT = "Answer using the context: {context}\n\nQuestion: {query}"
CHUNK_SIZE = 500
TOP_K = 3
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


def require_id(value: str, field: str) -> str:
    if not isinstance(value, str) or ID_RE.fullmatch(value) is None:
        raise TomeError(f"{field} must be a reverse-DNS id")
    return value


@dataclass
class Manifest:
    type: str
    id: str
    revision: int
    name: str
    embed: str | ModelRef
    chat: str | ModelRef | None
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
    chunk_size: int = CHUNK_SIZE
    retrieve_top_k: int = TOP_K
    system_prompt: str = DEFAULT_PROMPT
    metric: str = "cosine"
    database: str = "knowledge/vectors.db"

    def to_json(self) -> dict[str, Any]:
        models: dict[str, Any] = {"embed": _model_json(self.embed)}
        if self.chat is not None:
            models["chat"] = _model_json(self.chat)
        license_body: dict[str, Any] = {
            "knowledge": self.knowledge.to_json(),
            "embed": self.embed_license.to_json(),
        }
        if self.chat_license is not None:
            license_body["chat"] = self.chat_license.to_json()
        return {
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
            },
            "database": self.database,
            "rag_settings": {
                "chunk_size": self.chunk_size,
                "retrieve_top_k": self.retrieve_top_k,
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
        raise TomeError("manifest.json is not UTF-8 JSON") from exc
    if not isinstance(body, dict):
        raise TomeError("manifest.json must be an object")
    package_type = _string(body, "type")
    if package_type not in {"data_tome", "tomebox"}:
        raise TomeError("type must be data_tome or tomebox")
    package_id = require_id(_string(body, "id"), "id")
    revision = body.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise TomeError("revision must be an integer >= 1")
    name = _string(body, "name")
    models = body.get("models")
    if not isinstance(models, dict) or "embed" not in models:
        raise TomeError("models.embed is required")
    embed = _parse_model(models["embed"], "models.embed")
    chat = _parse_model(models["chat"], "models.chat") if "chat" in models else None
    embedding = body.get("embedding")
    if not isinstance(embedding, dict):
        raise TomeError("embedding is required")
    embedding_id = _string(embedding, "id", "embedding")
    embedding_sha = _sha(_string(embedding, "sha256", "embedding"), "embedding.sha256")
    dimensions = embedding.get("dimensions")
    if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions < 1:
        raise TomeError("embedding.dimensions must be a positive integer")
    metric = _string(embedding, "metric", "embedding")
    if metric != "cosine":
        raise TomeError("embedding.metric must be cosine")
    if isinstance(embed, ModelRef) and embed.sha256 != embedding_sha:
        raise TomeError("models.embed.sha256 must equal embedding.sha256")
    database = _string(body, "database")
    if database != "knowledge/vectors.db":
        raise TomeError("database must be knowledge/vectors.db")
    rag = body.get("rag_settings")
    if not isinstance(rag, dict):
        raise TomeError("rag_settings is required")
    chunk_size = rag.get("chunk_size")
    top_k = rag.get("retrieve_top_k")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise TomeError("rag_settings.chunk_size must be a positive integer")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise TomeError("rag_settings.retrieve_top_k must be a positive integer")
    prompt = _string(rag, "system_prompt", "rag_settings")
    compatibility = body.get("compatibility")
    recommended = ""
    if compatibility is not None:
        if not isinstance(compatibility, dict):
            raise TomeError("compatibility must be an object")
        recommended = _string(compatibility, "recommended_llm", "compatibility")
    provenance = body.get("provenance")
    if not isinstance(provenance, dict):
        raise TomeError("provenance is required")
    builder = _string(provenance, "builder", "provenance")
    builder_version = _string(provenance, "builder_version", "provenance")
    chunker = _string(provenance, "chunker", "provenance")
    license_body = body.get("license")
    if not isinstance(license_body, dict):
        raise TomeError("license is required")
    knowledge = _license(license_body.get("knowledge"), "license.knowledge")
    embed_license = _license(license_body.get("embed"), "license.embed")
    chat_license = None
    if package_type == "tomebox":
        if chat is None:
            raise TomeError("a tomebox requires models.chat")
        chat_license = _license(license_body.get("chat"), "license.chat")
    elif chat is not None or "chat" in license_body:
        raise TomeError("a data tome cannot carry a chat model")
    return Manifest(
        type=package_type,
        id=package_id,
        revision=revision,
        name=name,
        embed=embed,
        chat=chat,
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
        chunk_size=chunk_size,
        retrieve_top_k=top_k,
        system_prompt=prompt,
        metric=metric,
        database=database,
    )


def assert_meta(manifest: Manifest, meta: dict[str, str], embed_sha: str) -> None:
    if embed_sha != manifest.embedding_sha256:
        raise TomeError("embedding file sha256 does not match the manifest")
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
            raise TomeError(f"tome_meta {key} does not match the manifest")
    if "vec_version" not in meta or not meta["vec_version"]:
        raise TomeError("tome_meta vec_version is missing")


def _parse_model(value: Any, field: str) -> str | ModelRef:
    if isinstance(value, str):
        if not value or value.startswith("/") or ".." in value.split("/"):
            raise TomeError(f"{field} path is unsafe")
        return value
    if isinstance(value, dict):
        sha = _sha(_string(value, "sha256", field), f"{field}.sha256")
        filename = _string(value, "filename", field)
        if "/" in filename or filename in {".", ".."}:
            raise TomeError(f"{field}.filename must be a file name")
        return ModelRef(sha, filename)
    raise TomeError(f"{field} must be a path or a sha256 reference")


def _license(value: Any, field: str) -> LicenseGrant:
    if not isinstance(value, dict):
        raise TomeError(f"{field} is required")
    for key in ("name", "commercial", "redistribute", "attribution"):
        if key not in value:
            raise TomeError(f"{field}.{key} is required")
    name = value["name"]
    if not isinstance(name, str) or not name:
        raise TomeError(f"{field}.name must be a non-empty string")
    flags: list[bool] = []
    for key in ("commercial", "redistribute", "attribution"):
        flag = value[key]
        if not isinstance(flag, bool):
            raise TomeError(f"{field}.{key} must be a boolean")
        flags.append(flag)
    return LicenseGrant(name, flags[0], flags[1], flags[2])


def _string(body: dict[str, Any], key: str, parent: str | None = None) -> str:
    value = body.get(key)
    label = f"{parent}.{key}" if parent else key
    if not isinstance(value, str):
        raise TomeError(f"{label} must be a string")
    if value == "" and key != "recommended_llm":
        raise TomeError(f"{label} must not be empty")
    return value


def _sha(value: str, field: str) -> str:
    lowered = value.lower()
    if SHA_RE.fullmatch(lowered) is None:
        raise TomeError(f"{field} must be a sha256 hex digest")
    return lowered
