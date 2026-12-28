from __future__ import annotations

import json
import re
from pathlib import Path

from tomefile.errors import tome_error

FRONT_MATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
META_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
KEYWORD_FIELDS = ("text", "source", "meta")


def split_document(path: Path, text: str, *, task: str) -> tuple[str, str]:
    body, front = _front_matter(text, path, task)
    sidecar = _sidecar(path, task)
    merged = dict(sidecar)
    merged.update(front)
    return body, dump_meta(merged)


def dump_meta(values: dict[str, str]) -> str:
    cleaned = {key: values[key] for key in sorted(values) if values[key]}
    if not cleaned:
        return ""
    return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))


def load_meta(raw: str) -> dict[str, str]:
    if not raw:
        return {}
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(body, dict):
        return {}
    return {str(key): str(value) for key, value in body.items() if str(value)}


def format_meta(raw: str) -> str:
    parts = [f"{key} {value}" for key, value in load_meta(raw).items()]
    return " | ".join(parts)


def parse_keyword_fields(value: str) -> tuple[str, ...]:
    fields = tuple(part.strip() for part in value.split(",") if part.strip())
    if not fields:
        raise tome_error(
            "serve the .tome",
            "--keyword-fields is empty",
            "one or more of text, source, meta",
            "keyword search needs at least one field",
        )
    unknown = [field for field in fields if field not in KEYWORD_FIELDS]
    if unknown:
        raise tome_error(
            "serve the .tome",
            "unknown keyword field " + ", ".join(unknown),
            "text, source, meta, or a comma-separated list of those names",
            "hybrid search can look in chunk text, the source path, and document metadata",
        )
    unique: list[str] = []
    for field in fields:
        if field not in unique:
            unique.append(field)
    return tuple(unique)


def _front_matter(text: str, path: Path, task: str) -> tuple[str, dict[str, str]]:
    match = FRONT_MATTER_RE.match(text)
    if match is None:
        return text, {}
    values: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise tome_error(
                task,
                f"{path.name} has a metadata line without ':'",
                "front matter lines like title: Pride and Prejudice",
                "document metadata is stored as simple key/value pairs",
            )
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if not META_KEY_RE.match(key):
            raise tome_error(
                task,
                f"{path.name} has an invalid metadata key {key!r}",
                "keys that start with a letter and use letters, digits, _ or -",
                "those keys are written into the chunk header and the keyword index",
            )
        values[key] = value
    return text[match.end() :], values


def _sidecar(path: Path, task: str) -> dict[str, str]:
    candidates = [path.with_name(path.name + ".meta.json"), path.with_suffix(".meta.json")]
    for candidate in candidates:
        if candidate.is_file():
            return _read_sidecar(candidate, task)
    return {}


def _read_sidecar(path: Path, task: str) -> dict[str, str]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise tome_error(
            task,
            f"{path.name} is not valid UTF-8 JSON",
            "a JSON object of metadata values",
            "sidecar metadata is read as JSON",
        ) from exc
    if not isinstance(body, dict):
        raise tome_error(
            task,
            f"{path.name} must be a JSON object",
            "keys such as title, page, author",
            "each document carries one metadata object",
        )
    values: dict[str, str] = {}
    for key, value in body.items():
        if not isinstance(key, str) or not META_KEY_RE.match(key):
            raise tome_error(
                task,
                f"{path.name} has an invalid metadata key {key!r}",
                "keys that start with a letter and use letters, digits, _ or -",
                "those keys are written into the chunk header and the keyword index",
            )
        if isinstance(value, (dict, list)):
            raise tome_error(
                task,
                f"{path.name} value for {key} must be a string, number, or boolean",
                "flat metadata values",
                "nested metadata is not stored on chunks",
            )
        values[key] = str(value)
    return values
