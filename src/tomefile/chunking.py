from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from tomefile.errors import tome_error
from tomefile.metadata import split_document

TEXT_SUFFIXES = {".txt", ".md"}
IMAGE_RE = re.compile(r'!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)')
HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HTML_ALT_RE = re.compile(r'\balt=["\']([^"\']*)["\']', re.IGNORECASE)
HTML_TITLE_RE = re.compile(r'\btitle=["\']([^"\']*)["\']', re.IGNORECASE)
TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    source: str
    start: int
    end: int
    added: str = ""
    meta: str = ""


@dataclass(frozen=True)
class Document:
    source: str
    text: str
    meta: str = ""


def archive_day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def discover_documents(input_dir: Path) -> list[Document]:
    found: list[Document] = []
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(input_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise tome_error(
                "read the input documents",
                f"{relative} is not valid UTF-8",
                "every .txt and .md file to be UTF-8 text",
                "build indexes decoded text, not raw bytes",
            ) from exc
        body, meta = split_document(path, text, task="read the input documents")
        found.append(Document(relative, body, meta))
    found.sort(key=lambda item: item.source.encode("utf-8"))
    return found


def chunk_text(text: str, size: int, overlap: int = 0) -> list[tuple[int, int, str]]:
    if size < 1:
        raise tome_error(
            "chunk the documents",
            "chunk size must be positive",
            "chunk size to be an integer >= 1",
            "a zero or negative window cannot cut text",
        )
    if overlap < 0 or overlap >= size:
        raise tome_error(
            "chunk the documents",
            "chunk overlap must be >= 0 and < chunk size",
            "overlap smaller than the chunk size",
            "overlap equal to the window would never advance",
        )
    pieces: list[tuple[int, int, str]] = []
    index = 0
    length = len(text)
    while index < length:
        end = min(index + size, length)
        if end < length:
            window = text[index:end]
            cut = -1
            for offset, char in enumerate(window):
                if char.isspace():
                    cut = offset
            if cut >= 0:
                end = index + cut + 1
        if end <= index:
            end = index + 1
        pieces.append((index, end, text[index:end]))
        if end >= length:
            break
        next_index = end - overlap
        if next_index <= index:
            next_index = index + 1
        index = next_index
    return pieces


def chunk_documents(
    documents: list[Document] | list[tuple[str, str]] | list[tuple[str, str, str]],
    size: int,
    overlap: int = 0,
    added: str = "",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    next_id = 1
    stamp = added or archive_day()
    for document in documents:
        source, text, meta = _document_parts(document)
        for start, end, piece in chunk_document(text, size, overlap):
            chunks.append(Chunk(next_id, piece, source, start, end, stamp, meta))
            next_id += 1
    return chunks


def _document_parts(document: Document | tuple[str, ...]) -> tuple[str, str, str]:
    if isinstance(document, Document):
        return document.source, document.text, document.meta
    if len(document) == 2:
        return document[0], document[1], ""
    return document[0], document[1], document[2]


def chunk_document(text: str, size: int, overlap: int = 0) -> list[tuple[int, int, str]]:
    spans = _special_spans(text)
    pieces: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, kind, entity in spans:
        if start > cursor:
            pieces.extend(_shift(chunk_text(text[cursor:start], size, overlap), cursor))
        if kind == "table":
            pieces.append((start, end, text[start:end]))
        elif entity:
            pieces.append((start, end, entity))
        cursor = max(cursor, end)
    if cursor < len(text):
        pieces.extend(_shift(chunk_text(text[cursor:], size, overlap), cursor))
    return pieces


def _shift(pieces: list[tuple[int, int, str]], offset: int) -> list[tuple[int, int, str]]:
    return [(start + offset, end + offset, text) for start, end, text in pieces]


def _special_spans(text: str) -> list[tuple[int, int, str, str]]:
    spans = _table_spans(text)
    spans.extend(_image_spans(text))
    spans.sort(key=lambda item: (item[0], item[1]))
    kept: list[tuple[int, int, str, str]] = []
    cursor = 0
    for span in spans:
        if span[0] < cursor:
            continue
        kept.append(span)
        cursor = span[1]
    return kept


def _table_spans(text: str) -> list[tuple[int, int, str, str]]:
    lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int, str, str]] = []
    offset = 0
    index = 0
    starts = []
    for line in lines:
        starts.append(offset)
        offset += len(line)
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and TABLE_LINE_RE.match(lines[index].rstrip("\n"))
            and TABLE_SEP_RE.match(lines[index + 1].rstrip("\n"))
        ):
            end_index = index + 2
            while end_index < len(lines) and TABLE_LINE_RE.match(lines[end_index].rstrip("\n")):
                end_index += 1
            start = starts[index]
            end = starts[end_index - 1] + len(lines[end_index - 1])
            spans.append((start, end, "table", text[start:end]))
            index = end_index
            continue
        index += 1
    return spans


def _image_spans(text: str) -> list[tuple[int, int, str, str]]:
    spans: list[tuple[int, int, str, str]] = []
    for match in IMAGE_RE.finditer(text):
        entity = _entity_text(match.group(1), match.group(3) or "")
        spans.append((match.start(), match.end(), "image", entity))
    for match in HTML_IMG_RE.finditer(text):
        tag = match.group(0)
        alt = HTML_ALT_RE.search(tag)
        title = HTML_TITLE_RE.search(tag)
        entity = _entity_text(alt.group(1) if alt else "", title.group(1) if title else "")
        spans.append((match.start(), match.end(), "image", entity))
    return spans


def _entity_text(alt: str, title: str) -> str:
    alt = alt.strip()
    title = title.strip()
    if alt and title and title != alt:
        return f"{alt}. {title}"
    return alt or title
