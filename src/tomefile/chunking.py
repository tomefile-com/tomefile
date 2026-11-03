from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tomefile.errors import TomeError

TEXT_SUFFIXES = {".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    source: str
    start: int
    end: int


def discover_documents(input_dir: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(input_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise TomeError(f"{relative} is not valid UTF-8") from exc
        found.append((relative, text))
    found.sort(key=lambda item: item[0].encode("utf-8"))
    return found


def chunk_text(text: str, size: int) -> list[tuple[int, int, str]]:
    if size < 1:
        raise TomeError("chunk size must be positive")
    pieces: list[tuple[int, int, str]] = []
    index = 0
    length = len(text)
    while index < length:
        end = min(index + size, length)
        if end < length:
            # last whitespace in the window; keep it in this chunk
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
        index = end
    return pieces


def chunk_documents(documents: list[tuple[str, str]], size: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    next_id = 1
    for source, text in documents:
        for start, end, piece in chunk_text(text, size):
            chunks.append(Chunk(next_id, piece, source, start, end))
            next_id += 1
    return chunks
