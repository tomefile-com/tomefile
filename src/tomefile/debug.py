from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterable

_LOCK = threading.Lock()
_PREVIEW = 140


def preview(text: str, limit: int = _PREVIEW) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def emit(text: str = "") -> None:
    with _LOCK:
        print(text, file=sys.stderr, flush=True)


def banner(title: str) -> None:
    from tomefile.term import DIM, paint

    emit()
    emit(paint(f"── {title} ──", DIM, stream=sys.stderr))


def field(name: str, value: object) -> None:
    from tomefile.term import DIM, paint

    emit(f"  {paint(f'{name:<12}', DIM, stream=sys.stderr)} {value}")


def chunk_line(
    rank: int,
    *,
    source: str,
    start: object,
    end: object,
    text: str,
    chunk_id: object | None = None,
    distance: object | None = None,
    score: object | None = None,
    was: int | None = None,
) -> None:
    bits = [f"  {rank:>2}."]
    if chunk_id is not None:
        bits.append(f"#{chunk_id}")
    bits.append(f"{source}  {start}-{end}")
    if distance is not None:
        bits.append(f"dist {float(distance):.4f}")
    if score is not None:
        bits.append(f"score {float(score):.4f}")
    if was is not None:
        bits.append(f"was #{was}")
    emit("  ".join(bits))
    snippet = preview(text)
    if snippet:
        emit(f"      {snippet}")


def serve_ready(
    *,
    file: str,
    package_id: str,
    revision: int,
    embed_id: str,
    dimensions: int,
    query_prefix: str,
    top_k: int,
    rerank: bool,
    candidates: int,
    graph: bool,
    hybrid: bool = False,
    sampling: dict[str, int | float] | None = None,
) -> None:
    banner("serve --debug")
    field("file", file)
    field("id", f"{package_id}  rev {revision}")
    field("embedder", f"{embed_id}  {dimensions}d")
    field("query", repr(query_prefix) if query_prefix else "(none)")
    field("top_k", top_k)
    field("reranker", f"on  candidates {candidates}" if rerank else "off")
    field("graph", "on" if graph else "off")
    field("hybrid", "on" if hybrid else "off")
    if sampling:
        field("sampling", " ".join(f"{key}={value}" for key, value in sampling.items()))
    emit("  traces go to stderr, one block per request")


def request_start(query: str, embedded: str) -> float:
    banner("🔎 query")
    emit(f"  {query}")
    if embedded != query:
        field("embed", embedded)
    return time.monotonic()


def rag_off() -> None:
    banner("rag")
    emit("  no chunks in this file, answering from the chat model only")


def vector_hits(rows: list[dict[str, object]]) -> None:
    banner(f"📚 vector  {len(rows)} hits")
    if not rows:
        emit("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        chunk_line(
            rank,
            chunk_id=row.get("id"),
            source=str(row["source"]),
            start=row["start"],
            end=row["end"],
            text=str(row["text"]),
            distance=row.get("distance"),
        )


def keyword_hits(path, query: str, limit: int) -> None:
    from tomefile.database import keyword_search

    rows = keyword_search(path, query, limit)
    banner(f"🔤 keyword  {len(rows)} hits")
    if not rows:
        emit("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        chunk_line(
            rank,
            chunk_id=row.get("id"),
            source=str(row["source"]),
            start=row["start"],
            end=row["end"],
            text=str(row["text"]),
            distance=row.get("distance"),
        )


def rerank_hits(
    before: list[dict[str, object]],
    ranked: list[tuple[int, float | None]],
    kept: int,
) -> None:
    banner(f"⚖ rerank  {len(before)} → {min(kept, len(ranked))}")
    if not ranked:
        emit("  (none)")
        return
    for rank, (index, score) in enumerate(ranked, start=1):
        row = before[index]
        mark = "keep" if rank <= kept else "drop"
        chunk_line(
            rank,
            chunk_id=row.get("id"),
            source=str(row["source"]),
            start=row["start"],
            end=row["end"],
            text=str(row["text"]),
            score=score,
            was=index + 1,
        )
        emit(f"      {mark}")


def graph_hits(rows: list[dict[str, object]]) -> None:
    banner(f"graph  +{len(rows)}")
    if not rows:
        emit("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        chunk_line(
            rank,
            chunk_id=row.get("id"),
            source=str(row["source"]),
            start=row["start"],
            end=row["end"],
            text=str(row["text"]),
        )


def prompt_chunks(rows: list[dict[str, object]]) -> None:
    banner(f"📝 prompt  {len(rows)} chunks")
    if not rows:
        emit("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        chunk_line(
            rank,
            chunk_id=row.get("id"),
            source=str(row["source"]),
            start=row["start"],
            end=row["end"],
            text=str(row["text"]),
        )


def answer_done(started: float, text: str | None, *, stream: bool) -> None:
    elapsed = time.monotonic() - started
    banner(f"💬 answer  {elapsed:.2f}s")
    if stream:
        emit("  stream")
        return
    emit(f"  {preview(text or '', 240)}")


def build_start(
    *,
    input_dir: str,
    package_id: str,
    revision: int,
    documents: int,
    chunk_size: int,
    chunk_overlap: int,
    passage_prefix: str,
) -> None:
    banner("📦 build --debug")
    field("input", input_dir)
    field("id", f"{package_id}  rev {revision}")
    field("documents", documents)
    field("chunk", f"size {chunk_size}  overlap {chunk_overlap}")
    field("passage", repr(passage_prefix) if passage_prefix else "(none)")


def indexed_chunks(chunks: Iterable[object]) -> None:
    rows = list(chunks)
    banner(f"✂ chunks  {len(rows)}")
    if not rows:
        emit("  (none)")
        return
    for chunk in rows:
        chunk_line(
            int(getattr(chunk, "id")),
            source=str(getattr(chunk, "source")),
            start=getattr(chunk, "start"),
            end=getattr(chunk, "end"),
            text=str(getattr(chunk, "text")),
        )


def knowledge_change(action: str, *, kept: int, incoming: int, revision: int) -> None:
    banner(f"📦 {action} --debug")
    field("kept", kept)
    field("incoming", incoming)
    field("revision", revision)
