from __future__ import annotations

from collections.abc import Callable

from tomefile.errors import tome_error

AUTO_BATCH = 8


def embed_texts(
    embed: Callable[[str], list[float]],
    texts: list[str],
    *,
    batch_size: int = 0,
    task: str = "embed text",
) -> list[list[float]]:
    if batch_size < 0:
        raise tome_error(
            task,
            "--batch-size must be >= 0",
            "--batch-size 0 for auto, 1 for one text at a time, or a higher integer",
            "the embedder receives this many texts per request",
        )
    if not texts:
        return []
    many = getattr(embed, "many", None)
    if many is None or batch_size == 1:
        return [_embed_one(embed, text, task) for text in texts]
    size = AUTO_BATCH if batch_size == 0 else batch_size
    vectors: list[list[float]] = []
    index = 0
    while index < len(texts):
        batch = texts[index : index + size]
        try:
            got = many(batch)
        except Exception:
            if size == 1:
                return vectors + [_embed_one(embed, text, task) for text in texts[index:]]
            size = max(1, size // 2)
            continue
        if len(got) != len(batch):
            raise tome_error(
                task,
                "embedder returned a different number of vectors than texts",
                "one vector for every text in the batch",
                "a mismatched batch would store the wrong vectors",
            )
        for vector in got:
            if not vector:
                raise tome_error(
                    task,
                    "embedder returned an empty vector",
                    "a non-empty embedding vector",
                    "an empty vector cannot be stored in sqlite-vec",
                )
            vectors.append([float(value) for value in vector])
        index += len(batch)
    return vectors


def _embed_one(embed: Callable[[str], list[float]], text: str, task: str) -> list[float]:
    try:
        vector = embed(text)
    except Exception as exc:
        raise tome_error(
            task,
            f"embedder rejected a text: {exc}",
            "the embedding worker to return a vector for every chunk",
            "a failed chunk would leave the index incomplete",
        ) from exc
    if not vector:
        raise tome_error(
            task,
            "embedder returned an empty vector",
            "a non-empty embedding vector",
            "an empty vector cannot be stored in sqlite-vec",
        )
    return [float(value) for value in vector]
