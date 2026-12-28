from __future__ import annotations

from tomefile.manifest import DEFAULT_PROMPT, EMPTY_PROMPT, NO_HITS_PROMPT, OLD_DEFAULT_PROMPT
from tomefile.metadata import format_meta

_UPGRADEABLE_PROMPTS = {
    OLD_DEFAULT_PROMPT,
    (
        "Answer using only the context. If the context does not contain the answer, "
        "say that the documents do not contain this information. "
        "If two sources disagree, prefer the one with the newer added date.\n\n"
        "Context:\n{context}\n\n"
        "Question: {query}"
    ),
}

DEFAULT_MIN_SCORE = -5.0
DEFAULT_CTX_SIZE = 8192


def active_prompt(stored: str, *, rag_on: bool, has_hits: bool = True) -> str:
    if not rag_on:
        return EMPTY_PROMPT
    if not has_hits:
        return NO_HITS_PROMPT
    if stored in _UPGRADEABLE_PROMPTS:
        return DEFAULT_PROMPT
    return stored


def retrieval_query(messages: list[dict]) -> str:
    users = [
        str(message.get("content"))
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    if len(users) >= 2:
        return users[-2].strip() + "\n" + users[-1].strip()
    return users[-1].strip() if users else ""


def format_context(rows: list[dict[str, object]]) -> str:
    blocks: list[str] = []
    for row in rows:
        header = str(row["source"])
        meta = format_meta(str(row.get("meta") or ""))
        if meta:
            header += f" | {meta}"
        added = str(row.get("added") or "")
        if added:
            header += f" | added {added}"
        blocks.append(f"[{header}]\n{row['text']}")
    return "\n\n".join(blocks)


def keep_relevant(
    rows: list[dict[str, object]],
    ranked: list[tuple[int, float | None]],
    *,
    top_k: int,
    min_score: float | None,
) -> list[dict[str, object]]:
    kept: list[dict[str, object]] = []
    for index, score in ranked:
        if min_score is not None and score is not None and score < min_score:
            continue
        kept.append(rows[index])
        if len(kept) >= top_k:
            break
    return kept


def trim_messages(
    messages: list[dict[str, str]],
    *,
    ctx_size: int,
    reserve: int,
) -> list[dict[str, str]]:
    if not messages:
        return messages
    budget = max(256, ctx_size - max(reserve, 64))
    system = messages[0]
    rest = messages[1:]
    kept: list[dict[str, str]] = []
    used = _tokens(str(system.get("content") or ""))
    for message in reversed(rest):
        cost = _tokens(str(message.get("content") or ""))
        if kept and used + cost > budget:
            break
        kept.append(message)
        used += cost
    kept.reverse()
    if rest and (not kept or kept[-1] is not rest[-1]):
        kept = [rest[-1]]
    return [system, *kept]


def _tokens(text: str) -> int:
    return max(1, (len(text) + 2) // 3)
