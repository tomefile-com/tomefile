from pathlib import Path

from fastapi.testclient import TestClient

from tomefile.gateway import create_app
from tomefile.manifest import DEFAULT_PROMPT, NO_HITS_PROMPT
from tomefile.opening import prepare
from tomefile.prompting import active_prompt, format_context, keep_relevant, retrieval_query, trim_messages
from tests.support import build_sample, fake_embed


def test_retrieval_query_keeps_the_previous_user_turn() -> None:
    query = retrieval_query(
        [
            {"role": "user", "content": "Какъв е ЕИК на дружеството?"},
            {"role": "assistant", "content": "204817365"},
            {"role": "user", "content": "А ДДС номерът?"},
        ]
    )
    assert "ЕИК" in query
    assert "ДДС" in query


def test_format_context_adds_source_and_date_without_changing_text() -> None:
    text = format_context(
        [{"source": "firma/eik-i-dds.txt", "added": "2026-12-27", "text": "ЕИК: 204817365"}]
    )
    assert text.startswith("[firma/eik-i-dds.txt | added 2026-12-27]")
    assert "ЕИК: 204817365" in text


def test_format_context_keeps_plain_header_when_metadata_is_missing() -> None:
    text = format_context([{"source": "leave.md", "text": "20 days"}])
    assert text.startswith("[leave.md]")


def test_active_prompt_uses_no_hits_when_retrieval_is_empty() -> None:
    assert active_prompt(DEFAULT_PROMPT, rag_on=True, has_hits=False) == NO_HITS_PROMPT
    assert active_prompt(DEFAULT_PROMPT, rag_on=False, has_hits=False) != NO_HITS_PROMPT


def test_keep_relevant_drops_scores_below_the_floor() -> None:
    rows = [{"text": "keep"}, {"text": "drop"}]
    kept = keep_relevant(rows, [(0, -1.2), (1, -11.0)], top_k=2, min_score=-5)
    assert [row["text"] for row in kept] == ["keep"]


def test_trim_messages_drops_old_turns_first() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old " * 400},
        {"role": "assistant", "content": "answer " * 400},
        {"role": "user", "content": "latest question"},
    ]
    trimmed = trim_messages(messages, ctx_size=512, reserve=64)
    assert trimmed[0]["role"] == "system"
    assert trimmed[-1]["content"] == "latest question"
    assert all(message["content"] != "old " * 400 for message in trimmed)


def test_follow_up_embed_sees_the_previous_question(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="ДДС номер: BG204817365")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        return fake_embed(text)

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        return "ok"

    def stream(messages: list[dict[str, str]], sampling: dict):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "Какъв е ЕИК на дружеството?"},
                {"role": "assistant", "content": "204817365"},
                {"role": "user", "content": "А ДДС номерът?"},
            ]
        },
    )
    assert response.status_code == 200
    assert seen == ["Какъв е ЕИК на дружеството?\nА ДДС номерът?"]


def test_default_prompt_tells_the_model_to_refuse_missing_facts(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    seen: list[str] = []

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        seen.append(messages[0]["content"])
        return "ok"

    def stream(messages: list[dict[str, str]], sampling: dict):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "alpha knowledge about leave."}]},
    )
    assert response.status_code == 200
    assert prepared.manifest.system_prompt == DEFAULT_PROMPT
    assert "do not contain this information" in seen[0]
    assert "added " in seen[0]


def test_rerank_threshold_can_drop_every_chunk(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )

    def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        assert all("added " not in document for document in documents)
        return [(index, -11.0) for index in range(len(documents))]

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        return messages[0]["content"]

    def stream(messages: list[dict[str, str]], sampling: dict):
        yield "ok"

    client = TestClient(
        create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream, rerank=rerank)
    )
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": " unrelated question"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tomefile"]["sources"] == []
    answer = body["choices"][0]["message"]["content"]
    assert "alpha knowledge about leave." not in answer
    assert "Context:" not in answer
    assert "do not contain this information" in answer
    assert "unrelated question" in answer
