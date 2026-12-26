from pathlib import Path

from fastapi.testclient import TestClient

from tomefile.gateway import create_app
from tomefile.opening import prepare
from tests.support import build_sample, fake_embed


def _app(tmp_path: Path):
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    seen: list[list[dict[str, str]]] = []

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        seen.append(messages)
        assert temperature == 0.2
        return "Use the handbook."

    def stream(messages: list[dict[str, str]], temperature: float | None):
        seen.append(messages)
        yield "Use "
        yield "the handbook."

    gateway = create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream)
    return TestClient(gateway), seen


def test_models_and_chat_cite_the_chunk(tmp_path: Path) -> None:
    client, seen = _app(tmp_path)
    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "handbook"
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ignored",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "client system"},
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "ack"},
                {"role": "user", "content": "alpha knowledge about leave."},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Use the handbook."
    assert body["tomefile"]["id"] == "com.example.handbook"
    assert body["tomefile"]["revision"] == 2
    assert body["tomefile"]["license"] == "internal"
    assert body["tomefile"]["sources"][0]["source"] == "handbook.txt"
    assert seen[0][0]["role"] == "system"
    assert "alpha knowledge about leave." in seen[0][0]["content"]
    assert seen[0][1] == {"role": "user", "content": "earlier"}
    assert all(message["content"] != "client system" for message in seen[0])


def test_missing_user_message_is_400(tmp_path: Path) -> None:
    client, _seen = _app(tmp_path)
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_custom_system_prompt_is_filled(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    prepared.manifest.system_prompt = "Контекст:\n{context}\n\nПитай: {query}"
    seen: list[list[dict[str, str]]] = []

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        seen.append(messages)
        return "ok"

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "alpha knowledge about leave."}]},
    )
    assert response.status_code == 200
    assert seen[0][0]["content"].startswith("Контекст:")
    assert "alpha knowledge about leave." in seen[0][0]["content"]
    assert "Питай: alpha knowledge about leave." in seen[0][0]["content"]


def test_stream_includes_sources_and_done(tmp_path: Path) -> None:
    client, _seen = _app(tmp_path)
    response = client.post(
        "/v1/chat/completions",
        json={"stream": True, "messages": [{"role": "user", "content": "alpha knowledge about leave."}]},
    )
    assert response.status_code == 200
    assert "tomefile" in response.text
    assert "handbook.txt" in response.text
    assert response.text.strip().endswith("data: [DONE]")
