from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tomefile.errors import TomeError
from tomefile.gateway import create_app
from tomefile.opening import prepare
from tomefile.sampling import cli_sampling, parse_sampling
from tests.support import build_sample, fake_embed


def test_parse_sampling_reads_openai_fields() -> None:
    parsed = parse_sampling(
        {
            "temperature": 0,
            "max_tokens": 128,
            "top_p": 0.9,
            "min_p": 0.05,
            "top_k": 40,
            "seed": 7,
            "repeat_penalty": 1.1,
        }
    )
    assert parsed["temperature"] == 0
    assert parsed["max_tokens"] == 128
    assert parsed["top_p"] == 0.9
    assert parsed["top_k"] == 40
    assert parsed["seed"] == 7


def test_parse_sampling_accepts_n_predict_alias() -> None:
    parsed = parse_sampling({"n_predict": 64})
    assert parsed == {"max_tokens": 64}


def test_parse_sampling_rejects_bad_temperature() -> None:
    with pytest.raises(Exception, match="temperature"):
        parse_sampling({"temperature": "hot"})


def test_cli_sampling_rejects_negative_max_tokens() -> None:
    with pytest.raises(TomeError, match="--max-tokens"):
        cli_sampling(
            temperature=None,
            max_tokens=0,
            top_p=None,
            min_p=None,
            sample_top_k=None,
            seed=None,
            repeat_penalty=None,
            presence_penalty=None,
            frequency_penalty=None,
        )


def test_gateway_forwards_request_sampling_over_defaults(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    seen: list[dict] = []

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        seen.append(sampling)
        return "ok"

    def stream(messages: list[dict[str, str]], sampling: dict):
        seen.append(sampling)
        yield "ok"

    client = TestClient(
        create_app(
            prepared.manifest,
            prepared.db_path,
            fake_embed,
            complete,
            stream,
            sampling={"temperature": 0.1, "max_tokens": 80, "top_p": 0.8},
        )
    )
    status = client.get("/api/status")
    assert status.json()["sampling"]["temperature"] == 0.1
    response = client.post(
        "/v1/chat/completions",
        json={
            "temperature": 0,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "alpha knowledge about leave."}],
        },
    )
    assert response.status_code == 200
    assert seen[0]["temperature"] == 0
    assert seen[0]["max_tokens"] == 32
    assert seen[0]["top_p"] == 0.8


def test_gateway_rejects_invalid_top_p(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        return "ok"

    def stream(messages: list[dict[str, str]], sampling: dict):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"top_p": 1.5, "messages": [{"role": "user", "content": "alpha knowledge about leave."}]},
    )
    assert response.status_code == 400
    assert "top_p" in response.json()["error"]["message"]
