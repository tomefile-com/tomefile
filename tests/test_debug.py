from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tomefile.build import build_tome
from tomefile.cli import app
from tomefile.gateway import create_app
from tomefile.opening import prepare
from tests.support import build_sample, fake_embed, plain_cli


def test_cli_help_lists_debug() -> None:
    runner = CliRunner()
    for command in ("build", "serve", "add", "remove"):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0
        assert "--debug" in plain_cli(result.stdout)


def test_build_debug_prints_chunks(tmp_path: Path, capsys) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("alpha knowledge about leave.", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"gguf")
    build_tome(
        docs,
        tmp_path / "note.tome",
        package_id="com.example.note",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
        passage_prefix="passage: ",
        trace=True,
    )
    err = capsys.readouterr().err
    assert "build --debug" in err
    assert "note.md" in err
    assert "alpha knowledge about leave." in err
    assert "passage:" in err


def test_gateway_debug_prints_vector_hits_and_rerank(tmp_path: Path, capsys) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha first chunk text", encoding="utf-8")
    (docs / "b.txt").write_text("beta second chunk text", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"gguf")
    tome = tmp_path / "pair.tome"
    build_tome(
        docs,
        tome,
        package_id="com.example.pair",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
        top_k=1,
        chunk_size=500,
    )
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    prepared.manifest.retrieve_candidates = 2

    def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        ranked = sorted(range(len(documents)), key=lambda index: documents[index], reverse=True)
        return [(index, 1.0 - rank / 10) for rank, index in enumerate(ranked[:top_n])]

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return "ranked answer"

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ranked answer"

    client = TestClient(
        create_app(
            prepared.manifest,
            prepared.db_path,
            fake_embed,
            complete,
            stream,
            rerank=rerank,
            trace=True,
        )
    )
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "alpha first chunk text"}]},
    )
    assert response.status_code == 200
    assert response.json()["tomefile"]["sources"][0]["source"] == "b.txt"
    err = capsys.readouterr().err
    assert "query" in err
    assert "vector" in err
    assert "rerank" in err
    assert "prompt" in err
    assert "a.txt" in err
    assert "b.txt" in err
    assert "dist " in err
    assert "score " in err
    assert "keep" in err
    assert "drop" in err
    assert "ranked answer" in err


def test_gateway_without_debug_is_quiet(tmp_path: Path, capsys) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return "ok"

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "alpha knowledge about leave."}]},
    )
    assert response.status_code == 200
    err = capsys.readouterr().err
    assert "vector" not in err
    assert "prompt" not in err
