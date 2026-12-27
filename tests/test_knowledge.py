from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tomefile.archive import read_archive
from tomefile.build import build_tome
from tomefile.cli import app
from tomefile.database import chunk_count, list_chunks
from tomefile.gateway import create_app
from tomefile.knowledge import add_knowledge, remove_knowledge
from tomefile.manifest import parse_manifest
from tomefile.opening import prepare
from tests.support import build_sample, fake_embed


def test_build_allows_a_model_only_tome(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = tmp_path / "base.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.base",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.dimensions == 8
    db = tmp_path / "vectors.db"
    db.write_bytes(members["knowledge/vectors.db"])
    assert chunk_count(db) == 0


def test_empty_tome_answers_without_retrieval(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = tmp_path / "base.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.base",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
    )
    prepared = prepare(
        output,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )

    def embed(_text: str) -> list[float]:
        raise AssertionError("empty knowledge must not embed the query")

    seen: list[list[dict[str, str]]] = []

    def complete(messages: list[dict[str, str]], sampling: dict) -> str:
        seen.append(messages)
        return "base model"

    def stream(messages: list[dict[str, str]], sampling: dict):
        yield "base model"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "base model"
    assert body["tomefile"]["rag"] is False
    assert body["tomefile"]["sources"] == []
    assert seen[0][0]["content"].startswith("Answer the question.")
    assert "Context:" not in seen[0][0]["content"]


def test_add_warns_only_when_graph_rows_exist(tmp_path: Path, capsys) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    extra = tmp_path / "note.md"
    extra.write_text("beta knowledge about badges.", encoding="utf-8")
    add_knowledge(
        tome,
        extra,
        tmp_path / "plain.tome",
        embed=fake_embed,
        config_root=tmp_path / "config",
    )
    assert "graph tables were cleared" not in capsys.readouterr().err

    from tomefile.graph import install_graph

    graph = tmp_path / "graph.json"
    graph.write_text(
        '{"nodes":[{"id":1,"label":"alpha","kind":"topic","chunk_id":1}],"edges":[]}',
        encoding="utf-8",
    )
    linked = tmp_path / "linked.tome"
    install_graph(tome, graph, linked, tmp_path / "config")
    add_knowledge(
        linked,
        extra,
        tmp_path / "cleared.tome",
        embed=fake_embed,
        config_root=tmp_path / "config",
    )
    assert "graph tables were cleared" in capsys.readouterr().err


def test_add_embeds_only_new_chunks(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    extra = tmp_path / "note.md"
    extra.write_text("beta knowledge about badges.", encoding="utf-8")
    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        if "alpha knowledge" in text:
            raise AssertionError("kept chunks must reuse stored vectors")
        return fake_embed(text)

    add_knowledge(
        tome,
        extra,
        tmp_path / "added.tome",
        embed=embed,
        config_root=tmp_path / "config",
    )
    assert seen == ["beta knowledge about badges."]


def test_remove_does_not_need_an_embedder(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    extra = tmp_path / "note.md"
    extra.write_text("beta knowledge about badges.", encoding="utf-8")
    added = tmp_path / "added.tome"
    add_knowledge(tome, extra, added, embed=fake_embed, config_root=tmp_path / "config")
    remove_knowledge(added, "handbook.txt", tmp_path / "removed.tome", config_root=tmp_path / "config")
    _digest, members = read_archive(tmp_path / "removed.tome")
    db = tmp_path / "removed.db"
    db.write_bytes(members["knowledge/vectors.db"])
    sources = {row[1] for row in list_chunks(db)}
    assert sources == {"note.md"}


def test_add_and_remove_bump_revision(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    extra = tmp_path / "note.md"
    extra.write_text("beta knowledge about badges.", encoding="utf-8")
    added = tmp_path / "added.tome"
    revision = add_knowledge(
        tome,
        extra,
        added,
        embed=fake_embed,
        config_root=tmp_path / "config",
    )
    assert revision == 3
    _digest, members = read_archive(added)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.revision == 3
    db = tmp_path / "added.db"
    db.write_bytes(members["knowledge/vectors.db"])
    sources = {row[1] for row in list_chunks(db)}
    assert sources == {"handbook.txt", "note.md"}

    removed = tmp_path / "removed.tome"
    revision = remove_knowledge(
        added,
        "handbook.txt",
        removed,
        config_root=tmp_path / "config",
    )
    assert revision == 4
    _digest, members = read_archive(removed)
    db = tmp_path / "removed.db"
    db.write_bytes(members["knowledge/vectors.db"])
    sources = {row[1] for row in list_chunks(db)}
    assert sources == {"note.md"}


def test_omitted_revision_starts_at_one_and_then_increments(tmp_path: Path) -> None:
    from tomefile.build import next_revision

    tome = build_sample(tmp_path)
    assert next_revision(tmp_path / "missing.tome", "com.example.handbook", None) == 1
    assert next_revision(tome, "com.example.handbook", None) == 3
    assert next_revision(tome, "com.example.handbook", 9) == 9


def test_cli_help_lists_add_and_remove() -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["add", "--help"]).exit_code == 0
    assert runner.invoke(app, ["remove", "--help"]).exit_code == 0
