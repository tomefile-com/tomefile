import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tomefile.build import build_tome
from tomefile.database import expand_graph, has_graph, retrieve
from tomefile.errors import TomeError
from tomefile.gateway import create_app
from tomefile.graph import install_graph
from tomefile.opening import prepare
from tests.support import build_sample, fake_embed


def test_new_database_has_empty_graph_tables(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha")
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    assert has_graph(prepared.db_path)
    rows, used = retrieve(prepared.db_path, fake_embed("alpha"), 1, use_graph=True)
    assert used is False
    assert rows[0]["text"] == "alpha"


def test_one_hop_adds_the_linked_chunk_only_when_enabled(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha", encoding="utf-8")
    (docs / "b.txt").write_text("beta", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"gguf")
    output = tmp_path / "pair.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.pair",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
    )
    graph = tmp_path / "graph.json"
    graph.write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": 1, "label": "alpha", "kind": "topic", "chunk_id": 1},
                    {"id": 2, "label": "beta", "kind": "topic", "chunk_id": 2},
                ],
                "edges": [{"id": 1, "src_id": 1, "dst_id": 2, "relation": "see_also"}],
            }
        ),
        encoding="utf-8",
    )
    linked = tmp_path / "linked.tome"
    install_graph(output, graph, linked, tmp_path / "config")
    prepared = prepare(
        linked,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    vector = fake_embed("alpha")
    plain, used = retrieve(prepared.db_path, vector, 1, use_graph=False)
    hopped, hopped_used = retrieve(prepared.db_path, vector, 1, use_graph=True)
    assert [row["text"] for row in plain] == ["alpha"]
    assert used is False
    assert [row["text"] for row in hopped] == ["alpha", "beta"]
    assert hopped_used is True
    assert expand_graph(prepared.db_path, [1], 1)[0]["source"] == "b.txt"


def test_gateway_leaves_graph_off_unless_asked(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha", encoding="utf-8")
    (docs / "b.txt").write_text("beta", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"gguf")
    output = tmp_path / "pair.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.pair",
        revision=1,
        model=model,
        embed_id="test",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
    )
    graph = tmp_path / "graph.json"
    graph.write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": 1, "label": "alpha", "kind": "topic", "chunk_id": 1},
                    {"id": 2, "label": "beta", "kind": "topic", "chunk_id": 2},
                ],
                "edges": [{"id": 1, "src_id": 1, "dst_id": 2, "relation": "see_also"}],
            }
        ),
        encoding="utf-8",
    )
    linked = tmp_path / "linked.tome"
    install_graph(output, graph, linked, tmp_path / "config")
    prepared = prepare(
        linked,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    prepared.manifest.retrieve_top_k = 1

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return messages[0]["content"]

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield ""

    off = TestClient(
        create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream)
    )
    on = TestClient(
        create_app(
            prepared.manifest,
            prepared.db_path,
            fake_embed,
            complete,
            stream,
            use_graph=True,
        )
    )
    body = {"messages": [{"role": "user", "content": "alpha"}]}
    without = off.post("/v1/chat/completions", json=body).json()
    with_graph = on.post("/v1/chat/completions", json=body).json()
    assert "graph" not in without["tomefile"]
    assert [item["source"] for item in without["tomefile"]["sources"]] == ["a.txt"]
    assert with_graph["tomefile"]["graph"] is True
    assert [item["source"] for item in with_graph["tomefile"]["sources"]] == ["a.txt", "b.txt"]


def test_missing_chunk_is_rejected(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    graph = tmp_path / "bad.json"
    graph.write_text(
        json.dumps(
            {
                "nodes": [{"id": 1, "label": "nope", "kind": "x", "chunk_id": 99}],
                "edges": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TomeError, match="missing chunk"):
        install_graph(tome, graph, tmp_path / "out.tome", tmp_path / "config")
