import json
from pathlib import Path

from tomefile.graph import install_graph
from tomefile.inspecting import inspect_archive
from tomefile.pack import pack_tome
from tests.support import build_sample


def _lines(report: str) -> set[str]:
    return set(report.splitlines())


def test_inspect_reports_counts_for_a_tome(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.\n")
    lines = _lines(inspect_archive(tome))
    assert "type: data_tome" in lines
    assert "id: com.example.handbook" in lines
    assert "revision: 2" in lines
    assert "signature: unsigned" in lines
    assert "embedding: BAAI/bge-small-en-v1.5" in lines
    assert "dimensions: 8" in lines
    assert "query_prefix: " in lines
    assert "passage_prefix: " in lines
    assert "top_k: 3" in lines
    assert "chunk_overlap: 0" in lines
    assert "rerank: none" in lines
    assert "embed: models/embed.gguf" in lines
    assert "chat: none" in lines
    assert "chunks: 1" in lines
    assert "sources: 1" in lines
    assert "characters: 29" in lines
    assert "graph_nodes: 0" in lines
    assert "graph_edges: 0" in lines
    assert "keyword_index: yes" in lines
    assert "source: handbook.txt chunks=1 characters=29" in lines
    assert any(line.startswith("member: knowledge/vectors.db ") for line in lines)


def test_inspect_counts_an_installed_graph(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    graph = tmp_path / "graph.json"
    graph.write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": 1, "label": "alpha", "kind": "topic", "chunk_id": 1},
                    {"id": 2, "label": "beta", "kind": "topic", "chunk_id": 1},
                ],
                "edges": [{"id": 1, "src_id": 1, "dst_id": 2, "relation": "see_also"}],
            }
        ),
        encoding="utf-8",
    )
    linked = tmp_path / "linked.tome"
    install_graph(tome, graph, linked, tmp_path / "config")
    lines = _lines(inspect_archive(linked))
    assert "graph_nodes: 2" in lines
    assert "graph_edges: 1" in lines
    assert "signature: unsigned" in lines


def test_inspect_reports_a_chat_reference(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    llm = tmp_path / "chat.gguf"
    llm.write_bytes(b"chat-weights")
    output = tmp_path / "handbook-chat.tome"
    pack_tome(
        tome,
        output,
        llm=str(llm),
        chat_license="apache-2.0",
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    lines = _lines(inspect_archive(output))
    assert "type: data_tome" in lines
    assert any(line.startswith("chat: reference chat.gguf ") for line in lines)
    assert "chat_license: apache-2.0 commercial=false redistribute=false attribution=true" in lines


def test_inspect_chunks_prints_stored_text(tmp_path: Path) -> None:
    text = "alpha knowledge about leave.\n"
    tome = build_sample(tmp_path, text=text)
    plain = inspect_archive(tome)
    detailed = inspect_archive(tome, chunks=True)
    assert "endchunk:" not in plain
    assert text not in plain
    assert "chunk: 1 source=handbook.txt start=0 end=29 added=" in detailed
    assert f"{text}\nendchunk: 1" in detailed


def test_inspect_names_the_signer(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, sign=True)
    lines = _lines(inspect_archive(tome))
    assert "signature: ed25519 com.example" in lines


def test_inspect_styled_report_uses_columns(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.\n")
    report = inspect_archive(tome, styled=True)
    assert "handbook.tome  rev 2  unsigned  plain" in report
    assert "  id               com.example.handbook" in report
    assert "signature: unsigned" not in report
