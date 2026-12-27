import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tomefile.archive import read_archive, write_archive
from tomefile.cli import app
from tomefile.database import list_chunks
from tomefile.errors import TomeError
from tomefile.gateway import create_app
from tomefile.manifest import parse_manifest
from tomefile.opening import prepare
from tomefile.pack import pack_tome
from tests.support import build_sample, fake_embed, plain_cli


def test_build_stores_top_k_and_prefixes(tmp_path: Path) -> None:
    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        return fake_embed(text)

    tome = build_sample(
        tmp_path,
        text="alpha knowledge about leave.",
        top_k=8,
        query_prefix="query: ",
        passage_prefix="passage: ",
        embed=embed,
    )
    _digest, members = read_archive(tome)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.retrieve_top_k == 8
    assert manifest.query_prefix == "query: "
    assert manifest.passage_prefix == "passage: "
    assert seen == ["passage: alpha knowledge about leave."]
    db = tmp_path / "vectors.db"
    db.write_bytes(members["knowledge/vectors.db"])
    rows = list_chunks(db)
    assert rows[0][4] == "alpha knowledge about leave."


def test_missing_prefixes_default_to_empty(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    _digest, members = read_archive(tome)
    body = json.loads(members["manifest.json"])
    del body["embedding"]["query_prefix"]
    del body["embedding"]["passage_prefix"]
    manifest = parse_manifest(json.dumps(body).encode("utf-8"))
    assert manifest.query_prefix == ""
    assert manifest.passage_prefix == ""


def test_top_k_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(TomeError, match="--top-k"):
        build_sample(tmp_path, top_k=0)


def test_build_stores_system_prompt(tmp_path: Path) -> None:
    prompt = "Контекст:\n{context}\n\nПитай: {query}"
    tome = build_sample(tmp_path, system_prompt=prompt)
    _digest, members = read_archive(tome)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.system_prompt == prompt


def test_build_rejects_system_prompt_without_placeholders(tmp_path: Path) -> None:
    with pytest.raises(TomeError, match="--system-prompt"):
        build_sample(tmp_path, system_prompt="answer from memory")


def test_gateway_embeds_the_query_prefix(tmp_path: Path) -> None:
    tome = build_sample(
        tmp_path,
        text="alpha knowledge about leave.",
        query_prefix="query: ",
        passage_prefix="passage: ",
    )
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

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return "ok"

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ok"

    client = TestClient(create_app(prepared.manifest, prepared.db_path, embed, complete, stream))
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Кога е създадена компанията?"}]},
    )
    assert response.status_code == 200
    assert seen == ["query: Кога е създадена компанията?"]


def test_pack_keeps_top_k_and_prefixes(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, top_k=6, query_prefix="query: ", passage_prefix="passage: ")
    llm = tmp_path / "chat.gguf"
    llm.write_bytes(b"chat-weights")
    output = tmp_path / "handbook-chat.tome"
    pack_tome(
        tome,
        output,
        llm=str(llm),
        chat_license="gemma",
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.retrieve_top_k == 6
    assert manifest.query_prefix == "query: "
    assert manifest.passage_prefix == "passage: "


def test_build_stores_chunk_overlap(tmp_path: Path) -> None:
    tome = build_sample(
        tmp_path,
        text="alpha knowledge about leave and more words here.",
        chunk_size=20,
        chunk_overlap=6,
    )
    _digest, members = read_archive(tome)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.chunk_size == 20
    assert manifest.chunk_overlap == 6
    db = tmp_path / "vectors.db"
    db.write_bytes(members["knowledge/vectors.db"])
    rows = list_chunks(db)
    assert len(rows) > 1
    assert rows[1][2] < rows[0][3]


def test_gateway_reranks_before_answering(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha first chunk text", encoding="utf-8")
    (docs / "b.txt").write_text("beta second chunk text", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"gguf")
    from tomefile.build import build_tome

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

    def rerank(query: str, documents: list[str], top_n: int) -> list[int]:
        ranked = sorted(range(len(documents)), key=lambda index: documents[index], reverse=True)
        return ranked[:top_n]

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return messages[0]["content"]

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ok"

    client = TestClient(
        create_app(prepared.manifest, prepared.db_path, fake_embed, complete, stream, rerank=rerank)
    )
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "alpha first chunk text"}]},
    )
    assert response.status_code == 200
    sources = response.json()["tomefile"]["sources"]
    assert len(sources) == 1
    assert sources[0]["source"] == "b.txt"


def test_pack_can_add_a_reranker(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    reranker = tmp_path / "rerank.gguf"
    reranker.write_bytes(b"rerank-weights")
    output = tmp_path / "ranked.tome"
    pack_tome(
        tome,
        output,
        llm=None,
        chat_license=None,
        reranker=str(reranker),
        rerank_id="BAAI/bge-reranker-v2-m3",
        rerank_license="apache-2.0",
        embed_reranker=True,
        rerank_candidates=12,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.rerank == "models/rerank.gguf"
    assert manifest.rerank_id == "BAAI/bge-reranker-v2-m3"
    assert manifest.retrieve_candidates == 12
    assert members["models/rerank.gguf"] == b"rerank-weights"
    prepared = prepare(
        output,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    assert prepared.rerank_path is not None
    assert prepared.rerank_path.read_bytes() == b"rerank-weights"


def test_pack_in_place_makes_a_self_contained_tome(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    chat = tmp_path / "chat.gguf"
    chat.write_bytes(b"chat-weights")
    reranker = tmp_path / "rerank.gguf"
    reranker.write_bytes(b"rerank-weights")
    pack_tome(
        tome,
        tome,
        llm=str(chat),
        chat_license="gemma",
        embed=True,
        redistributable=True,
        reranker=str(reranker),
        rerank_id="BAAI/bge-reranker-v2-m3",
        rerank_license="apache-2.0",
        embed_reranker=True,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(tome)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.chat == "models/chat.gguf"
    assert manifest.rerank == "models/rerank.gguf"
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=True,
    )
    assert prepared.chat_path is not None
    assert prepared.rerank_path is not None
    assert prepared.chat_path.read_bytes() == b"chat-weights"
    assert prepared.rerank_path.read_bytes() == b"rerank-weights"


def test_cli_build_help_lists_retrieval_flags() -> None:
    result = CliRunner().invoke(app, ["build", "--help"])
    assert result.exit_code == 0
    help_text = plain_cli(result.stdout)
    assert "--top-k" in help_text
    assert "--query-prefix" in help_text
    assert "--passage-prefix" in help_text
    assert "--chunk-size" in help_text
    assert "--chunk-overlap" in help_text
    assert "--llm" in help_text
    assert "--reranker" in help_text
    assert "--system-prompt" in help_text
    serve = CliRunner().invoke(app, ["serve", "--help"])
    assert serve.exit_code == 0
    serve_help = plain_cli(serve.stdout)
    assert "--top-k" in serve_help
    assert "--query-prefix" in serve_help
    assert "--reranker" in serve_help
    assert "--system-prompt" in serve_help
    assert "--port" in serve_help
    assert "--no-ui" in serve_help
    assert "--hybrid" in serve_help
    assert "--no-hybrid" in serve_help
    assert "--temperature" in serve_help
    assert "--max-tokens" in serve_help
    assert "--top-p" in serve_help
    assert "--sample-top-k" in serve_help
    assert "--min-score" in serve_help
    assert "--ctx-size" in serve_help


def test_cli_serve_rejects_system_prompt_without_placeholders(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    result = CliRunner().invoke(app, ["serve", str(tome), "--system-prompt", "answer from memory"])
    assert result.exit_code == 1
    assert "--system-prompt must contain {context} and {query}" in result.stderr


def test_rewritten_manifest_without_prefixes_still_opens(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    _digest, members = read_archive(tome)
    body = json.loads(members["manifest.json"])
    del body["embedding"]["query_prefix"]
    del body["embedding"]["passage_prefix"]
    members["manifest.json"] = (json.dumps(body, indent=2) + "\n").encode("utf-8")
    from tomefile.archive import checksum_document

    members["checksums.sha256"] = checksum_document(
        {name: data for name, data in members.items() if name != "checksums.sha256"}
    )
    legacy = tmp_path / "legacy.tome"
    write_archive(legacy, members)
    prepared = prepare(
        legacy,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    assert prepared.manifest.query_prefix == ""
    assert prepared.manifest.passage_prefix == ""
