import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from tomefile.archive import read_archive
from tomefile.build import build_tome
from tomefile.database import has_fts, keyword_search, retrieve, search
from tomefile.gateway import create_app
from tomefile.merge import merge_tomes
from tomefile.opening import prepare
from tests.support import build_sample, fake_embed


def _build_docs(root: Path, files: dict[str, str], output_name: str = "handbook.tome") -> Path:
    docs = root / "docs"
    docs.mkdir()
    for name, text in files.items():
        (docs / name).write_text(text, encoding="utf-8")
    model = root / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = root / output_name
    build_tome(
        docs,
        output,
        package_id="com.example.handbook",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        knowledge_license="internal",
        top_k=2,
        cache_root=root / "cache",
    )
    return output


def _open(tome: Path, root: Path):
    return prepare(
        tome,
        cache_root=root / "open-cache",
        config_root=root / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )


def test_build_writes_a_keyword_index(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="ЕИК на дружеството: 204817365")
    prepared = _open(tome, tmp_path)
    assert has_fts(prepared.db_path)
    hits = keyword_search(prepared.db_path, "Какъв е ЕИК 204817365?", 3)
    assert hits
    assert "204817365" in str(hits[0]["text"])


def test_hybrid_retrieve_keeps_an_exact_identifier(tmp_path: Path) -> None:
    tome = _build_docs(
        tmp_path,
        {
            "eik.txt": "ЕИК на дружеството: 204817365",
            "leave.txt": "Служителят има 20 дни платен годишен отпуск.",
        },
    )
    prepared = _open(tome, tmp_path)
    query = "Какъв е ЕИК 204817365?"
    vector = fake_embed(query)
    vector_only = search(prepared.db_path, vector, 1)
    keyword = keyword_search(prepared.db_path, query, 1)
    rows, _used = retrieve(
        prepared.db_path,
        vector,
        1,
        use_graph=False,
        use_hybrid=True,
        query=query,
    )
    assert "204817365" not in str(vector_only[0]["text"])
    assert "204817365" in str(keyword[0]["text"])
    assert "204817365" in str(rows[0]["text"])


def test_hybrid_gateway_cites_the_identifier_chunk(tmp_path: Path) -> None:
    tome = _build_docs(
        tmp_path,
        {
            "eik.txt": "ЕИК на дружеството: 204817365",
            "leave.txt": "Служителят има 20 дни платен годишен отпуск.",
        },
    )
    prepared = _open(tome, tmp_path)

    def complete(messages: list[dict[str, str]], temperature: float | None) -> str:
        return messages[0]["content"]

    def stream(messages: list[dict[str, str]], temperature: float | None):
        yield "ok"

    client = TestClient(
        create_app(
            prepared.manifest,
            prepared.db_path,
            fake_embed,
            complete,
            stream,
            use_hybrid=True,
        )
    )
    status = client.get("/api/status")
    assert status.json()["hybrid"] is True
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Какъв е ЕИК 204817365?"}]},
    )
    assert response.status_code == 200
    body = response.json()
    sources = body["tomefile"]["sources"]
    assert any("204817365" in source["text"] for source in sources)
    assert "204817365" in body["choices"][0]["message"]["content"]


def test_old_database_without_fts_still_searches(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    prepared = _open(tome, tmp_path)
    connection = sqlite3.connect(prepared.db_path)
    try:
        connection.execute("DROP TABLE chunks_fts")
        connection.commit()
    finally:
        connection.close()
    assert not has_fts(prepared.db_path)
    assert keyword_search(prepared.db_path, "alpha", 3) == []
    rows = search(prepared.db_path, fake_embed("alpha knowledge about leave."), 1)
    assert rows[0]["text"] == "alpha knowledge about leave."
    hybrid, _used = retrieve(
        prepared.db_path,
        fake_embed("alpha knowledge about leave."),
        1,
        use_graph=False,
        use_hybrid=True,
        query="alpha",
    )
    assert hybrid[0]["text"] == "alpha knowledge about leave."


def test_merge_rebuilds_the_keyword_index(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="ЕИК на дружеството: 204817365", filename="eik.txt")
    right = build_sample(tmp_path / "right", text="bravo knowledge about pay.", filename="pay.txt")
    output = tmp_path / "all.tome"
    merge_tomes(
        left,
        right,
        output,
        package_id="com.example.all",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(output)
    db = tmp_path / "merged.db"
    db.write_bytes(members["knowledge/vectors.db"])
    assert has_fts(db)
    hits = keyword_search(db, "204817365", 3)
    assert hits
    assert "204817365" in str(hits[0]["text"])
