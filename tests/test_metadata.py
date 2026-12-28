from pathlib import Path

from fastapi.testclient import TestClient

from tomefile.archive import read_archive
from tomefile.build import build_tome
from tomefile.chunking import discover_documents
from tomefile.database import keyword_search, list_chunks
from tomefile.gateway import create_app
from tomefile.knowledge import add_knowledge
from tomefile.opening import prepare
from tomefile.prompting import format_context
from tests.support import fake_embed


def _build(root: Path, files: dict[str, str]) -> Path:
    docs = root / "docs"
    docs.mkdir()
    for name, text in files.items():
        path = docs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    model = root / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = root / "books.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.books",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=root / "cache",
    )
    return output


def test_front_matter_is_stripped_and_kept_on_the_chunk(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "pride.md").write_text(
        "---\ntitle: Pride and Prejudice\nauthor: Jane Austen\npage: 12\n---\n"
        "It is a truth universally acknowledged.\n",
        encoding="utf-8",
    )
    documents = discover_documents(docs)
    assert documents[0].text.startswith("It is a truth")
    assert "Pride and Prejudice" in documents[0].meta
    built = tmp_path / "build"
    built.mkdir()
    tome = _build(
        built,
        {
            "pride.md": (
                "---\ntitle: Pride and Prejudice\nauthor: Jane Austen\npage: 12\n---\n"
                "It is a truth universally acknowledged.\n"
            )
        },
    )
    _digest, members = read_archive(tome)
    db = tmp_path / "vectors.db"
    db.write_bytes(members["knowledge/vectors.db"])
    rows = list_chunks(db)
    assert rows[0][4].startswith("It is a truth")
    assert "Pride and Prejudice" not in rows[0][4]
    assert "title" in rows[0][6]


def test_sidecar_metadata_works_for_txt_and_add(tmp_path: Path) -> None:
    tome = _build(tmp_path, {"notes.txt": "plain body text about leave.\n"})
    extra = tmp_path / "contract.txt"
    extra.write_text("The supplier delivers on Monday.\n", encoding="utf-8")
    (tmp_path / "contract.txt.meta.json").write_text(
        '{"title":"Supplier contract","client":"Northstar"}',
        encoding="utf-8",
    )
    add_knowledge(
        tome,
        extra,
        tome,
        embed=fake_embed,
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(tome)
    db = tmp_path / "added.db"
    db.write_bytes(members["knowledge/vectors.db"])
    rows = {row[1]: row for row in list_chunks(db)}
    assert "Supplier contract" in rows["contract.txt"][6]
    assert "Monday" in rows["contract.txt"][4]


def test_keyword_search_can_use_metadata_only(tmp_path: Path) -> None:
    tome = _build(
        tmp_path,
        {
            "pride.md": "---\ntitle: Pride and Prejudice\n---\nThe estate is named Longbourn.\n",
            "alice.md": "---\ntitle: Alice in Wonderland\n---\nThe rabbit hole is deep.\n",
        },
    )
    prepared = prepare(
        tome,
        cache_root=tmp_path / "open-cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )
    meta_hits = keyword_search(prepared.db_path, "Prejudice", 3, fields=("meta",))
    text_hits = keyword_search(prepared.db_path, "Prejudice", 3, fields=("text",))
    assert meta_hits
    assert meta_hits[0]["source"] == "pride.md"
    assert text_hits == []


def test_format_context_prints_metadata_in_the_header() -> None:
    text = format_context(
        [
            {
                "source": "pride.md",
                "added": "2026-12-28",
                "meta": '{"author":"Jane Austen","title":"Pride and Prejudice"}',
                "text": "It is a truth universally acknowledged.",
            }
        ]
    )
    assert text.startswith("[pride.md | author Jane Austen | title Pride and Prejudice | added 2026-12-28]")


def test_gateway_returns_chunk_metadata(tmp_path: Path) -> None:
    tome = _build(
        tmp_path,
        {"pride.md": "---\ntitle: Pride and Prejudice\n---\nThe estate is named Longbourn.\n"},
    )
    prepared = prepare(
        tome,
        cache_root=tmp_path / "open-cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
    )

    def complete(messages, sampling):
        return "Longbourn"

    app = create_app(
        prepared.manifest,
        prepared.db_path,
        fake_embed,
        complete,
        lambda messages, sampling: iter(()),
        use_hybrid=True,
        keyword_fields=("meta",),
    )
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Prejudice"}]},
    )
    assert response.status_code == 200
    source = response.json()["tomefile"]["sources"][0]
    assert source["source"] == "pride.md"
    assert "Pride and Prejudice" in source["meta"]
