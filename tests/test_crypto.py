from pathlib import Path

import pytest

from tomefile.archive import read_archive
from tomefile.build import build_tome
from tomefile.crypto import load_key, write_key
from tomefile.database import search
from tomefile.errors import TomeError
from tomefile.inspecting import inspect_archive
from tomefile.knowledge import add_knowledge
from tomefile.manifest import parse_manifest
from tomefile.opening import prepare
from tests.support import fake_embed


def _build(tmp_path: Path, key: bytes | None) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "handbook.txt").write_text("alpha knowledge about leave.", encoding="utf-8")
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"not-a-real-gguf")
    output = tmp_path / "secret.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.secret",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=tmp_path / "cache",
        key=key,
    )
    return output


def test_keygen_writes_a_private_key_file(tmp_path: Path) -> None:
    path = tmp_path / "company.key"
    write_key(path)
    assert path.read_text(encoding="utf-8").startswith("tomefile-key-v1\n")
    assert len(load_key(path)) == 32
    with pytest.raises(TomeError, match="already exists"):
        write_key(path)


def test_encrypted_tome_hides_chunk_text(tmp_path: Path) -> None:
    key_path = tmp_path / "company.key"
    write_key(key_path)
    key = load_key(key_path)
    tome = _build(tmp_path, key)
    raw = tome.read_bytes()
    assert b"alpha knowledge about leave." not in raw
    assert b"SQLite format 3" not in raw
    _digest, members = read_archive(tome)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.encrypted is True
    assert "knowledge/vectors.db" not in members
    assert "knowledge/vectors.db.enc" in members
    locked = inspect_archive(tome)
    assert "knowledge: locked" in locked
    assert "alpha knowledge about leave." not in locked
    opened = inspect_archive(tome, chunks=True, key=key)
    assert "alpha knowledge about leave." in opened


def test_encrypted_tome_needs_the_right_key(tmp_path: Path) -> None:
    key_path = tmp_path / "company.key"
    write_key(key_path)
    key = load_key(key_path)
    tome = _build(tmp_path, key)
    with pytest.raises(TomeError, match="--key was not given"):
        prepare(
            tome,
            cache_root=tmp_path / "cache",
            config_root=tmp_path / "config",
            require_signature=False,
            llm=None,
            require_chat=False,
        )
    other = tmp_path / "other.key"
    write_key(other)
    with pytest.raises(TomeError, match="does not open"):
        prepare(
            tome,
            cache_root=tmp_path / "cache-wrong",
            config_root=tmp_path / "config",
            require_signature=False,
            llm=None,
            require_chat=False,
            key=load_key(other),
        )
    prepared = prepare(
        tome,
        cache_root=tmp_path / "cache-ok",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=False,
        key=key,
    )
    rows = search(prepared.db_path, fake_embed("alpha knowledge about leave."), 1)
    assert rows[0]["text"] == "alpha knowledge about leave."


def test_add_keeps_the_file_encrypted(tmp_path: Path) -> None:
    key_path = tmp_path / "company.key"
    write_key(key_path)
    key = load_key(key_path)
    tome = _build(tmp_path, key)
    extra = tmp_path / "note.md"
    extra.write_text("beta knowledge about badges.", encoding="utf-8")
    output = tmp_path / "updated.tome"
    add_knowledge(
        tome,
        extra,
        output,
        embed=fake_embed,
        config_root=tmp_path / "config",
        key=key,
    )
    raw = output.read_bytes()
    assert b"beta knowledge about badges." not in raw
    _digest, members = read_archive(output)
    assert parse_manifest(members["manifest.json"]).encrypted is True
    assert "knowledge/vectors.db.enc" in members
