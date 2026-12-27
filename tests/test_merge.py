from pathlib import Path

import pytest
from typer.testing import CliRunner

from tomefile.archive import read_archive
from tomefile.cli import app
from tomefile.database import list_chunks
from tomefile.errors import TomeError
from tomefile.inspecting import inspect_archive
from tomefile.manifest import parse_manifest
from tomefile.merge import merge_tomes
from tests.support import build_sample, plain_cli


def _chunks(tome: Path) -> list[tuple[int, str, int, int, str]]:
    _digest, members = read_archive(tome)
    db = tome.parent / f"{tome.stem}.db"
    db.write_bytes(members["knowledge/vectors.db"])
    return list_chunks(db)


def test_merge_copies_chunks_from_both_files(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.", filename="hr.txt")
    right = build_sample(tmp_path / "right", text="bravo knowledge about pay.", filename="docs.txt")
    output = tmp_path / "all.tome"
    merge_tomes(
        left,
        right,
        output,
        package_id="com.example.all",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.id == "com.example.all"
    assert manifest.revision == 1
    assert manifest.name == "all"
    sources = {row[1] for row in _chunks(output)}
    assert sources == {"hr.txt", "docs.txt"}
    report = inspect_archive(output)
    assert "chunks: 2" in report
    assert "id: com.example.all" in report


def test_merge_rejects_the_same_source_name(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.")
    right = build_sample(tmp_path / "right", text="bravo knowledge about pay.")
    with pytest.raises(TomeError, match="handbook.txt"):
        merge_tomes(
            left,
            right,
            tmp_path / "all.tome",
            package_id="com.example.all",
            config_root=tmp_path / "config",
        )


def test_merge_prefixes_resolve_source_clashes(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.")
    right = build_sample(tmp_path / "right", text="bravo knowledge about pay.")
    output = tmp_path / "all.tome"
    merge_tomes(
        left,
        right,
        output,
        package_id="com.example.all",
        prefix_left="hr",
        prefix_right="docs",
        config_root=tmp_path / "config",
    )
    sources = {row[1] for row in _chunks(output)}
    assert sources == {"hr/handbook.txt", "docs/handbook.txt"}


def test_merge_rejects_a_different_embedder(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.", filename="hr.txt")
    right_root = tmp_path / "right"
    right_root.mkdir()
    right = build_sample(right_root, text="bravo knowledge about pay.", filename="docs.txt")
    model = right_root / "embed.gguf"
    model.write_bytes(b"other-embedder")
    from tomefile.build import build_tome
    from tests.support import fake_embed

    build_tome(
        right_root / "docs",
        right,
        package_id="com.example.handbook",
        revision=2,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=right_root / "cache",
    )
    with pytest.raises(TomeError, match="embedding sha256"):
        merge_tomes(
            left,
            right,
            tmp_path / "all.tome",
            package_id="com.example.all",
            config_root=tmp_path / "config",
        )


def test_merge_keeps_a_packed_embedder_from_either_file(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.", filename="hr.txt")
    right = build_sample(
        tmp_path / "right",
        text="bravo knowledge about pay.",
        filename="docs.txt",
        embed_model=True,
    )
    output = tmp_path / "all.tome"
    merge_tomes(
        left,
        right,
        output,
        package_id="com.example.all",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.embed == "models/embed.gguf"
    assert members["models/embed.gguf"] == b"not-a-real-gguf"


def test_cli_merge_help_lists_prefixes() -> None:
    result = CliRunner().invoke(app, ["merge", "--help"])
    assert result.exit_code == 0
    help_text = plain_cli(result.stdout)
    assert "--prefix-left" in help_text
    assert "--prefix-right" in help_text
    assert "--id" in help_text
