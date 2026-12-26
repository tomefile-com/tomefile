from pathlib import Path

import pytest

from tomefile.chunking import chunk_documents, chunk_text, discover_documents
from tomefile.errors import TomeError


def test_hard_cut_when_there_is_no_whitespace() -> None:
    assert chunk_text("abcdef", 3) == [(0, 3, "abc"), (3, 6, "def")]


def test_break_keeps_the_whitespace_in_the_chunk() -> None:
    pieces = chunk_text("hello world", 8)
    assert pieces == [(0, 6, "hello "), (6, 11, "world")]
    assert "".join(piece for _start, _end, piece in pieces) == "hello world"


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    pieces = chunk_text("abcdefghij", 4, overlap=2)
    assert pieces[0] == (0, 4, "abcd")
    assert pieces[1][0] == 2
    assert pieces[1][2].startswith("cd")
    assert pieces[-1][1] == 10


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(TomeError, match="overlap"):
        chunk_text("abcdef", 4, overlap=4)


def test_ids_follow_sorted_paths(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("bbb", encoding="utf-8")
    nested = tmp_path / "dir"
    nested.mkdir()
    (nested / "a.txt").write_text("aaa", encoding="utf-8")
    (tmp_path / "notes.pdf").write_bytes(b"nope")
    chunks = chunk_documents(discover_documents(tmp_path), 500)
    assert [(chunk.source, chunk.id, chunk.text) for chunk in chunks] == [
        ("b.md", 1, "bbb"),
        ("dir/a.txt", 2, "aaa"),
    ]


def test_invalid_utf8_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "bad.txt").write_bytes(b"\xff")
    with pytest.raises(TomeError, match="bad.txt"):
        discover_documents(tmp_path)


def test_markdown_table_stays_one_chunk() -> None:
    from tomefile.chunking import chunk_document

    text = (
        "Intro paragraph about prices.\n\n"
        "| Plan | Price |\n"
        "| --- | --- |\n"
        "| Start | 10 |\n"
        "| Pro | 20 |\n\n"
        "Outro after the table.\n"
    )
    pieces = chunk_document(text, 40)
    tables = [piece for _start, _end, piece in pieces if piece.lstrip().startswith("| Plan |")]
    assert len(tables) == 1
    assert "| Start | 10 |" in tables[0]
    assert "| Pro | 20 |" in tables[0]
    assert all("| Start |" not in piece or piece == tables[0] for _s, _e, piece in pieces)


def test_image_alt_and_caption_become_a_chunk() -> None:
    from tomefile.chunking import chunk_document

    text = 'Office photo: ![Sofia office](office.png "HQ lobby") end.\n'
    pieces = chunk_document(text, 500)
    entities = [piece for _start, _end, piece in pieces if piece == "Sofia office. HQ lobby"]
    assert entities == ["Sofia office. HQ lobby"]
    assert all("![Sofia office]" not in piece for _start, _end, piece in pieces)
