from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tomefile.cli import app
from tomefile.models import cache_model_file
from tomefile.studio import create_studio_app
from tests.support import build_sample, plain_cli


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_studio_app(tmp_path / "cache", tmp_path / "config"))


def test_studio_serves_the_builder_page(tmp_path: Path) -> None:
    client = _client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200
    assert "Tomefile Studio" in page.text
    assert "/api/inspect" in page.text
    assert "/api/build" in page.text
    assert "Passage prefix" in page.text
    assert "Encryption and signing" in page.text
    assert "Internal name stored in the manifest" in page.text
    assert "/api/merge" in page.text
    assert "Merge .tome" in page.text


def test_studio_lists_cached_models(tmp_path: Path) -> None:
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"embed-weights")
    cache_model_file(model, tmp_path / "cache")
    client = _client(tmp_path)
    response = client.get("/api/models")
    assert response.status_code == 200
    rows = response.json()["models"]
    assert len(rows) == 1
    assert rows[0]["name"] == "embed.gguf"
    assert rows[0]["bytes"] == len(b"embed-weights")


def test_studio_inspects_chunks(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    client = _client(tmp_path)
    response = client.post("/api/inspect", json={"path": str(tome)})
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "com.example.handbook"
    assert body["chunks"] == 1
    assert body["keyword_index"] is True
    assert body["chunk_rows"][0]["text"] == "alpha knowledge about leave."
    assert body["sources"][0]["source"] == "handbook.txt"


def test_studio_previews_the_build_command(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("alpha", encoding="utf-8")
    embedder = tmp_path / "embed.gguf"
    embedder.write_bytes(b"embed")
    client = _client(tmp_path)
    response = client.post(
        "/api/command",
        json={
            "input_dir": str(docs),
            "package_id": "com.example.handbook",
            "embedder": str(embedder),
            "embedder_id": "intfloat/multilingual-e5-small",
            "embedder_license": "mit",
            "output": str(tmp_path / "handbook.tome"),
            "embed_model": True,
            "query_prefix": "query: ",
        },
    )
    assert response.status_code == 200
    command = response.json()["command"]
    assert command.startswith("tomefile build ")
    assert "--id com.example.handbook" in command
    assert "--embed-model" in command
    assert "--query-prefix" in command


def test_studio_browse_accepts_a_file_path(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    client = _client(tmp_path)
    response = client.get("/api/fs", params={"path": str(tome)})
    assert response.status_code == 200
    names = [entry["name"] for entry in response.json()["entries"]]
    assert tome.name in names


def test_studio_merges_two_tomes(tmp_path: Path) -> None:
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    left = build_sample(tmp_path / "left", text="alpha knowledge about leave.", filename="hr.txt")
    right = build_sample(tmp_path / "right", text="bravo knowledge about pay.", filename="docs.txt")
    output = tmp_path / "all.tome"
    client = _client(tmp_path)
    preview = client.post(
        "/api/merge-command",
        json={
            "left": str(left),
            "right": str(right),
            "package_id": "com.example.all",
            "output": str(output),
        },
    )
    assert preview.status_code == 200
    assert preview.json()["command"].startswith("tomefile merge ")
    response = client.post(
        "/api/merge",
        json={
            "left": str(left),
            "right": str(right),
            "package_id": "com.example.all",
            "output": str(output),
        },
    )
    assert response.status_code == 200
    inspected = client.post("/api/inspect", json={"path": str(output)})
    assert inspected.status_code == 200
    assert inspected.json()["chunks"] == 2
    assert {row["source"] for row in inspected.json()["sources"]} == {"hr.txt", "docs.txt"}


def test_studio_help_lists_port() -> None:
    result = CliRunner().invoke(app, ["studio", "--help"])
    assert result.exit_code == 0
    assert "--port" in plain_cli(result.stdout)
