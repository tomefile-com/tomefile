from pathlib import Path

from typer.testing import CliRunner

from tomefile.cli import app
from tomefile.errors import TomeError
from tomefile.llama import doctor, find_llama, install_llama


def test_find_llama_prefers_llama_server(tmp_path: Path, monkeypatch) -> None:
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    app_bin = tmp_path / "llama"
    app_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    app_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("tomefile.llama.cache_bin", lambda: tmp_path / "missing-cache")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert find_llama() == [str(server)]


def test_find_llama_accepts_llama_serve(tmp_path: Path, monkeypatch) -> None:
    app_bin = tmp_path / "llama"
    app_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    app_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("tomefile.llama.cache_bin", lambda: tmp_path / "missing-cache")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert find_llama() == [str(app_bin), "serve"]


def test_missing_llama_tells_you_to_install(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("tomefile.llama.cache_bin", lambda: tmp_path / "missing-cache")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr("tomefile.llama.sys.argv", [str(tmp_path / "tomefile")])
    try:
        find_llama()
    except TomeError as exc:
        text = str(exc)
    else:
        raise AssertionError("expected missing llama.cpp")
    assert "llama.cpp is not installed" in text
    assert "tomefile install-llama" in text
    assert "pip install tomefile does not install it" in text


def test_doctor_reports_missing_llama(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("tomefile.llama.cache_bin", lambda: tmp_path / "missing-cache")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr("tomefile.llama.sys.argv", [str(tmp_path / "tomefile")])
    report, code = doctor()
    assert code == 1
    assert "llama.cpp: missing" in report
    assert "tomefile install-llama" in report


def test_cli_doctor_and_install_llama_help() -> None:
    runner = CliRunner()
    doctor_help = runner.invoke(app, ["doctor", "--help"])
    install_help = runner.invoke(app, ["install-llama", "--help"])
    assert doctor_help.exit_code == 0
    assert install_help.exit_code == 0
    assert "--cuda" in install_help.stdout
    assert "--force" in install_help.stdout


def test_install_llama_stops_when_build_tools_are_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("tomefile.llama.cache_bin", lambda: tmp_path / "bin")
    monkeypatch.setattr("tomefile.llama.source_dir", lambda: tmp_path / "src")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr("tomefile.llama.sys.argv", [str(tmp_path / "tomefile")])
    try:
        install_llama()
    except TomeError as exc:
        text = str(exc)
    else:
        raise AssertionError("expected missing build tools")
    assert "git" in text
    assert "cmake" in text
