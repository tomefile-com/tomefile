from pathlib import Path

from typer.testing import CliRunner

from tomefile.cli import app
from tomefile.signing import list_trusted, public_key_b64, write_sign_key


def test_sign_keygen_pubkey_and_trust(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("tomefile.cli._config_root", lambda: tmp_path / "config")
    key = tmp_path / "publisher.pem"
    runner = CliRunner()
    created = runner.invoke(app, ["sign-keygen", "--output", str(key)])
    assert created.exit_code == 0
    public = created.stdout.strip().splitlines()[-1]
    assert key.is_file()
    assert public == public_key_b64(key)

    shown = runner.invoke(app, ["pubkey", "--sign", str(key)])
    assert shown.exit_code == 0
    assert shown.stdout.strip() == public

    added = runner.invoke(app, ["trust", "add", "--signer", "com.tomefile", "--sign", str(key)])
    assert added.exit_code == 0
    listed = runner.invoke(app, ["trust", "list"])
    assert listed.exit_code == 0
    assert f"com.tomefile {public}" in listed.stdout
    assert list_trusted(tmp_path / "config") == [("com.tomefile", public)]

    removed = runner.invoke(app, ["trust", "remove", "--signer", "com.tomefile"])
    assert removed.exit_code == 0
    empty = runner.invoke(app, ["trust", "list"])
    assert "no trusted signers" in empty.stdout


def test_sign_keygen_refuses_overwrite(tmp_path: Path) -> None:
    key = tmp_path / "publisher.pem"
    write_sign_key(key)
    result = CliRunner().invoke(app, ["sign-keygen", "--output", str(key)])
    assert result.exit_code == 1
    assert "already exists" in result.stderr
