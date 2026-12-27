import base64
import json
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from typer.testing import CliRunner

from tomefile import __version__
from tomefile.archive import CopiedMember, read_archive, scan_archive, verify_checksums, write_archive
from tomefile.build import build_tome
from tomefile.cli import app
from tomefile.database import search
from tomefile.errors import TomeError
from tomefile.manifest import ModelRef, parse_manifest
from tomefile.opening import prepare
from tomefile.pack import pack_tome
from tomefile.signing import verify_signature
from tests.support import build_sample, fake_embed


def test_build_embeds_text_and_skips_other_files(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, text="alpha knowledge about leave.")
    _digest, members = read_archive(tome)
    verify_checksums(members)
    manifest = parse_manifest(members["manifest.json"])
    assert "version" not in json.loads(members["manifest.json"])
    assert manifest.type == "data_tome"
    assert manifest.name == "handbook"
    assert manifest.dimensions == 8
    assert "models/embed.gguf" in members
    assert manifest.embedding_sha256
    db = tmp_path / "vectors.db"
    db.write_bytes(members["knowledge/vectors.db"])
    rows = search(db, fake_embed("alpha knowledge about leave."), 3)
    assert rows[0]["source"] == "handbook.txt"
    assert rows[0]["text"] == "alpha knowledge about leave."


def test_second_build_references_a_cached_embedder(tmp_path: Path) -> None:
    first = tmp_path / "first"
    first.mkdir()
    build_sample(first)
    second = tmp_path / "second"
    second.mkdir()
    model = first / "embed.gguf"
    docs = second / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("beta", encoding="utf-8")
    output = second / "note.tome"
    cache = first / "cache"
    build_tome(
        docs,
        output,
        package_id="com.example.notes",
        revision=1,
        model=model,
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        cache_root=cache,
    )
    _digest, members = read_archive(output)
    manifest = parse_manifest(members["manifest.json"])
    assert isinstance(manifest.embed, ModelRef)
    assert "models/embed.gguf" not in members


def test_embed_model_flag_keeps_the_file_standalone(tmp_path: Path) -> None:
    first = tmp_path / "first"
    first.mkdir()
    build_sample(first)
    second = tmp_path / "second"
    second.mkdir()
    docs = second / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("gamma", encoding="utf-8")
    output = second / "note.tome"
    build_tome(
        docs,
        output,
        package_id="com.example.notes",
        revision=1,
        model=first / "embed.gguf",
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        embed_model=True,
        cache_root=first / "cache",
    )
    _digest, members = read_archive(output)
    assert "models/embed.gguf" in members


def test_non_redistributable_embedder_requires_the_cache(tmp_path: Path) -> None:
    with pytest.raises(TomeError, match="not redistributable"):
        build_sample(tmp_path, redistribute_embed=False)


def test_signature_round_trip_and_tamper(tmp_path: Path) -> None:
    tome = build_sample(tmp_path, sign=True)
    _digest, members = read_archive(tome)
    warnings = verify_signature(
        members["checksums.sha256"],
        members["signature.json"],
        config_root=tmp_path / "config",
        require_trusted=False,
    )
    assert warnings
    config = tmp_path / "config"
    trusted = config / "trusted"
    trusted.mkdir(parents=True)
    signer_key = Ed25519PrivateKey.generate()
    docs = tmp_path / "more"
    docs.mkdir()
    (docs / "a.txt").write_text("signed text", encoding="utf-8")
    pem = tmp_path / "known.pem"
    pem.write_bytes(signer_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    public_b64 = base64.b64encode(
        signer_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    ).decode("ascii")
    (trusted / "com.example").write_text(public_b64, encoding="utf-8")
    signed = tmp_path / "signed.tome"
    build_tome(
        docs,
        signed,
        package_id="com.example.handbook",
        revision=4,
        model=tmp_path / "embed.gguf",
        embed_id="BAAI/bge-small-en-v1.5",
        embed_license_name="mit",
        embed=fake_embed,
        sign_key=pem,
        cache_root=tmp_path / "cache",
    )
    prepared = prepare(
        signed,
        cache_root=tmp_path / "cache",
        config_root=config,
        require_signature=True,
        llm=None,
        require_chat=False,
    )
    assert prepared.manifest.revision == 4
    tampered = tmp_path / "tampered.tome"
    _digest, members = read_archive(signed)
    members["manifest.json"] = members["manifest.json"].replace(b"handbook", b"changed!")
    write_archive(tampered, members)
    with pytest.raises(TomeError, match="checksum"):
        prepare(
            tampered,
            cache_root=tmp_path / "cache2",
            config_root=config,
            require_signature=True,
            llm=None,
            require_chat=False,
        )


def test_pack_references_chat_model_unless_embed_is_allowed(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    chat = tmp_path / "Llama.gguf"
    chat.write_bytes(b"chat-weights")
    referenced = tmp_path / "bot.tome"
    pack_tome(
        tome,
        referenced,
        llm=str(chat),
        chat_license="llama3.1",
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    _digest, members = read_archive(referenced)
    manifest = parse_manifest(members["manifest.json"])
    assert manifest.type == "data_tome"
    assert manifest.chat is not None
    assert manifest.chat_license is not None
    assert manifest.chat_license.redistribute is False
    assert "models/chat.gguf" not in members
    with pytest.raises(TomeError, match="--embed requires --redistributable"):
        pack_tome(
            tome,
            tmp_path / "nope.tome",
            llm=str(chat),
            chat_license="llama3.1",
            embed=True,
            cache_root=tmp_path / "cache",
            config_root=tmp_path / "config",
        )
    embedded = tmp_path / "full.tome"
    pack_tome(
        tome,
        embedded,
        llm=f"sha256:{manifest.chat_sha256()}",
        chat_license="llama3.1",
        embed=True,
        redistributable=True,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
    )
    _digest, packed = read_archive(embedded)
    packed_manifest = parse_manifest(packed["manifest.json"])
    assert packed_manifest.chat == "models/chat.gguf"
    assert packed["models/chat.gguf"] == b"chat-weights"
    prepared = prepare(
        embedded,
        cache_root=tmp_path / "cache",
        config_root=tmp_path / "config",
        require_signature=False,
        llm=None,
        require_chat=True,
    )
    assert prepared.chat_path is not None
    assert prepared.chat_path.read_bytes() == b"chat-weights"
    with pytest.raises(TomeError, match="no chat model"):
        prepare(
            tome,
            cache_root=tmp_path / "cache",
            config_root=tmp_path / "config",
            require_signature=False,
            llm=None,
            require_chat=True,
        )


def test_cli_prints_the_package_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_tbox_suffix_is_rejected(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    boxed = tmp_path / "handbook.tbox"
    boxed.write_bytes(tome.read_bytes())
    with pytest.raises(TomeError, match="file must end in .tome"):
        prepare(
            boxed,
            cache_root=tmp_path / "cache",
            config_root=tmp_path / "config",
            require_signature=False,
            llm=None,
            require_chat=False,
        )


def test_write_archive_stores_a_member_over_the_zip64_limit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    payload = b"n" * 2048
    model = tmp_path / "chat.gguf"
    model.write_bytes(payload)
    tome = tmp_path / "large.tome"
    write_archive(tome, {"manifest.json": b"{}", "models/chat.gguf": model})
    _digest, hashes, loaded = scan_archive(tome, load={"manifest.json"})
    assert hashes["models/chat.gguf"]
    assert "models/chat.gguf" not in loaded
    with zipfile.ZipFile(tome) as archive:
        info = archive.getinfo("models/chat.gguf")
        assert info.file_size == 2048
        assert info.compress_type == zipfile.ZIP_STORED
        assert archive.read("models/chat.gguf") == payload

    copied = tmp_path / "copied.tome"
    write_archive(copied, {"models/chat.gguf": CopiedMember(tome, "models/chat.gguf")})
    with zipfile.ZipFile(copied) as archive:
        assert archive.read("models/chat.gguf") == payload


def test_compressed_member_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.tome"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", b"{}")
    with pytest.raises(TomeError, match="store method"):
        read_archive(path)


def _corrupt_member_crc(source: Path, dest: Path) -> None:
    raw = bytearray(source.read_bytes())
    marker = b"manifest.json"
    index = raw.find(marker)
    assert index > 0
    raw[index + len(marker) + 8] ^= 0xFF
    dest.write_bytes(raw)


def test_damaged_archive_crc_is_a_tome_error(tmp_path: Path) -> None:
    tome = build_sample(tmp_path)
    damaged = tmp_path / "damaged.tome"
    _corrupt_member_crc(tome, damaged)
    with pytest.raises(TomeError, match="damaged"):
        read_archive(damaged)


def test_cli_inspect_reports_a_damaged_archive_without_a_traceback(tmp_path: Path) -> None:
    from tomefile.inspecting import inspect_archive

    tome = build_sample(tmp_path)
    damaged = tmp_path / "damaged.tome"
    _corrupt_member_crc(tome, damaged)
    with pytest.raises(TomeError, match="damaged"):
        inspect_archive(damaged)
    result = CliRunner().invoke(app, ["inspect", str(damaged)])
    assert result.exit_code == 1
    assert "damaged" in result.stderr
    assert "Problem:" in result.stderr
    assert "Expected:" in result.stderr
    assert "Why:" in result.stderr
    assert "Traceback" not in result.stderr
    assert "BadZipFile" not in result.stderr
