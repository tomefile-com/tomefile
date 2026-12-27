from __future__ import annotations

import os
import shutil
from pathlib import Path

from tomefile.archive import copy_member
from tomefile.errors import tome_error
from tomefile.hashing import sha256_bytes, sha256_file


def model_path(cache_root: Path, digest: str) -> Path:
    return cache_root / "models" / f"{digest}.gguf"


def cache_model_file(src: Path, cache_root: Path) -> tuple[str, Path]:
    digest = sha256_file(src)
    dest = model_path(cache_root, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _remember_name(cache_root, digest, src.name)
    if dest.exists():
        if sha256_file(dest) != digest:
            raise tome_error(
                "use the model cache",
                f"{dest} does not match {digest}",
                "the cached GGUF to match its sha256 file name",
                "a mismatched cache file would load the wrong weights",
            )

        return digest, dest
    if src.resolve() != dest.resolve():
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)  # different filesystem, etc.
    return digest, dest


def cache_model_bytes(data: bytes, digest: str, filename: str, cache_root: Path) -> Path:
    if sha256_bytes(data) != digest:
        raise tome_error(
            "use the model cache",
            f"{filename} does not match {digest}",
            "the model bytes to match the declared sha256",
            "a mismatched model would retrieve or answer with the wrong weights",
        )
    dest = model_path(cache_root, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _remember_name(cache_root, digest, filename)
    if dest.exists():
        if sha256_file(dest) != digest:
            raise tome_error(
                "use the model cache",
                f"{dest} does not match {digest}",
                "the cached GGUF to match its sha256 file name",
                "a mismatched cache file would load the wrong weights",
            )

        return dest
    dest.write_bytes(data)
    return dest


def cache_model_archive(
    archive: Path,
    member: str,
    digest: str,
    filename: str,
    cache_root: Path,
) -> Path:
    dest = model_path(cache_root, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _remember_name(cache_root, digest, filename)
    if dest.exists():
        if sha256_file(dest) != digest:
            raise tome_error(
                "use the model cache",
                f"{dest} does not match {digest}",
                "the cached GGUF to match its sha256 file name",
                "a mismatched cache file would load the wrong weights",
            )
        return dest
    temporary = dest.with_name(dest.name + ".tmp")
    try:
        written = copy_member(archive, member, temporary)
        if written != digest:
            raise tome_error(
                "use the model cache",
                f"{filename} does not match {digest}",
                "the model bytes to match the declared sha256",
                "a mismatched model would retrieve or answer with the wrong weights",
            )
        temporary.replace(dest)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return dest


def cached_model(cache_root: Path, digest: str) -> Path | None:
    dest = model_path(cache_root, digest)
    if not dest.is_file():
        return None
    if sha256_file(dest) != digest:
        raise tome_error(
            "use the model cache",
            f"{dest} does not match {digest}",
            "the cached GGUF to match its sha256 file name",
            "a mismatched cache file would load the wrong weights",
        )
    return dest


def list_cached_models(cache_root: Path) -> list[dict[str, object]]:
    folder = cache_root / "models"
    if not folder.is_dir():
        return []
    rows: list[dict[str, object]] = []
    for path in sorted(folder.glob("*.gguf")):
        digest = path.stem
        rows.append(
            {
                "path": str(path),
                "name": remembered_name(cache_root, digest),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    return rows


def remembered_name(cache_root: Path, digest: str) -> str:
    path = cache_root / "models" / f"{digest}.name"
    if path.is_file():
        name = path.read_text(encoding="utf-8").strip()
        if name:
            return name
    return f"{digest}.gguf"


def _remember_name(cache_root: Path, digest: str, filename: str) -> None:
    (cache_root / "models").mkdir(parents=True, exist_ok=True)
    (cache_root / "models" / f"{digest}.name").write_text(filename + "\n", encoding="utf-8")
