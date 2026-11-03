from __future__ import annotations

import os
import shutil
from pathlib import Path

from tomefile.errors import TomeError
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
            raise TomeError(f"{dest} does not match {digest}")
        return digest, dest
    if src.resolve() != dest.resolve():
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)  # different filesystem, etc.
    return digest, dest


def cache_model_bytes(data: bytes, digest: str, filename: str, cache_root: Path) -> Path:
    if sha256_bytes(data) != digest:
        raise TomeError(f"{filename} does not match {digest}")
    dest = model_path(cache_root, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _remember_name(cache_root, digest, filename)
    if dest.exists():
        if sha256_file(dest) != digest:
            raise TomeError(f"{dest} does not match {digest}")
        return dest
    dest.write_bytes(data)
    return dest


def cached_model(cache_root: Path, digest: str) -> Path | None:
    dest = model_path(cache_root, digest)
    if not dest.is_file():
        return None
    if sha256_file(dest) != digest:
        raise TomeError(f"{dest} does not match {digest}")
    return dest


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
