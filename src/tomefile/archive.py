from __future__ import annotations

import zipfile
from pathlib import Path

from tomefile.errors import TomeError
from tomefile.hashing import sha256_bytes, sha256_file
from tomefile.manifest import SHA_RE

CHECKSUMS = "checksums.sha256"
SIGNATURE = "signature.json"
EXCLUDED = {CHECKSUMS, SIGNATURE}


def checksum_document(members: dict[str, bytes]) -> bytes:
    lines: list[str] = []
    names = sorted((name for name in members if name not in EXCLUDED), key=lambda name: name.encode("utf-8"))
    for name in names:
        lines.append(f"{sha256_bytes(members[name])}  {name}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def parse_checksums(raw: bytes) -> dict[str, str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TomeError("checksums.sha256 is not UTF-8") from exc
    listed: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if line == "":
            continue
        digest, separator, name = line.partition("  ")  # sha256sum: digest, two spaces, name
        if separator != "  " or SHA_RE.fullmatch(digest) is None or not _safe_name(name):
            raise TomeError(f"checksums.sha256 line {number} is malformed")
        if name in listed:
            raise TomeError(f"checksums.sha256 lists {name} twice")
        listed[name] = digest
    return listed


def verify_checksums(members: dict[str, bytes]) -> bytes:
    raw = members.get(CHECKSUMS)
    if raw is None:
        raise TomeError("checksums.sha256 is missing")
    listed = parse_checksums(raw)
    payload = {name: data for name, data in members.items() if name not in EXCLUDED}
    if set(listed) != set(payload):
        raise TomeError("checksums.sha256 does not match the archive members")
    for name, digest in listed.items():
        if sha256_bytes(payload[name]) != digest:
            raise TomeError(f"checksum mismatch for {name}")
    return raw


def write_archive(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in sorted(members, key=lambda item: item.encode("utf-8")):
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))  # stable hashes
            info.compress_type = zipfile.ZIP_STORED
            info.flag_bits |= 0x800  # UTF-8 names
            info.external_attr = 0o644 << 16
            archive.writestr(info, members[name])


def read_archive(path: Path) -> tuple[str, dict[str, bytes]]:
    digest = sha256_file(path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise TomeError(f"{path} is not a ZIP archive") from exc
    members: dict[str, bytes] = {}
    with archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                raise TomeError(f"{info.filename} is compressed; members must use store method")
            if not _safe_name(info.filename):
                raise TomeError(f"unsafe member {info.filename}")
            if info.filename in members:
                raise TomeError(f"duplicate member {info.filename}")
            members[info.filename] = archive.read(info)
    if not members:
        raise TomeError(f"{path} is empty")
    return digest, members


def _safe_name(name: str) -> bool:
    if name == "" or name.startswith("/") or name.endswith("/"):
        return False
    parts = name.split("/")
    return ".." not in parts and "." not in parts and "" not in parts
