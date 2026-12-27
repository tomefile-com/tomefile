from __future__ import annotations

import hashlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from tomefile.errors import tome_error
from tomefile.hashing import sha256_bytes, sha256_file
from tomefile.manifest import SHA_RE

CHECKSUMS = "checksums.sha256"
SIGNATURE = "signature.json"
EXCLUDED = {CHECKSUMS, SIGNATURE}
SMALL_MEMBERS = {
    CHECKSUMS,
    SIGNATURE,
    "manifest.json",
    "knowledge/vectors.db",
    "knowledge/vectors.db.enc",
}


@dataclass(frozen=True)
class CopiedMember:
    archive: Path
    name: str


MemberData = bytes | Path | CopiedMember


def checksum_document(members: dict[str, MemberData]) -> bytes:
    lines: list[str] = []
    names = sorted((name for name in members if name not in EXCLUDED), key=lambda name: name.encode("utf-8"))
    for name in names:
        lines.append(f"{member_digest(members[name])}  {name}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def parse_checksums(raw: bytes) -> dict[str, str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise tome_error(
            "read checksums.sha256",
            "checksums.sha256 is not UTF-8",
            "a UTF-8 checksum list with one sha256 and path per line",
            "the archive checksum file cannot be decoded",
        ) from exc
    listed: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if line == "":
            continue
        digest, separator, name = line.partition("  ")  # sha256sum: digest, two spaces, name
        if separator != "  " or SHA_RE.fullmatch(digest) is None or not _safe_name(name):
            raise tome_error(
                "read checksums.sha256",
                f"checksums.sha256 line {number} is malformed",
                "lines of the form '<sha256>  <relative-path>'",
                "a broken checksum line cannot be trusted",
            )
        if name in listed:
            raise tome_error(
                "read checksums.sha256",
                f"checksums.sha256 lists {name} twice",
                "each archive member listed once",
                "duplicate checksum lines make the file ambiguous",
            )
        listed[name] = digest
    return listed


def verify_checksums(members: dict[str, bytes]) -> bytes:
    raw = members.get(CHECKSUMS)
    if raw is None:
        raise tome_error(
            "verify the archive",
            "checksums.sha256 is missing",
            "a checksums.sha256 member that lists every other member",
            "without checksums the file cannot be checked for damage",
        )
    listed = parse_checksums(raw)
    payload = {name: data for name, data in members.items() if name not in EXCLUDED}
    if set(listed) != set(payload):
        raise tome_error(
            "verify the archive",
            "checksums.sha256 does not match the archive members",
            "checksums.sha256 to list exactly the members in the ZIP",
            "a missing or extra member means the file was changed after it was written",
        )
    for name, digest in listed.items():
        if sha256_bytes(payload[name]) != digest:
            raise tome_error(
                "verify the archive",
                f"checksum mismatch for {name}",
                f"{name} to match the sha256 recorded in checksums.sha256",
                "the member bytes changed after the archive was written",
            )
    return raw


def verify_hashes(checksums: bytes, hashes: dict[str, str]) -> bytes:
    listed = parse_checksums(checksums)
    payload = {name: digest for name, digest in hashes.items() if name not in EXCLUDED}
    if set(listed) != set(payload):
        raise tome_error(
            "verify the archive",
            "checksums.sha256 does not match the archive members",
            "checksums.sha256 to list exactly the members in the ZIP",
            "a missing or extra member means the file was changed after it was written",
        )
    for name, digest in listed.items():
        if payload[name] != digest:
            raise tome_error(
                "verify the archive",
                f"checksum mismatch for {name}",
                f"{name} to match the sha256 recorded in checksums.sha256",
                "the member bytes changed after the archive was written",
            )
    return checksums


def write_archive(path: Path, members: dict[str, MemberData]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name in sorted(members, key=lambda item: item.encode("utf-8")):
                info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))  # stable hashes
                info.compress_type = zipfile.ZIP_STORED
                info.flag_bits |= 0x800  # UTF-8 names
                info.external_attr = 0o644 << 16
                _write_member(archive, info, members[name])
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_archive(path: Path) -> tuple[str, dict[str, bytes]]:
    digest, hashes, loaded = scan_archive(path, load=None)
    missing = [name for name in hashes if name not in loaded]
    if missing:
        raise tome_error(
            f"open {path}",
            f"{path} could not load every member",
            "a readable store-only .tome",
            "the archive scan left members unread",
        )
    return digest, loaded


def scan_archive(
    path: Path,
    *,
    load: set[str] | None = SMALL_MEMBERS,
) -> tuple[str, dict[str, str], dict[str, bytes]]:
    digest = sha256_file(path)
    archive = _open_zip(path)
    hashes: dict[str, str] = {}
    loaded: dict[str, bytes] = {}
    try:
        with archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                raise tome_error(
                    f"open {path}",
                    f"{path} is empty",
                    "a .tome with manifest.json, checksums.sha256, and knowledge/vectors.db",
                    "an empty archive has nothing to inspect or serve",
                )
            for info in infos:
                _check_info(path, info, hashes)
                hashed, data = _read_info(archive, info, keep=load is None or info.filename in load)
                hashes[info.filename] = hashed
                if data is not None:
                    loaded[info.filename] = data
    except zipfile.BadZipFile as exc:
        raise tome_error(
            f"open {path}",
            f"{path} is damaged: {exc}",
            "an intact .tome whose members can be read",
            "a ZIP CRC or member read failed, so the file is not safe to use",
        ) from exc
    return digest, hashes, loaded


def copy_member(archive_path: Path, name: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = _open_zip(archive_path)
    digest = hashlib.sha256()
    try:
        with archive:
            try:
                info = archive.getinfo(name)
            except KeyError as exc:
                raise tome_error(
                    f"open {archive_path}",
                    f"{name} is missing",
                    f"the archive to contain {name}",
                    "the requested member is not in the ZIP",
                ) from exc
            with archive.open(info, "r") as source, dest.open("wb") as target:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    target.write(block)
    except zipfile.BadZipFile as exc:
        dest.unlink(missing_ok=True)
        raise tome_error(
            f"open {archive_path}",
            f"{archive_path} is damaged: {exc}",
            "an intact .tome whose members can be read",
            "a ZIP CRC or member read failed, so the file is not safe to use",
        ) from exc
    return digest.hexdigest()


def member_digest(value: MemberData) -> str:
    if isinstance(value, bytes):
        return sha256_bytes(value)
    if isinstance(value, Path):
        return sha256_file(value)
    return _hash_member(value.archive, value.name)


def _write_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, value: MemberData) -> None:
    size = _member_size(value)
    info.file_size = size
    force_zip64 = size > zipfile.ZIP64_LIMIT
    if isinstance(value, bytes):
        archive.writestr(info, value)
        return
    if isinstance(value, Path):
        with value.open("rb") as source, archive.open(info, "w", force_zip64=force_zip64) as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        return
    source_zip = _open_zip(value.archive)
    try:
        with source_zip:
            with source_zip.open(value.name, "r") as source, archive.open(info, "w", force_zip64=force_zip64) as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
    except KeyError as exc:
        raise tome_error(
            f"open {value.archive}",
            f"{value.name} is missing",
            f"the archive to contain {value.name}",
            "the requested member is not in the ZIP",
        ) from exc


def _member_size(value: MemberData) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, Path):
        return value.stat().st_size
    archive = _open_zip(value.archive)
    try:
        with archive:
            return archive.getinfo(value.name).file_size
    except KeyError as exc:
        raise tome_error(
            f"open {value.archive}",
            f"{value.name} is missing",
            f"the archive to contain {value.name}",
            "the requested member is not in the ZIP",
        ) from exc


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise tome_error(
            f"open {path}",
            f"{path} is not a ZIP archive",
            "a .tome file written by tomefile build or pack",
            "the path is not a readable ZIP",
        ) from exc


def _check_info(path: Path, info: zipfile.ZipInfo, seen: dict[str, str]) -> None:
    if info.compress_type != zipfile.ZIP_STORED:
        raise tome_error(
            f"open {path}",
            f"{info.filename} is compressed; members must use store method",
            "every ZIP member stored without compression",
            "tomefile archives are store-only so hashes stay stable",
        )
    if not _safe_name(info.filename):
        raise tome_error(
            f"open {path}",
            f"unsafe member {info.filename}",
            "relative member paths without '..' or absolute names",
            "unsafe paths could write outside the archive",
        )
    if info.filename in seen:
        raise tome_error(
            f"open {path}",
            f"duplicate member {info.filename}",
            "each member name to appear once",
            "two copies of the same name make the archive ambiguous",
        )


def _read_info(archive: zipfile.ZipFile, info: zipfile.ZipInfo, *, keep: bool) -> tuple[str, bytes | None]:
    digest = hashlib.sha256()
    kept: list[bytes] = []
    with archive.open(info, "r") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            if keep:
                kept.append(block)
    return digest.hexdigest(), (b"".join(kept) if keep else None)


def _hash_member(archive_path: Path, name: str) -> str:
    archive = _open_zip(archive_path)
    digest = hashlib.sha256()
    try:
        with archive:
            with archive.open(name, "r") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
    except KeyError as exc:
        raise tome_error(
            f"open {archive_path}",
            f"{name} is missing",
            f"the archive to contain {name}",
            "the requested member is not in the ZIP",
        ) from exc
    return digest.hexdigest()


def _safe_name(name: str) -> bool:
    if name == "" or name.startswith("/") or name.endswith("/"):
        return False
    parts = name.split("/")
    return ".." not in parts and "." not in parts and "" not in parts
