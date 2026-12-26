from __future__ import annotations

import zipfile
from pathlib import Path

from tomefile.errors import tome_error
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
        raise tome_error(
            f"open {path}",
            f"{path} is not a ZIP archive",
            "a .tome file written by tomefile build or pack",
            "the path is not a readable ZIP",
        ) from exc
    members: dict[str, bytes] = {}
    try:
        with archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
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
                if info.filename in members:
                    raise tome_error(
                        f"open {path}",
                        f"duplicate member {info.filename}",
                        "each member name to appear once",
                        "two copies of the same name make the archive ambiguous",
                    )
                members[info.filename] = archive.read(info)
    except zipfile.BadZipFile as exc:
        raise tome_error(
            f"open {path}",
            f"{path} is damaged: {exc}",
            "an intact .tome whose members can be read",
            "a ZIP CRC or member read failed, so the file is not safe to use",
        ) from exc
    if not members:
        raise tome_error(
            f"open {path}",
            f"{path} is empty",
            "a .tome with manifest.json, checksums.sha256, and knowledge/vectors.db",
            "an empty archive has nothing to inspect or serve",
        )
    return digest, members


def _safe_name(name: str) -> bool:
    if name == "" or name.startswith("/") or name.endswith("/"):
        return False
    parts = name.split("/")
    return ".." not in parts and "." not in parts and "" not in parts
