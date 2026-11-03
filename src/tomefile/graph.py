from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from tomefile.archive import (
    CHECKSUMS,
    EXCLUDED,
    SIGNATURE,
    checksum_document,
    read_archive,
    verify_checksums,
    write_archive,
)
from tomefile.database import replace_graph
from tomefile.errors import TomeError
from tomefile.signing import verify_signature


def install_graph(source: Path, graph_file: Path, output: Path, config_root: Path) -> None:
    if source.suffix.lower() not in {".tome", ".tbox"}:
        raise TomeError("graph input must be a .tome or a .tbox")
    if output.suffix.lower() != source.suffix.lower():
        raise TomeError("output must use the same extension as the input")
    nodes, edges = load_graph(graph_file)
    _, members = read_archive(source)
    checksums = verify_checksums(members)
    if SIGNATURE in members:
        for warning in verify_signature(
            checksums,
            members[SIGNATURE],
            config_root=config_root,
            require_trusted=False,
        ):
            print(f"warning: {warning}", file=sys.stderr)
        print("warning: dropped the input signature", file=sys.stderr)
    if "knowledge/vectors.db" not in members:
        raise TomeError("knowledge/vectors.db is missing")
    with tempfile.TemporaryDirectory() as temporary:
        database_path = Path(temporary) / "vectors.db"
        database_path.write_bytes(members["knowledge/vectors.db"])
        replace_graph(database_path, nodes, edges)
        payload = {name: data for name, data in members.items() if name not in EXCLUDED}
        payload["knowledge/vectors.db"] = database_path.read_bytes()
    payload[CHECKSUMS] = checksum_document(payload)
    write_archive(output, payload)


def load_graph(path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TomeError(f"{path} is not UTF-8 JSON") from exc
    if not isinstance(body, dict):
        raise TomeError("graph file must be an object")
    nodes = body.get("nodes")
    edges = body.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise TomeError("graph file needs nodes and edges arrays")
    if any(not isinstance(node, dict) for node in nodes):
        raise TomeError("each graph node must be an object")
    if any(not isinstance(edge, dict) for edge in edges):
        raise TomeError("each graph edge must be an object")
    return nodes, edges
