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
from tomefile.errors import tome_error
from tomefile.signing import verify_signature


def install_graph(source: Path, graph_file: Path, output: Path, config_root: Path, key: bytes | None = None) -> None:
    if source.suffix.lower() not in {".tome", ".tbox"}:
        raise tome_error(
            "install the graph",
            "graph input must be a .tome",
            "an existing .tome",
            "graph tables are written into a tomefile archive",
        )
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "install the graph",
            "output must end in .tome",
            "--output pointing at a .tome file",
            "graph writes one archive",
        )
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
    from tomefile.crypto import lock_database, unlock_database
    from tomefile.manifest import parse_manifest

    manifest = parse_manifest(members["manifest.json"])
    database = unlock_database(members, key, encrypted=manifest.encrypted)
    with tempfile.TemporaryDirectory() as temporary:
        database_path = Path(temporary) / "vectors.db"
        database_path.write_bytes(database)
        replace_graph(database_path, nodes, edges)
        payload = {
            name: data
            for name, data in members.items()
            if name not in EXCLUDED and name not in {"knowledge/vectors.db", "knowledge/vectors.db.enc"}
        }
        payload["knowledge/vectors.db"] = database_path.read_bytes()
        if manifest.encrypted:
            if key is None:
                raise tome_error(
                    "install the graph",
                    "this .tome is encrypted and --key was not given",
                    "--key pointing at the company key file",
                    "graph tables live inside the locked knowledge database",
                )
            payload = lock_database(payload, key)
    payload[CHECKSUMS] = checksum_document(payload)
    write_archive(output, payload)


def load_graph(path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise tome_error(
            "install the graph",
            f"{path} is not UTF-8 JSON",
            "a UTF-8 JSON file with nodes and edges arrays",
            "the graph file cannot be parsed",
        ) from exc
    if not isinstance(body, dict):
        raise tome_error(
            "install the graph",
            "graph file must be an object",
            "a JSON object with nodes and edges",
            "the graph is not a list or a string",
        )
    nodes = body.get("nodes")
    edges = body.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise tome_error(
            "install the graph",
            "graph file needs nodes and edges arrays",
            "nodes and edges as JSON arrays",
            "graph install reads those two lists",
        )
    if any(not isinstance(node, dict) for node in nodes):
        raise tome_error(
            "install the graph",
            "each graph node must be an object",
            "every node to be an object with id, label, kind, and chunk_id",
            "a non-object node cannot be stored",
        )
    if any(not isinstance(edge, dict) for edge in edges):
        raise tome_error(
            "install the graph",
            "each graph edge must be an object",
            "every edge to be an object with id, src_id, dst_id, and relation",
            "a non-object edge cannot be stored",
        )
    return nodes, edges
