from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from tomefile.chunking import Chunk
from tomefile.errors import TomeError
from tomefile.hashing import sha256_text
from tomefile.manifest import SCHEMA_VERSION


def create_database(
    path: Path,
    chunks: list[Chunk],
    vectors: list[list[float]],
    meta: dict[str, str],
) -> str:
    if not chunks or len(chunks) != len(vectors):
        raise TomeError("refusing to write an empty vector database")
    dimension = len(vectors[0])
    if dimension < 1 or any(len(vector) != dimension for vector in vectors):
        raise TomeError("embedding vectors have different lengths")
    if path.exists():
        path.unlink()
    connection = _connect(path, readonly=False)
    try:
        vec_version = _vec_version(connection)
        stored = dict(meta)
        stored["schema_version"] = SCHEMA_VERSION
        stored["vec_version"] = vec_version
        stored["dimensions"] = str(dimension)
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute(
            f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{dimension}] distance_metric=cosine)"
        )
        connection.execute(
            """
            CREATE TABLE chunks (
              id     INTEGER PRIMARY KEY,
              text   TEXT    NOT NULL,
              source TEXT    NOT NULL,
              start  INTEGER NOT NULL,
              "end"  INTEGER NOT NULL,
              sha256 TEXT    NOT NULL
            )
            """
        )
        connection.execute("CREATE TABLE tome_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO tome_meta (key, value) VALUES (?, ?)",
            list(stored.items()),
        )
        connection.executemany(
            'INSERT INTO chunks (id, text, source, start, "end", sha256) VALUES (?, ?, ?, ?, ?, ?)',
            [
                (chunk.id, chunk.text, chunk.source, chunk.start, chunk.end, sha256_text(chunk.text))
                for chunk in chunks
            ],
        )
        connection.executemany(
            "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
            [(chunk.id, _serialize(vector)) for chunk, vector in zip(chunks, vectors)],
        )
        _create_graph_tables(connection)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.commit()
    finally:
        connection.close()
    if path.with_name(path.name + "-wal").exists() or path.with_name(path.name + "-shm").exists():
        raise TomeError("refusing to package a database that still has WAL files")
    return vec_version


def read_meta(path: Path) -> dict[str, str]:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute("SELECT key, value FROM tome_meta").fetchall()
    finally:
        connection.close()
    return {key: value for key, value in rows}


def list_chunks(path: Path) -> list[tuple[int, str, int, int, str]]:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute(
            'SELECT id, source, start, "end", text FROM chunks ORDER BY id'
        ).fetchall()
    finally:
        connection.close()
    return [(int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4])) for row in rows]


def database_stats(path: Path) -> dict[str, object]:
    connection = _connect(path, readonly=True)
    try:
        chunks, characters = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(text)), 0) FROM chunks"
        ).fetchone()
        sources = connection.execute(
            """
            SELECT source, COUNT(*), COALESCE(SUM(LENGTH(text)), 0)
            FROM chunks
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()
        names = {
            row[0]
            for row in connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name IN ('graph_nodes', 'graph_edges')
                """
            )
        }
        nodes = (
            connection.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
            if "graph_nodes" in names
            else None
        )
        edges = (
            connection.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
            if "graph_edges" in names
            else None
        )
    finally:
        connection.close()
    return {
        "chunks": int(chunks),
        "characters": int(characters),
        "sources": [(row[0], int(row[1]), int(row[2])) for row in sources],
        "graph_nodes": None if nodes is None else int(nodes),
        "graph_edges": None if edges is None else int(edges),
    }


def has_graph(path: Path) -> bool:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name IN ('graph_nodes', 'graph_edges')
            """
        ).fetchall()
    finally:
        connection.close()
    return {row[0] for row in rows} == {"graph_nodes", "graph_edges"}


def replace_graph(
    path: Path,
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]],
) -> None:
    connection = _connect(path, readonly=False)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        _create_graph_tables(connection)
        known = {row[0] for row in connection.execute("SELECT id FROM chunks")}
        cleaned_nodes = [_node(node, known) for node in nodes]
        node_ids = {node[0] for node in cleaned_nodes}
        if len(node_ids) != len(cleaned_nodes):
            raise TomeError("graph node ids must be unique")
        cleaned_edges = [_edge(edge, node_ids) for edge in edges]
        connection.execute("DELETE FROM graph_edges")
        connection.execute("DELETE FROM graph_nodes")
        try:
            connection.executemany(
                "INSERT INTO graph_nodes (id, label, kind, chunk_id) VALUES (?, ?, ?, ?)",
                cleaned_nodes,
            )
            connection.executemany(
                "INSERT INTO graph_edges (id, src_id, dst_id, relation) VALUES (?, ?, ?, ?)",
                cleaned_edges,
            )
            connection.commit()
        except sqlite3.IntegrityError as exc:
            raise TomeError("graph rows are invalid") from exc
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.commit()
    finally:
        connection.close()


def retrieve(
    path: Path,
    vector: list[float],
    k: int,
    *,
    use_graph: bool,
) -> tuple[list[dict[str, object]], bool]:
    rows = search(path, vector, k)
    if not use_graph:
        return rows, False
    extra = expand_graph(path, [int(row["id"]) for row in rows], k)
    return rows + extra, bool(extra)


def expand_graph(path: Path, seed_ids: list[int], limit: int) -> list[dict[str, object]]:
    if not seed_ids or limit < 1 or not has_graph(path):
        return []
    marks = ",".join("?" * len(seed_ids))
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute(
            f"""
            SELECT c.id, c.text, c.source, c.start, c."end"
            FROM graph_edges AS e
            JOIN graph_nodes AS src ON src.id = e.src_id
            JOIN graph_nodes AS dst ON dst.id = e.dst_id
            JOIN chunks AS c ON c.id = CASE
              WHEN src.chunk_id IN ({marks}) THEN dst.chunk_id
              ELSE src.chunk_id
            END
            WHERE (src.chunk_id IN ({marks}) OR dst.chunk_id IN ({marks}))
              AND c.id NOT IN ({marks})
            GROUP BY c.id
            ORDER BY c.id
            LIMIT ?
            """,
            (*seed_ids, *seed_ids, *seed_ids, *seed_ids, limit),
        ).fetchall()
    finally:
        connection.close()
    return [
        {"id": row[0], "text": row[1], "source": row[2], "start": row[3], "end": row[4]}
        for row in rows
    ]


def search(path: Path, vector: list[float], k: int) -> list[dict[str, object]]:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute(
            """
            SELECT c.id, c.text, c.source, c.start, c."end", v.distance
            FROM vec_chunks AS v
            JOIN chunks AS c ON c.id = v.rowid
            WHERE v.embedding MATCH ?
              AND k = ?
            ORDER BY v.distance
            """,
            (_serialize(vector), k),
        ).fetchall()
    finally:
        connection.close()
    return [
        {
            "id": row[0],
            "text": row[1],
            "source": row[2],
            "start": row[3],
            "end": row[4],
            "distance": row[5],
        }
        for row in rows
    ]


def _connect(path: Path, *, readonly: bool) -> sqlite3.Connection:
    uri = path.resolve().as_uri()
    if readonly:
        uri += "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except sqlite3.Error as exc:
        raise TomeError(f"cannot open {path} with sqlite-vec") from exc
    return connection


def _create_graph_tables(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_nodes (
          id       INTEGER PRIMARY KEY,
          label    TEXT NOT NULL,
          kind     TEXT NOT NULL,
          chunk_id INTEGER NOT NULL REFERENCES chunks(id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_edges (
          id       INTEGER PRIMARY KEY,
          src_id   INTEGER NOT NULL REFERENCES graph_nodes(id),
          dst_id   INTEGER NOT NULL REFERENCES graph_nodes(id),
          relation TEXT NOT NULL
        )
        """
    )


def _node(node: dict[str, object], chunks: set[int]) -> tuple[int, str, str, int]:
    node_id = _ident(node.get("id"), "node id")
    chunk_id = _ident(node.get("chunk_id"), "chunk_id")
    label = _label(node.get("label"), "label")
    kind = _label(node.get("kind"), "kind")
    if chunk_id not in chunks:
        raise TomeError(f"graph node {node_id} points at missing chunk {chunk_id}")
    return node_id, label, kind, chunk_id


def _edge(edge: dict[str, object], nodes: set[int]) -> tuple[int, int, int, str]:
    edge_id = _ident(edge.get("id"), "edge id")
    src_id = _ident(edge.get("src_id"), "src_id")
    dst_id = _ident(edge.get("dst_id"), "dst_id")
    relation = _label(edge.get("relation"), "relation")
    if src_id not in nodes or dst_id not in nodes:
        raise TomeError(f"graph edge {edge_id} points at a missing node")
    return edge_id, src_id, dst_id, relation


def _ident(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TomeError(f"graph {field} must be a positive integer")
    return value


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise TomeError(f"graph {field} must be a non-empty string")
    return value


def _vec_version(connection: sqlite3.Connection) -> str:
    row = connection.execute("SELECT vec_version()").fetchone()
    if row is None or not row[0]:
        raise TomeError("sqlite-vec did not report a version")
    return str(row[0])


def _serialize(vector: list[float]) -> bytes:
    if not vector or not all(isinstance(value, (int, float)) for value in vector):
        raise TomeError("embedding vector is empty")
    return struct.pack(f"<{len(vector)}f", *[float(value) for value in vector])

