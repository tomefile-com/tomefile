from __future__ import annotations

import re
import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from tomefile.chunking import Chunk
from tomefile.errors import tome_error
from tomefile.hashing import sha256_text
from tomefile.manifest import SCHEMA_VERSION


def create_database(
    path: Path,
    chunks: list[Chunk],
    vectors: list[list[float]],
    meta: dict[str, str],
    dimension: int | None = None,
) -> str:
    if len(chunks) != len(vectors):
        raise tome_error(
            "write the vector database",
            "chunk and vector counts do not match",
            "one vector for every chunk",
            "the index cannot be written from mismatched rows",
        )
    if chunks:
        dimension = len(vectors[0])
    if dimension is None or dimension < 1 or any(len(vector) != dimension for vector in vectors):
        raise tome_error(
            "write the vector database",
            "embedding vectors have different lengths",
            "every chunk vector to have the same dimension",
            "sqlite-vec stores one fixed vector size",
        )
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
              sha256 TEXT    NOT NULL,
              added  TEXT    NOT NULL DEFAULT '',
              meta   TEXT    NOT NULL DEFAULT ''
            )
            """
        )
        connection.execute("CREATE TABLE tome_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO tome_meta (key, value) VALUES (?, ?)",
            list(stored.items()),
        )
        connection.executemany(
            'INSERT INTO chunks (id, text, source, start, "end", sha256, added, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            [
                (
                    chunk.id,
                    chunk.text,
                    chunk.source,
                    chunk.start,
                    chunk.end,
                    sha256_text(chunk.text),
                    chunk.added,
                    chunk.meta,
                )
                for chunk in chunks
            ],
        )
        connection.executemany(
            "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
            [(chunk.id, _serialize(vector)) for chunk, vector in zip(chunks, vectors)],
        )
        _create_graph_tables(connection)
        _create_fts(connection)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.commit()
    finally:
        connection.close()
    if path.with_name(path.name + "-wal").exists() or path.with_name(path.name + "-shm").exists():
        raise tome_error(
            "write the vector database",
            "refusing to package a database that still has WAL files",
            "a checkpointed SQLite file with no -wal or -shm sidecar",
            "the archive must contain one self-contained vectors.db",
        )
    return vec_version


def read_meta(path: Path) -> dict[str, str]:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute("SELECT key, value FROM tome_meta").fetchall()
    finally:
        connection.close()
    return {key: value for key, value in rows}


def chunk_count(path: Path) -> int:
    connection = _connect(path, readonly=True)
    try:
        count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        connection.close()
    return int(count)


def list_chunks(path: Path) -> list[tuple[int, str, int, int, str, str, str]]:
    connection = _connect(path, readonly=True)
    try:
        added = "added" if _has_column(connection, "added") else "''"
        meta = "meta" if _has_column(connection, "meta") else "''"
        rows = connection.execute(
            f'SELECT id, source, start, "end", text, {added}, {meta} FROM chunks ORDER BY id'
        ).fetchall()
    finally:
        connection.close()
    return [
        (
            int(row[0]),
            str(row[1]),
            int(row[2]),
            int(row[3]),
            str(row[4]),
            str(row[5] or ""),
            str(row[6] or ""),
        )
        for row in rows
    ]


def list_chunk_vectors(path: Path) -> dict[int, list[float]]:
    connection = _connect(path, readonly=True)
    try:
        rows = connection.execute("SELECT rowid, embedding FROM vec_chunks").fetchall()
    finally:
        connection.close()
    vectors: dict[int, list[float]] = {}
    for rowid, blob in rows:
        if not isinstance(blob, (bytes, bytearray)) or len(blob) % 4:
            raise tome_error(
                "read the vector database",
                f"chunk {rowid} has a damaged embedding",
                "a sqlite-vec blob of float32 values",
                "add and remove reuse the stored vectors for unchanged chunks",
            )
        count = len(blob) // 4
        vectors[int(rowid)] = list(struct.unpack(f"<{count}f", blob))
    return vectors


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
                WHERE type = 'table' AND name IN ('graph_nodes', 'graph_edges', 'chunks_fts')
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
        "keyword_index": "chunks_fts" in names,
    }


def graph_row_count(path: Path) -> int:
    stats = database_stats(path)
    nodes = stats["graph_nodes"]
    edges = stats["graph_edges"]
    return (0 if nodes is None else int(nodes)) + (0 if edges is None else int(edges))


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
            raise tome_error(
            "install the graph",
            "graph node ids must be unique",
            "each node id to appear once",
            "duplicate ids make edges ambiguous",
        )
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
            raise tome_error(
            "install the graph",
            "graph rows are invalid",
            "nodes and edges that satisfy the graph table constraints",
            "SQLite rejected one of the graph rows",
        ) from exc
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
    use_hybrid: bool = False,
    query: str = "",
    keyword_fields: tuple[str, ...] = ("text", "source", "meta"),
) -> tuple[list[dict[str, object]], bool]:
    rows = search(path, vector, k)
    if use_hybrid:
        keyword = keyword_search(path, query, k, fields=keyword_fields)
        if keyword:
            rows = fuse_rrf(rows, keyword, k)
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
        added = "c.added" if _has_column(connection, "added") else "''"
        meta = "c.meta" if _has_column(connection, "meta") else "''"
        rows = connection.execute(
            f"""
            SELECT c.id, c.text, c.source, c.start, c."end", {added}, {meta}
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
        {
            "id": row[0],
            "text": row[1],
            "source": row[2],
            "start": row[3],
            "end": row[4],
            "added": str(row[5] or ""),
            "meta": str(row[6] or ""),
        }
        for row in rows
    ]


def has_fts(path: Path) -> bool:
    connection = _connect(path, readonly=True)
    try:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
        ).fetchone()
    finally:
        connection.close()
    return row is not None


def keyword_search(
    path: Path,
    query: str,
    k: int,
    fields: tuple[str, ...] = ("text", "source", "meta"),
) -> list[dict[str, object]]:
    match = fts_query(query)
    if match is None or k < 1 or not has_fts(path):
        return []
    connection = _connect(path, readonly=True)
    try:
        available = _fts_columns(connection)
        selected = tuple(field for field in fields if field in available)
        if not selected:
            return []
        if set(selected) != available:
            match = "{" + " ".join(selected) + "}: (" + match + ")"
        added = "c.added" if _has_column(connection, "added") else "''"
        meta = "c.meta" if _has_column(connection, "meta") else "''"
        rows = connection.execute(
            f"""
            SELECT c.id, c.text, c.source, c.start, c."end", bm25(chunks_fts), {added}, {meta}
            FROM chunks_fts
            JOIN chunks AS c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts)
            LIMIT ?
            """,
            (match, k),
        ).fetchall()
    except sqlite3.Error:
        return []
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
            "added": str(row[6] or ""),
            "meta": str(row[7] or ""),
        }
        for row in rows
    ]


def fuse_rrf(
    left: list[dict[str, object]],
    right: list[dict[str, object]],
    k: int,
) -> list[dict[str, object]]:
    scores: dict[int, float] = {}
    rows: dict[int, dict[str, object]] = {}
    for ranking in (left, right):
        for rank, row in enumerate(ranking, start=1):
            chunk_id = int(row["id"])
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
            rows[chunk_id] = row
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [rows[chunk_id] for chunk_id in ordered[:k]]


def fts_query(text: str) -> str | None:
    tokens = [
        token
        for token in re.findall(r"\w+", text, flags=re.UNICODE)
        if len(token) >= 3 or token.isdigit()
    ]
    if not tokens:
        return None
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append('"' + token.replace('"', '""') + '"')
        if len(unique) == 24:
            break
    return " OR ".join(unique)


def search(path: Path, vector: list[float], k: int) -> list[dict[str, object]]:
    connection = _connect(path, readonly=True)
    try:
        added = "c.added" if _has_column(connection, "added") else "''"
        meta = "c.meta" if _has_column(connection, "meta") else "''"
        rows = connection.execute(
            f"""
            SELECT c.id, c.text, c.source, c.start, c."end", v.distance, {added}, {meta}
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
            "added": str(row[6] or ""),
            "meta": str(row[7] or ""),
        }
        for row in rows
    ]


def _has_column(connection: sqlite3.Connection, name: str) -> bool:
    columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(chunks)")}
    return name in columns


def _fts_columns(connection: sqlite3.Connection) -> set[str]:
    return {str(row[1]) for row in connection.execute("PRAGMA table_info(chunks_fts)")}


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
        raise tome_error(
            "open the vector database",
            f"cannot open {path} with sqlite-vec",
            "a readable SQLite file and a working sqlite-vec extension",
            "retrieval cannot run without that database",
        ) from exc
    return connection


def _create_fts(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
          text,
          source,
          meta,
          content='chunks',
          content_rowid='id',
          tokenize='unicode61'
        )
        """
    )
    connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")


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
        raise tome_error(
            "install the graph",
            f"graph node {node_id} points at missing chunk {chunk_id}",
            "every node chunk_id to exist in chunks",
            "a node cannot point at a chunk that was never indexed",
        )
    return node_id, label, kind, chunk_id


def _edge(edge: dict[str, object], nodes: set[int]) -> tuple[int, int, int, str]:
    edge_id = _ident(edge.get("id"), "edge id")
    src_id = _ident(edge.get("src_id"), "src_id")
    dst_id = _ident(edge.get("dst_id"), "dst_id")
    relation = _label(edge.get("relation"), "relation")
    if src_id not in nodes or dst_id not in nodes:
        raise tome_error(
            "install the graph",
            f"graph edge {edge_id} points at a missing node",
            "every edge src_id and dst_id to exist in nodes",
            "an edge cannot connect nodes that were not declared",
        )
    return edge_id, src_id, dst_id, relation


def _ident(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise tome_error(
            "install the graph",
            f"graph {field} must be a positive integer",
            f"{field} as an integer >= 1",
            "graph ids and chunk ids start at 1",
        )
    return value


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise tome_error(
            "install the graph",
            f"graph {field} must be a non-empty string",
            f"{field} as a non-empty string",
            "blank labels and relations cannot be stored",
        )
    return value


def _vec_version(connection: sqlite3.Connection) -> str:
    row = connection.execute("SELECT vec_version()").fetchone()
    if row is None or not row[0]:
        raise tome_error(
            "write the vector database",
            "sqlite-vec did not report a version",
            "sqlite-vec loaded and returning vec_version()",
            "the database metadata records which vec extension wrote it",
        )
    return str(row[0])


def _serialize(vector: list[float]) -> bytes:
    if not vector or not all(isinstance(value, (int, float)) for value in vector):
        raise tome_error(
            "search the vector database",
            "embedding vector is empty",
            "a non-empty list of numbers",
            "an empty vector cannot be matched",
        )
    return struct.pack(f"<{len(vector)}f", *[float(value) for value in vector])

