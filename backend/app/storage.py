from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .models import StoredChunk

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class SQLiteChunkStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    page_start INTEGER,
                    page_end INTEGER,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_provider TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(session_id, chunk_id)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_session_document
                ON chunks(session_id, document_id, ordinal)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_session_embedding_dim
                ON chunks(session_id, embedding_dim)
                """
            )
            try:
                connection.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts
                    USING fts5(chunk_id UNINDEXED, session_id UNINDEXED, text)
                    """
                )
            except sqlite3.OperationalError:
                pass

    def replace_session(self, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks WHERE session_id = ?", (session_id,))
            if self._fts_available(connection):
                connection.execute("DELETE FROM chunk_fts WHERE session_id = ?", (session_id,))

    def replace_documents(self, session_id: str, document_ids: Iterable[str]) -> None:
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        params = [session_id, *ids]
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT chunk_id FROM chunks
                WHERE session_id = ? AND document_id IN ({placeholders})
                """,
                params,
            ).fetchall()
            connection.execute(
                f"""
                DELETE FROM chunks
                WHERE session_id = ? AND document_id IN ({placeholders})
                """,
                params,
            )
            if self._fts_available(connection):
                for row in rows:
                    connection.execute(
                        "DELETE FROM chunk_fts WHERE session_id = ? AND chunk_id = ?",
                        (session_id, row["chunk_id"]),
                    )

    def upsert_chunks(self, chunks: Iterable[StoredChunk]) -> None:
        chunk_list = list(chunks)
        if not chunk_list:
            return
        with self._connect() as connection:
            fts_available = self._fts_available(connection)
            for chunk in chunk_list:
                payload = (
                    chunk.session_id,
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.source_name,
                    chunk.ordinal,
                    chunk.page_start,
                    chunk.page_end,
                    chunk.text,
                    json.dumps(chunk.embedding, separators=(",", ":")),
                    chunk.embedding_provider,
                    chunk.embedding_model,
                    len(chunk.embedding),
                    json.dumps(chunk.metadata, separators=(",", ":")),
                )
                if fts_available:
                    connection.execute(
                        "DELETE FROM chunk_fts WHERE session_id = ? AND chunk_id = ?",
                        (chunk.session_id, chunk.chunk_id),
                    )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO chunks (
                        session_id,
                        chunk_id,
                        document_id,
                        source_name,
                        ordinal,
                        page_start,
                        page_end,
                        text,
                        embedding_json,
                        embedding_provider,
                        embedding_model,
                        embedding_dim,
                        metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload,
                )
                if fts_available:
                    connection.execute(
                        """
                        INSERT INTO chunk_fts (chunk_id, session_id, text)
                        VALUES (?, ?, ?)
                        """,
                        (chunk.chunk_id, chunk.session_id, chunk.text),
                    )

    def list_chunks(self, session_id: str) -> list[StoredChunk]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE session_id = ?
                ORDER BY document_id, ordinal
                """,
                (session_id,),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def lexical_search(self, session_id: str, query: str, *, limit: int) -> dict[str, float]:
        tokens = TOKEN_RE.findall(query.lower())
        if not tokens:
            return {}
        with self._connect() as connection:
            if self._fts_available(connection):
                try:
                    fts_query = " OR ".join(dict.fromkeys(tokens[:12]))
                    rows = connection.execute(
                        """
                        SELECT chunk_id, bm25(chunk_fts) AS rank
                        FROM chunk_fts
                        WHERE chunk_fts MATCH ? AND session_id = ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_query, session_id, limit),
                    ).fetchall()
                    return {
                        row["chunk_id"]: 1.0 / (position + 1)
                        for position, row in enumerate(rows)
                    }
                except sqlite3.OperationalError:
                    pass
            rows = connection.execute(
                """
                SELECT chunk_id, text FROM chunks
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
        return self._like_scores(rows, tokens, limit)

    def session_stats(self, session_id: str) -> dict[str, int]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS chunks,
                    COUNT(DISTINCT document_id) AS documents
                FROM chunks
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return {"chunks": int(row["chunks"] or 0), "documents": int(row["documents"] or 0)}

    def _fts_available(self, connection: sqlite3.Connection) -> bool:
        row = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'chunk_fts'
            """
        ).fetchone()
        return row is not None

    def _row_to_chunk(self, row: sqlite3.Row) -> StoredChunk:
        return StoredChunk(
            session_id=row["session_id"],
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            source_name=row["source_name"],
            ordinal=row["ordinal"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            text=row["text"],
            embedding=json.loads(row["embedding_json"]),
            embedding_provider=row["embedding_provider"],
            embedding_model=row["embedding_model"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )

    def _like_scores(
        self, rows: Iterable[sqlite3.Row], tokens: list[str], limit: int
    ) -> dict[str, float]:
        scores: list[tuple[str, float]] = []
        unique_tokens = list(dict.fromkeys(tokens))
        for row in rows:
            text = row["text"].lower()
            matched = sum(1 for token in unique_tokens if token in text)
            if matched:
                scores.append((row["chunk_id"], matched / len(unique_tokens)))
        scores.sort(key=lambda item: item[1], reverse=True)
        return dict(scores[:limit])
