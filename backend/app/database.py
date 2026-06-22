from __future__ import annotations

import sqlite3
import os
from pathlib import Path
from typing import Iterable

from backend.app.config import get_settings
from backend.app.models import PageRecord


def connect(database_path: Path | None = None) -> sqlite3.Connection:
    settings = get_settings()
    configured_path = (
        os.getenv("PDF_QA_INGESTION_DB_PATH")
        or os.getenv("PDF_QA_DATABASE_PATH")
        or os.getenv("PDF_QA_DB_PATH")
    )
    path = Path(configured_path) if configured_path else database_path or getattr(
        settings,
        "database_path",
        getattr(settings, "storage_path", Path("backend/data/pdf_qa.sqlite3")),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            upload_session_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS pages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            upload_session_id TEXT NOT NULL,
            document_name TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            extraction_status TEXT NOT NULL,
            raw_extracted_text TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (upload_session_id, document_name, page_number),
            FOREIGN KEY (upload_session_id)
                REFERENCES sessions(upload_session_id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            upload_session_id TEXT NOT NULL,
            document_name TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            page_range TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dim INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (upload_session_id)
                REFERENCES sessions(upload_session_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_pages_session
            ON pages(upload_session_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_session
            ON chunks(upload_session_id);
        """
    )
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts
            USING fts5(
                chunk_id UNINDEXED,
                upload_session_id UNINDEXED,
                document_name UNINDEXED,
                page_range UNINDEXED,
                text
            )
            """
        )
    except sqlite3.OperationalError:
        pass
    conn.commit()


def create_session(conn: sqlite3.Connection, upload_session_id: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO sessions(upload_session_id) VALUES (?)",
        (upload_session_id,),
    )
    conn.commit()


def replace_pages(conn: sqlite3.Connection, pages: Iterable[PageRecord]) -> None:
    rows = list(pages)
    if not rows:
        return
    for page in rows:
        create_session(conn, page.upload_session_id)
    conn.executemany(
        """
        INSERT INTO pages (
            upload_session_id,
            document_name,
            page_number,
            extraction_status,
            raw_extracted_text
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(upload_session_id, document_name, page_number)
        DO UPDATE SET
            extraction_status = excluded.extraction_status,
            raw_extracted_text = excluded.raw_extracted_text
        """,
        [
            (
                page.upload_session_id,
                page.document_name,
                page.page_number,
                page.extraction_status,
                page.raw_extracted_text,
            )
            for page in rows
        ],
    )
    conn.commit()


def list_pages(conn: sqlite3.Connection, upload_session_id: str) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            """
            SELECT upload_session_id, document_name, page_number,
                   extraction_status, raw_extracted_text
            FROM pages
            WHERE upload_session_id = ?
            ORDER BY document_name, page_number
            """,
            (upload_session_id,),
        )
    )


def reset_index(conn: sqlite3.Connection, upload_session_id: str) -> None:
    chunk_ids = [
        row["chunk_id"]
        for row in conn.execute(
            "SELECT chunk_id FROM chunks WHERE upload_session_id = ?",
            (upload_session_id,),
        )
    ]
    conn.execute("DELETE FROM chunks WHERE upload_session_id = ?", (upload_session_id,))
    if fts_available(conn):
        for chunk_id in chunk_ids:
            conn.execute("DELETE FROM chunk_fts WHERE chunk_id = ?", (chunk_id,))
    conn.commit()


def fts_available(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chunk_fts'"
    ).fetchone()
    return row is not None
