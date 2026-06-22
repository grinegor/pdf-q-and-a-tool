from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from backend.app.chunking import build_chunks_from_pages
from backend.app.database import fts_available, reset_index
from backend.app.embeddings import (
    EmbeddingService,
    blob_to_vector,
    cosine_similarity,
    embed_text,
    embed_texts,
    vector_to_blob,
)
from backend.app.models import HitSummary, StoredChunk
from backend.app.storage import SQLiteChunkStore


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_name: str
    page_number: int
    page_range: str
    text: str
    relevance_score: float


@dataclass(frozen=True)
class ScoredChunk:
    chunk: StoredChunk
    score: float
    vector_score: float
    lexical_score: float

    def summary(self) -> HitSummary:
        return HitSummary(
            chunk_id=self.chunk.chunk_id,
            document_id=self.chunk.document_id,
            source_name=self.chunk.source_name,
            page_start=self.chunk.page_start,
            page_end=self.chunk.page_end,
            score=round(self.score, 4),
            vector_score=round(self.vector_score, 4),
            lexical_score=round(self.lexical_score, 4),
        )


class HybridRetriever:
    def __init__(
        self,
        *,
        store: SQLiteChunkStore,
        embeddings: EmbeddingService,
        settings,
    ):
        self.store = store
        self.embeddings = embeddings
        self.settings = settings

    async def retrieve(self, session_id: str, question: str, *, top_k: int) -> list[ScoredChunk]:
        chunks = self.store.list_chunks(session_id)
        if not chunks:
            return []

        query_batch = await self.embeddings.embed_texts([question])
        query_vector = query_batch.vectors[0] if query_batch.vectors else []
        lexical_scores = self.store.lexical_search(
            session_id,
            question,
            limit=max(top_k * 4, 20),
        )
        vector_weight = getattr(self.settings, "vector_weight", 0.65)
        lexical_weight = getattr(self.settings, "lexical_weight", 0.35)
        total_weight = max(vector_weight + lexical_weight, 0.0001)

        scored: list[ScoredChunk] = []
        for chunk in chunks:
            vector_score = max(0.0, cosine_similarity(query_vector, chunk.embedding))
            lexical_score = lexical_scores.get(chunk.chunk_id, 0.0)
            score = ((vector_weight * vector_score) + (lexical_weight * lexical_score)) / total_weight
            scored.append(ScoredChunk(chunk, score, vector_score, lexical_score))

        scored.sort(
            key=lambda item: (
                item.score,
                item.lexical_score,
                item.vector_score,
                -item.chunk.ordinal,
            ),
            reverse=True,
        )
        return scored[:top_k]


def build_index(conn: sqlite3.Connection, upload_session_id: str) -> tuple[int, int, int]:
    chunks = build_chunks_from_pages(conn, upload_session_id)
    reset_index(conn, upload_session_id)
    if not chunks:
        return 0, 0, _count_skipped_pages(conn, upload_session_id)

    embeddings = embed_texts([chunk.text for chunk in chunks])
    conn.executemany(
        """
        INSERT INTO chunks (
            chunk_id,
            upload_session_id,
            document_name,
            page_number,
            page_range,
            chunk_index,
            text,
            embedding,
            embedding_dim
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                chunk.chunk_id,
                chunk.upload_session_id,
                chunk.document_name,
                chunk.page_number,
                chunk.page_range,
                chunk.chunk_index,
                chunk.text,
                vector_to_blob(embedding),
                len(embedding),
            )
            for chunk, embedding in zip(chunks, embeddings)
        ],
    )
    if fts_available(conn):
        conn.executemany(
            """
            INSERT INTO chunk_fts (
                chunk_id,
                upload_session_id,
                document_name,
                page_range,
                text
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.upload_session_id,
                    chunk.document_name,
                    chunk.page_range,
                    chunk.text,
                )
                for chunk in chunks
            ],
        )
    conn.commit()
    indexed_pages = len({(chunk.document_name, chunk.page_number) for chunk in chunks})
    return len(chunks), indexed_pages, _count_skipped_pages(conn, upload_session_id)


def search_chunks(
    conn: sqlite3.Connection, upload_session_id: str, question: str, top_k: int = 5
) -> list[RetrievedChunk]:
    rows = conn.execute(
        """
        SELECT chunk_id, document_name, page_number, page_range, text, embedding
        FROM chunks
        WHERE upload_session_id = ?
        """,
        (upload_session_id,),
    ).fetchall()
    if not rows:
        return []

    query_vector = embed_text(question)
    fts_hits = _fts_hit_ids(conn, upload_session_id, question)
    scored: list[RetrievedChunk] = []
    for row in rows:
        lexical_score = _lexical_score(question, row["text"])
        vector_score = max(0.0, cosine_similarity(query_vector, blob_to_vector(row["embedding"])))
        if lexical_score == 0.0:
            vector_score = 0.0
        fts_bonus = 0.08 if lexical_score > 0.0 and row["chunk_id"] in fts_hits else 0.0
        score = min(1.0, (0.72 * vector_score) + (0.28 * lexical_score) + fts_bonus)
        scored.append(
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_name=row["document_name"],
                page_number=row["page_number"],
                page_range=row["page_range"],
                text=row["text"],
                relevance_score=round(score, 4),
            )
        )

    scored.sort(key=lambda chunk: chunk.relevance_score, reverse=True)
    return scored[:top_k]


def _lexical_score(question: str, text: str) -> float:
    question_terms = _terms(question)
    if not question_terms:
        return 0.0
    text_terms = set(_terms(text))
    overlap = sum(1 for term in question_terms if term in text_terms)
    if len(question_terms) > 1 and overlap < 2:
        return 0.0
    return overlap / len(question_terms)


def _terms(value: str) -> list[str]:
    return [
        _normalize_term(term)
        for term in re.findall(r"[a-z0-9]+", value.lower())
        if term not in STOPWORDS and len(term) > 1
    ]


def _normalize_term(term: str) -> str:
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("s"):
        return term[:-1]
    return term


def _fts_hit_ids(
    conn: sqlite3.Connection, upload_session_id: str, question: str
) -> set[str]:
    if not fts_available(conn):
        return set()
    terms = _terms(question)[:8]
    if not terms:
        return set()
    query = " OR ".join(terms)
    try:
        rows = conn.execute(
            """
            SELECT chunk_id
            FROM chunk_fts
            WHERE upload_session_id = ?
              AND chunk_fts MATCH ?
            LIMIT 20
            """,
            (upload_session_id, query),
        ).fetchall()
    except sqlite3.OperationalError:
        return set()
    return {row["chunk_id"] for row in rows}


def _count_skipped_pages(conn: sqlite3.Connection, upload_session_id: str) -> int:
    row = conn.execute(
        """
        SELECT COUNT(*) AS count
        FROM pages
        WHERE upload_session_id = ?
          AND extraction_status NOT IN ('success', 'success_partial')
        """,
        (upload_session_id,),
    ).fetchone()
    return int(row["count"])
