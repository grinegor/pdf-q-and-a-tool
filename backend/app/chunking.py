from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from backend.app.config import get_settings
from backend.app.models import DocumentPayload, StoredChunk


INDEXABLE_STATUSES = {"success", "success_partial"}


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    upload_session_id: str
    document_name: str
    page_number: int
    page_range: str
    chunk_index: int
    text: str


def build_chunks_from_pages(conn: sqlite3.Connection, upload_session_id: str) -> list[TextChunk]:
    settings = get_settings()
    rows = conn.execute(
        """
        SELECT upload_session_id, document_name, page_number, raw_extracted_text
        FROM pages
        WHERE upload_session_id = ?
          AND extraction_status IN ('success', 'success_partial')
          AND TRIM(raw_extracted_text) <> ''
        ORDER BY document_name, page_number
        """,
        (upload_session_id,),
    ).fetchall()

    chunks: list[TextChunk] = []
    for row in rows:
        for chunk_index, text in enumerate(
            chunk_text(row["raw_extracted_text"], settings.chunk_size, settings.chunk_overlap)
        ):
            chunks.append(
                TextChunk(
                    chunk_id=make_chunk_id(
                        row["upload_session_id"],
                        row["document_name"],
                        row["page_number"],
                        chunk_index,
                        text,
                    ),
                    upload_session_id=row["upload_session_id"],
                    document_name=row["document_name"],
                    page_number=row["page_number"],
                    page_range=f"p. {row['page_number']}",
                    chunk_index=chunk_index,
                    text=text,
                )
            )
    return chunks


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            sentence_boundary = normalized.rfind(". ", start, end)
            if sentence_boundary > start + int(chunk_size * 0.55):
                end = sentence_boundary + 1
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def make_chunk_id(
    upload_session_id: str,
    document_name: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> str:
    digest = hashlib.sha1(
        f"{upload_session_id}|{document_name}|{page_number}|{chunk_index}|{text}".encode(
            "utf-8"
        )
    ).hexdigest()
    return f"chk_{digest[:16]}"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _stable_id(prefix: str, *parts: str, length: int = 16) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:length]}"


def _document_text_for_id(document: DocumentPayload) -> str:
    if document.pages:
        return "\n".join(page.text for page in document.pages)
    return document.text or ""


def _word_stream(document: DocumentPayload) -> list[tuple[str, int]]:
    if document.pages:
        stream: list[tuple[str, int]] = []
        for page in sorted(document.pages, key=lambda item: item.page_number):
            for word in re.findall(r"\S+", _normalize_text(page.text)):
                stream.append((word, page.page_number))
        return stream
    return [(word, 1) for word in re.findall(r"\S+", _normalize_text(document.text or ""))]


def chunk_document(
    session_id: str,
    document: DocumentPayload,
    *,
    target_words: int,
    overlap_words: int,
) -> list[StoredChunk]:
    words = _word_stream(document)
    if not words:
        return []

    source_name = document.display_name
    document_id = document.document_id or _stable_id(
        "doc", source_name, _document_text_for_id(document)
    )
    stride = max(1, target_words - min(overlap_words, target_words - 1))
    chunks: list[StoredChunk] = []
    start = 0
    ordinal = 0
    while start < len(words):
        window = words[start : start + target_words]
        text = _normalize_text(" ".join(word for word, _page in window))
        if text:
            pages = [page for _word, page in window]
            chunks.append(
                StoredChunk(
                    session_id=session_id,
                    chunk_id=_stable_id("chunk", session_id, document_id, str(ordinal), text),
                    document_id=document_id,
                    source_name=source_name,
                    ordinal=ordinal,
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    text=text,
                    metadata={
                        "title": document.title,
                        "filename": document.filename,
                        "source_name": document.source_name,
                        "page_numbers": sorted(set(pages)),
                        "document": document.metadata,
                    },
                )
            )
            ordinal += 1
        if start + target_words >= len(words):
            break
        start += stride
    return chunks


def chunk_documents(
    session_id: str,
    documents: Iterable[DocumentPayload],
    *,
    target_words: int,
    overlap_words: int,
) -> list[StoredChunk]:
    chunks: list[StoredChunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                session_id,
                document,
                target_words=target_words,
                overlap_words=overlap_words,
            )
        )
    return chunks
