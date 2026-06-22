from __future__ import annotations

import re
import sqlite3
from typing import Any

from openai import OpenAI

from backend.app.config import get_settings
from backend.app.models import AnswerResponse, Citation
from backend.app.retrieval import RetrievedChunk, search_chunks


INSUFFICIENT_MESSAGE = (
    "The uploaded documents do not contain enough source-backed information "
    "to answer this question."
)


def answer_question(
    conn: sqlite3.Connection | None = None,
    upload_session_id: str | None = None,
    question: str = "",
    top_k: int = 5,
    contexts: list[dict[str, Any]] | None = None,
    context: list[dict[str, Any]] | None = None,
    documents: list[dict[str, Any]] | None = None,
    chunks: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    retrieved: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    **_: Any,
) -> AnswerResponse:
    supplied_contexts = contexts or context or documents or chunks or sources or retrieved
    if supplied_contexts is not None or conn is None or upload_session_id is None:
        return _answer_from_contexts(question, supplied_contexts or [], client=client)

    retrieved = search_chunks(conn, upload_session_id, question, top_k)
    useful = [chunk for chunk in retrieved if chunk.relevance_score >= 0.08]
    if not useful:
        return AnswerResponse(
            upload_session_id=upload_session_id,
            question=question,
            status="insufficient_evidence",
            insufficient_evidence=True,
            confidence=0.0,
            answer=INSUFFICIENT_MESSAGE,
            citations=[],
        )

    top_score = useful[0].relevance_score
    citations = _build_citations(useful)
    if top_score < 0.18:
        return AnswerResponse(
            upload_session_id=upload_session_id,
            question=question,
            status="low_confidence",
            insufficient_evidence=False,
            confidence=top_score,
            answer=(
                "The available evidence is weak, but the closest matching source says: "
                f"{_best_sentence(question, useful[0].text)}"
            ),
            citations=citations,
        )

    answer = _generate_answer(question, useful)
    return AnswerResponse(
        upload_session_id=upload_session_id,
        question=question,
        status="answered",
        insufficient_evidence=False,
        confidence=top_score,
        answer=answer,
        citations=citations,
    )


def _answer_from_contexts(
    question: str,
    contexts: list[dict[str, Any]],
    *,
    client: Any | None = None,
) -> AnswerResponse:
    if not contexts:
        return AnswerResponse(
            upload_session_id="context",
            question=question,
            status="insufficient_evidence",
            insufficient_evidence=True,
            confidence=0.0,
            answer=INSUFFICIENT_MESSAGE,
            citations=[],
        )

    if client is not None and hasattr(client, "answer"):
        try:
            result = client.answer(question, contexts)
            answer = str(result.get("answer", "")).strip()
            raw_sources = result.get("sources", [])
            citations = [
                Citation(
                    citation_id=f"C{index}",
                    chunk_id=source.get("chunk_id"),
                    document_id=source.get("doc_id"),
                    document_name=source.get("document_name") or source.get("title"),
                    page_number=source.get("page"),
                    excerpt=_excerpt(_context_text_by_chunk(contexts, source.get("chunk_id"))),
                    relevance_score=1.0,
                )
                for index, source in enumerate(raw_sources, start=1)
            ]
            if answer:
                return AnswerResponse(
                    upload_session_id="context",
                    question=question,
                    status="answered",
                    insufficient_evidence=False,
                    confidence=1.0,
                    answer=answer,
                    citations=citations,
                )
        except Exception:
            pass

    citations = [
        Citation(
            citation_id=f"C{index}",
            chunk_id=context.get("chunk_id"),
            document_id=context.get("doc_id") or context.get("document_id"),
            document_name=context.get("document_name") or context.get("title"),
            page_number=context.get("page") or context.get("page_number"),
            excerpt=_excerpt(str(context.get("text", ""))),
            relevance_score=1.0,
        )
        for index, context in enumerate(contexts, start=1)
    ]
    answer = " ".join(
        f"{_best_sentence(question, str(context.get('text', '')))} [C{index}]"
        for index, context in enumerate(contexts, start=1)
        if str(context.get("text", "")).strip()
    ).strip()
    return AnswerResponse(
        upload_session_id="context",
        question=question,
        status="answered" if answer else "insufficient_evidence",
        insufficient_evidence=not bool(answer),
        confidence=1.0 if answer else 0.0,
        answer=answer or INSUFFICIENT_MESSAGE,
        citations=citations if answer else [],
    )


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for index, chunk in enumerate(chunks, start=1):
        citations.append(
            Citation(
                citation_id=f"C{index}",
                document_name=chunk.document_name,
                source_name=chunk.document_name,
                page_number=chunk.page_number,
                page_start=chunk.page_number,
                page_end=chunk.page_number,
                page_range=chunk.page_range,
                chunk_id=chunk.chunk_id,
                excerpt=_excerpt(chunk.text),
                quote=_excerpt(chunk.text),
                relevance_score=chunk.relevance_score,
                score=chunk.relevance_score,
            )
        )
    return citations


def _generate_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    settings = get_settings()
    use_openai = settings.ai_mode in {"auto", "openai"} and bool(settings.openai_api_key)
    if use_openai:
        try:
            return _openai_answer(question, chunks)
        except Exception:
            pass
    return _extractive_answer(question, chunks)


def _openai_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    settings = get_settings()
    evidence = "\n".join(
        f"[C{index}] {chunk.document_name} {chunk.page_range}: {chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    )
    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.answer_model,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions for FluxDocs support agents. "
                    "Use only the provided evidence. Be concise. "
                    "Cite the evidence labels you used, such as [C1]. "
                    "If the evidence is insufficient, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nEvidence:\n{evidence}",
            },
        ],
    )
    content = response.choices[0].message.content
    return content.strip() if content else INSUFFICIENT_MESSAGE


def _extractive_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    top_score = chunks[0].relevance_score if chunks else 0.0
    selected: list[str] = []
    for index, chunk in enumerate(chunks[:3], start=1):
        if index > 1 and chunk.relevance_score < max(0.18, top_score * 0.65):
            continue
        passage = _best_passage(question, chunk.text)
        if passage and passage not in selected:
            selected.append(f"{passage} [C{index}]")
    if not selected:
        return INSUFFICIENT_MESSAGE
    return " ".join(selected)


def _best_passage(question: str, text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= 260:
        return normalized

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    if not sentences:
        return _excerpt(normalized, limit=260)

    question_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    best_index = max(
        range(len(sentences)),
        key=lambda index: len(
            question_terms.intersection(re.findall(r"[a-z0-9]+", sentences[index].lower()))
        ),
    )
    window = sentences[max(0, best_index - 1) : min(len(sentences), best_index + 2)]
    return _excerpt(" ".join(window), limit=260)


def _best_sentence(question: str, text: str) -> str:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if not sentences:
        return _excerpt(text)
    question_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    best = max(
        sentences,
        key=lambda sentence: len(
            question_terms.intersection(re.findall(r"[a-z0-9]+", sentence.lower()))
        ),
    )
    return best


def _excerpt(text: str, limit: int = 280) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 3].rstrip()}..."


def _context_text_by_chunk(contexts: list[dict[str, Any]], chunk_id: object) -> str:
    for context in contexts:
        if context.get("chunk_id") == chunk_id:
            return str(context.get("text", ""))
    return ""
