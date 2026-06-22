from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .answers import AnswerService
from .chunking import chunk_documents
from .config import Settings, get_settings
from .embeddings import EmbeddingService
from .models import IndexRequest, IndexResponse, QuestionRequest, QuestionResponse
from .retrieval import HybridRetriever
from .storage import SQLiteChunkStore


class PdfQaBackend:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = SQLiteChunkStore(self.settings.storage_path)
        self.embeddings = EmbeddingService(self.settings)
        self.retriever = HybridRetriever(
            store=self.store,
            embeddings=self.embeddings,
            settings=self.settings,
        )
        self.answers = AnswerService(self.settings)

    async def index_session(self, session_id: str, request: IndexRequest) -> IndexResponse:
        documents = request.normalized_documents()
        target_words = request.chunk_target_words or self.settings.chunk_target_words
        overlap_words = request.chunk_overlap_words or self.settings.chunk_overlap_words
        if overlap_words >= target_words:
            overlap_words = max(0, target_words // 4)

        chunks = chunk_documents(
            session_id,
            documents,
            target_words=target_words,
            overlap_words=overlap_words,
        )
        if not chunks:
            raise ValueError("no indexable text was found")

        batch = await self.embeddings.embed_texts([chunk.text for chunk in chunks])
        embedded_chunks = [
            chunk.model_copy(
                update={
                    "embedding": vector,
                    "embedding_provider": batch.provider,
                    "embedding_model": batch.model,
                }
            )
            for chunk, vector in zip(chunks, batch.vectors, strict=True)
        ]

        if request.replace:
            self.store.replace_session(session_id)
        else:
            self.store.replace_documents(
                session_id,
                [chunk.document_id for chunk in embedded_chunks],
            )
        self.store.upsert_chunks(embedded_chunks)
        stats = self.store.session_stats(session_id)
        return IndexResponse(
            session_id=session_id,
            upload_session_id=session_id,
            documents_indexed=stats["documents"],
            chunks_indexed=stats["chunks"],
            indexed_chunks=stats["chunks"],
            embedding_provider=batch.provider,
            embedding_model=batch.model,
            storage_path=str(self.settings.storage_path),
        )

    async def answer_question(
        self, session_id: str, request: QuestionRequest
    ) -> QuestionResponse:
        top_k = request.top_k or self.settings.retrieval_top_k
        min_score = (
            self.settings.retrieval_min_score
            if request.min_score is None
            else request.min_score
        )
        hits = await self.retriever.retrieve(session_id, request.question, top_k=top_k)
        generated = await self.answers.generate(
            question=request.question,
            hits=hits,
            min_score=min_score,
        )
        retrieval = [hit.summary() for hit in hits] if request.include_debug else []
        return QuestionResponse(
            session_id=session_id,
            upload_session_id=session_id,
            question=request.question,
            status="insufficient_evidence"
            if generated.insufficient_evidence
            else "answered",
            answer=generated.answer,
            citations=generated.citations,
            insufficient_evidence=generated.insufficient_evidence,
            confidence=generated.confidence,
            answer_provider=generated.provider,
            answer_model=generated.model,
            retrieval=retrieval,
        )


def with_storage_path(settings: Settings, storage_path: str) -> Settings:
    return replace(settings, storage_path=Path(storage_path))
