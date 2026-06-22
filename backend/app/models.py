from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


ExtractionStatus = Literal[
    "success",
    "success_partial",
    "blank",
    "requires_ocr",
    "unsupported_encoding",
    "failed",
]

AnswerStatus = Literal["answered", "insufficient_evidence", "low_confidence"]


class SessionResponse(BaseModel):
    upload_session_id: str


class UploadSession(BaseModel):
    upload_session_id: str
    created_at: datetime


class PageRecord(BaseModel):
    upload_session_id: str
    document_name: str
    page_number: int = Field(ge=1)
    extraction_status: ExtractionStatus
    raw_extracted_text: str
    extraction_error: str | None = None


class ExtractedPage(PageRecord):
    pass


class UploadResponse(BaseModel):
    upload_session_id: str
    pages: list[PageRecord]
    total_pages: int
    failed_documents: int


class IndexResponse(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    upload_session_id: str | None = None
    session_id: str | None = None
    indexed_chunks: int = 0
    indexed_pages: int = 0
    skipped_pages: int = 0
    documents_indexed: int = 0
    chunks_indexed: int = 0
    embedding_provider: str = "deterministic"
    embedding_model: str = "deterministic-hash"
    storage_path: str = ""


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=5, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    include_debug: bool = False


class Citation(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    citation_id: str
    document_name: str | None = None
    document_id: str | None = None
    source_name: str | None = None
    page_number: int | None = None
    page_range: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    chunk_id: str | None = None
    excerpt: str | None = None
    quote: str | None = None
    relevance_score: float | None = None
    score: float | None = None


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    upload_session_id: str
    question: str = ""
    status: AnswerStatus = "answered"
    insufficient_evidence: bool = False
    confidence: float = 0.0
    answer: str
    citations: list[Citation] = Field(default_factory=list)


class PagePayload(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    page_number: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices("page_number", "page", "page_no", "number"),
    )
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("page text cannot be empty")
        return value


class DocumentPayload(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    document_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("document_id", "doc_id", "id"),
    )
    source_name: str | None = None
    filename: str | None = None
    title: str | None = None
    text: str | None = None
    pages: list[PagePayload] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_content(self) -> "DocumentPayload":
        if not (self.text and self.text.strip()) and not self.pages:
            raise ValueError("document must include text or pages")
        if self.text is not None:
            self.text = self.text.strip()
        return self

    @property
    def display_name(self) -> str:
        return (
            self.title
            or self.source_name
            or self.filename
            or self.document_id
            or "Untitled document"
        )


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    documents: list[DocumentPayload] = Field(default_factory=list)
    text: str | None = None
    pages: list[PagePayload] = Field(default_factory=list)
    document_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("document_id", "doc_id", "id"),
    )
    source_name: str | None = None
    filename: str | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    replace: bool = True
    chunk_target_words: int | None = Field(
        default=None,
        ge=80,
        validation_alias=AliasChoices("chunk_target_words", "chunk_size"),
    )
    chunk_overlap_words: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("chunk_overlap_words", "chunk_overlap"),
    )

    @model_validator(mode="after")
    def require_indexable_content(self) -> "IndexRequest":
        has_top_level_content = bool((self.text and self.text.strip()) or self.pages)
        if not self.documents and not has_top_level_content:
            raise ValueError("index request must include documents, text, or pages")
        if self.text is not None:
            self.text = self.text.strip()
        return self

    def normalized_documents(self) -> list[DocumentPayload]:
        documents = list(self.documents)
        if (self.text and self.text.strip()) or self.pages:
            documents.append(
                DocumentPayload(
                    document_id=self.document_id,
                    source_name=self.source_name,
                    filename=self.filename,
                    title=self.title,
                    text=self.text,
                    pages=self.pages,
                    metadata=self.metadata,
                )
            )
        return documents


class StoredChunk(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    session_id: str
    chunk_id: str
    document_id: str
    source_name: str
    ordinal: int
    page_start: int | None = None
    page_end: int | None = None
    text: str
    embedding: list[float] = Field(default_factory=list)
    embedding_provider: str = "deterministic"
    embedding_model: str = "deterministic-hash"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class HitSummary(BaseModel):
    chunk_id: str
    document_id: str
    source_name: str
    page_start: int | None = None
    page_end: int | None = None
    score: float
    vector_score: float
    lexical_score: float


class QuestionResponse(BaseModel):
    session_id: str
    upload_session_id: str | None = None
    question: str
    status: AnswerStatus = "answered"
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool
    confidence: float
    answer_provider: str
    answer_model: str
    retrieval: list[HitSummary] = Field(default_factory=list)


class DocumentIngestionResponse(BaseModel):
    upload_session_id: str
    document_id: str
    document_name: str
    page_count: int = Field(..., ge=0)
    pages: list[ExtractedPage]


class SampleSessionResponse(BaseModel):
    upload_session_id: str
    created_at: datetime
    sample_documents_loaded: int
    documents: list[DocumentIngestionResponse] = Field(default_factory=list)
