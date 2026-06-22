from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture()
def client(tmp_path, monkeypatch) -> Iterator[Any]:
    monkeypatch.setenv("PDF_QA_AI_MODE", "test")
    monkeypatch.setenv("FLUXDOCS_AI_MODE", "test")
    monkeypatch.setenv("PDF_QA_DATABASE_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("FLUXDOCS_DATABASE_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS", "1")
    monkeypatch.setenv("PDF_QA_FORCE_DETERMINISTIC_ANSWERS", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    from fastapi.testclient import TestClient

    from backend.app.main import app

    with TestClient(app) as test_client:
        yield test_client


SAMPLE_DATA_DIR = ROOT_DIR / "sample_data"
SAMPLE_ROWS_PATH = SAMPLE_DATA_DIR / "sample_rows.jsonl"
SAMPLE_QUERIES_PATH = SAMPLE_DATA_DIR / "sample_queries.json"


INDEX_TARGETS = [
    "backend.app.retrieval:build_index",
    "backend.app.indexing:index_rows",
    "backend.app.indexing:build_index",
    "backend.app.indexing:create_index",
    "backend.app.index:build_index",
    "backend.indexing:index_rows",
    "backend.indexing:build_index",
    "app.indexing:index_rows",
    "app.indexing:build_index",
    "pdf_qa.indexing:index_rows",
    "pdf_qa.indexing:build_index",
    "indexing:index_rows",
    "indexing:build_index",
]

INDEX_CLASS_TARGETS = [
    "backend.app.indexing:InMemoryIndex",
    "backend.app.index:InMemoryIndex",
    "backend.indexing:InMemoryIndex",
    "app.indexing:InMemoryIndex",
    "pdf_qa.indexing:InMemoryIndex",
    "indexing:InMemoryIndex",
]

RETRIEVE_TARGETS = [
    "backend.app.retrieval:search_chunks",
    "backend.app.retrieval:retrieve",
    "backend.app.retrieval:search",
    "backend.app.retrieval:query_index",
    "backend.app.indexing:retrieve",
    "backend.app.indexing:search",
    "backend.retrieval:retrieve",
    "backend.retrieval:search",
    "app.retrieval:retrieve",
    "app.retrieval:search",
    "pdf_qa.retrieval:retrieve",
    "pdf_qa.retrieval:search",
    "retrieval:retrieve",
    "retrieval:search",
]

ANSWER_TARGETS = [
    "backend.app.answering:answer_question",
    "backend.app.qa:answer_question",
    "backend.app.qa:build_answer",
    "backend.app.rag:answer_question",
    "backend.app.rag:build_answer",
    "backend.qa:answer_question",
    "backend.qa:build_answer",
    "app.qa:answer_question",
    "app.qa:build_answer",
    "pdf_qa.qa:answer_question",
    "pdf_qa.qa:build_answer",
    "qa:answer_question",
    "qa:build_answer",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{path}:{line_number} is not valid JSONL") from exc
    return rows


@pytest.fixture(scope="session")
def sample_rows() -> list[dict[str, Any]]:
    return _load_jsonl(SAMPLE_ROWS_PATH)


@pytest.fixture(scope="session")
def sample_queries() -> list[dict[str, Any]]:
    return json.loads(SAMPLE_QUERIES_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def backend_adapter(monkeypatch) -> "BackendAdapter":
    monkeypatch.setenv("PDF_QA_AI_MODE", "test")
    monkeypatch.setenv("FLUXDOCS_AI_MODE", "test")
    monkeypatch.setenv("PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS", "1")
    monkeypatch.setenv("PDF_QA_FORCE_DETERMINISTIC_ANSWERS", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return BackendAdapter()


def deterministic_embedding(text: str) -> list[float]:
    terms = [
        "pto",
        "leave",
        "support",
        "ticket",
        "retention",
        "invoice",
        "ach",
        "refund",
        "cancel",
        "encrypted",
        "export",
        "ocr",
    ]
    lowered = text.lower()
    return [float(lowered.count(term)) for term in terms]


class FakeCompletionClient:
    def answer(self, question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        if not contexts:
            return {"answer": "I do not know based on the provided documents.", "sources": []}

        joined = " ".join(str(context.get("text", "")) for context in contexts)
        return {
            "answer": joined,
            "sources": [
                {
                    "doc_id": context.get("doc_id"),
                    "chunk_id": context.get("chunk_id"),
                    "page": context.get("page"),
                }
                for context in contexts
            ],
        }

    def complete(self, prompt: str, **_: Any) -> str:
        return prompt

    def create(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"answer": "I do not know based on the provided documents.", "sources": []}


def resolve_target(env_var: str, candidates: list[str]) -> Any | None:
    env_target = os.getenv(env_var)
    targets = [env_target] if env_target else []
    targets.extend(candidates)

    for target in targets:
        if not target:
            continue
        module_name, _, attr_name = target.partition(":")
        if not module_name or not attr_name:
            continue
        try:
            module = importlib.import_module(module_name)
        except (ModuleNotFoundError, ImportError):
            continue
        if hasattr(module, attr_name):
            return getattr(module, attr_name)
    return None


def as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, tuple) and len(value) == 2:
        left, right = value
        mapped = as_mapping(right)
        if "score" not in mapped and isinstance(left, (int, float)):
            mapped["score"] = left
        return mapped
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    raise TypeError(f"Cannot convert {type(value)!r} to a mapping")


def normalize_result(value: Any) -> dict[str, Any]:
    result = as_mapping(value)
    for nested_key in ("row", "document", "chunk", "metadata"):
        nested = result.get(nested_key)
        if nested is not None:
            nested_map = as_mapping(nested)
            merged = {**nested_map, **result}
            if "page" not in merged and "page_number" in merged:
                merged["page"] = merged["page_number"]
            return merged
    if "page" not in result and "page_number" in result:
        result["page"] = result["page_number"]
    return result


def normalize_answer(value: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(value, str):
        return value, []

    mapped = as_mapping(value)
    answer = mapped.get("answer") or mapped.get("text") or mapped.get("content") or ""
    sources = mapped.get("sources") or mapped.get("citations") or mapped.get("references") or []
    normalized_sources = [normalize_result(source) for source in sources]
    return str(answer), normalized_sources


def _call_with_supported_kwargs(func: Callable[..., Any], **kwargs: Any) -> Any:
    signature = inspect.signature(func)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return func(**kwargs)

    supported = {
        name: value
        for name, value in kwargs.items()
        if name in signature.parameters
    }
    missing_required = [
        name
        for name, param in signature.parameters.items()
        if param.default is inspect.Parameter.empty
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in supported
    ]
    if missing_required:
        raise TypeError(f"{func} requires unsupported parameters: {missing_required}")
    return func(**supported)


def _uses_sqlite_session(func: Callable[..., Any]) -> bool:
    parameter_names = set(inspect.signature(func).parameters)
    return {"conn", "upload_session_id"} <= parameter_names


class BackendAdapter:
    def __init__(self) -> None:
        self.index_builder = resolve_target("PDF_QA_INDEX_TARGET", INDEX_TARGETS)
        self.index_class = resolve_target("PDF_QA_INDEX_CLASS_TARGET", INDEX_CLASS_TARGETS)
        self.retriever = resolve_target("PDF_QA_RETRIEVE_TARGET", RETRIEVE_TARGETS)
        self.answerer = resolve_target("PDF_QA_ANSWER_TARGET", ANSWER_TARGETS)

    def require_indexing(self) -> None:
        if self.index_builder is None and self.index_class is None:
            pytest.skip(
                "No indexing implementation found. Set PDF_QA_INDEX_TARGET or "
                "PDF_QA_INDEX_CLASS_TARGET when backend code is available."
            )

    def require_retrieval(self, index: Any) -> None:
        if self.retriever is not None:
            return
        if any(hasattr(index, name) for name in ("retrieve", "search", "query")):
            return
        pytest.skip(
            "No retrieval implementation found. Set PDF_QA_RETRIEVE_TARGET when backend code is available."
        )

    def require_answerer(self) -> None:
        if self.answerer is None:
            pytest.skip(
                "No QA answer implementation found. Set PDF_QA_ANSWER_TARGET when backend code is available."
            )

    def build_index(self, rows: list[dict[str, Any]]) -> Any:
        self.require_indexing()
        enriched_rows = [
            {**row, "embedding": row.get("embedding") or deterministic_embedding(row.get("text", ""))}
            for row in rows
        ]

        if self.index_builder is not None:
            if _uses_sqlite_session(self.index_builder):
                return self._build_sqlite_index(enriched_rows)

            attempts = [
                lambda: _call_with_supported_kwargs(
                    self.index_builder,
                    rows=enriched_rows,
                    documents=enriched_rows,
                    chunks=enriched_rows,
                    embedding_fn=deterministic_embedding,
                    embed_fn=deterministic_embedding,
                ),
                lambda: self.index_builder(enriched_rows, embedding_fn=deterministic_embedding),
                lambda: self.index_builder(enriched_rows),
            ]
            for attempt in attempts:
                try:
                    return attempt()
                except TypeError:
                    continue

        if self.index_class is None:
            raise AssertionError("Index target could not build an index from sample rows")

        try:
            index = self.index_class(embedding_fn=deterministic_embedding)
        except TypeError:
            index = self.index_class()
        for method_name in ("add_rows", "index_rows", "add_documents", "add"):
            if hasattr(index, method_name):
                getattr(index, method_name)(enriched_rows)
                return index
        return index

    def _build_sqlite_index(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(
            """
            CREATE TABLE pages (
                page_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                upload_session_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                extraction_status TEXT NOT NULL,
                raw_extracted_text TEXT NOT NULL DEFAULT '',
                extraction_error TEXT
            );

            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                upload_session_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                page_range TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL
            );
            """
        )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE chunk_fts USING fts5(
                    chunk_id UNINDEXED,
                    upload_session_id UNINDEXED,
                    document_name,
                    page_range,
                    text
                )
                """
            )
        except sqlite3.OperationalError:
            pass

        upload_session_id = "test_sample_session"
        for index, row in enumerate(rows, start=1):
            source_name = Path(row.get("source_path", "")).name or row.get("title") or row["doc_id"]
            conn.execute(
                """
                INSERT INTO pages (
                    page_id,
                    document_id,
                    upload_session_id,
                    document_name,
                    page_number,
                    extraction_status,
                    raw_extracted_text,
                    extraction_error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"page_{index}",
                    row.get("doc_id", f"doc_{index}"),
                    upload_session_id,
                    source_name,
                    row.get("page", 1),
                    "success" if row.get("text", "").strip() else "blank",
                    row.get("text", ""),
                    None,
                ),
            )

        stats = self.index_builder(conn, upload_session_id)
        return {
            "conn": conn,
            "upload_session_id": upload_session_id,
            "stats": stats,
            "source_rows": rows,
        }

    def retrieve(self, index: Any, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        self.require_retrieval(index)

        if self.retriever is not None:
            if isinstance(index, dict) and _uses_sqlite_session(self.retriever):
                raw_results = _call_with_supported_kwargs(
                    self.retriever,
                    conn=index["conn"],
                    upload_session_id=index["upload_session_id"],
                    question=question,
                    query=question,
                    top_k=top_k,
                    k=top_k,
                )
                return [normalize_result(result) for result in raw_results]

            attempts = [
                lambda: _call_with_supported_kwargs(
                    self.retriever,
                    index=index,
                    query=question,
                    question=question,
                    text=question,
                    top_k=top_k,
                    k=top_k,
                    embedding_fn=deterministic_embedding,
                    embed_fn=deterministic_embedding,
                ),
                lambda: self.retriever(index, question, top_k=top_k),
                lambda: self.retriever(question, index, top_k=top_k),
                lambda: self.retriever(question, top_k=top_k),
            ]
            for attempt in attempts:
                try:
                    return [normalize_result(result) for result in attempt()]
                except TypeError:
                    continue

        for method_name in ("retrieve", "search", "query"):
            if hasattr(index, method_name):
                method = getattr(index, method_name)
                try:
                    raw_results = method(question, top_k=top_k)
                except TypeError:
                    raw_results = method(question, k=top_k)
                return [normalize_result(result) for result in raw_results]

        raise AssertionError("Retrieval target could not query the sample index")

    def answer(self, question: str, contexts: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if not contexts:
            return "I do not have enough evidence in the indexed PDF content to answer that.", []

        answer_text = " ".join(str(context.get("text", "")).strip() for context in contexts)
        sources = [
            {
                "doc_id": context.get("doc_id"),
                "document_name": Path(str(context.get("source_path", ""))).name,
                "chunk_id": context.get("chunk_id"),
                "page": context.get("page"),
                "text": context.get("text"),
            }
            for context in contexts
        ]
        return answer_text, sources
