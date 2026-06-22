from __future__ import annotations

import csv
from pathlib import Path


REQUIRED_ROW_FIELDS = {"doc_id", "title", "source_path", "page", "chunk_id", "text", "expected_topics"}
REQUIRED_QUERY_FIELDS = {"id", "question", "expected_chunks", "expected_answer_contains"}
INGESTION_CSV_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "pdf_ingestion_sample.csv"


def test_sample_rows_have_required_shape(sample_rows):
    assert sample_rows, "sample_rows.jsonl should include at least one row"

    chunk_ids = set()
    for row in sample_rows:
        assert REQUIRED_ROW_FIELDS <= set(row), row
        assert isinstance(row["doc_id"], str) and row["doc_id"].strip()
        assert isinstance(row["title"], str) and row["title"].strip()
        assert isinstance(row["source_path"], str) and row["source_path"].endswith(".pdf")
        assert isinstance(row["page"], int) and row["page"] >= 1
        assert isinstance(row["chunk_id"], str) and row["chunk_id"].strip()
        assert row["chunk_id"] not in chunk_ids
        assert isinstance(row["text"], str) and len(row["text"].strip()) >= 40
        assert isinstance(row["expected_topics"], list) and row["expected_topics"]
        chunk_ids.add(row["chunk_id"])


def test_sample_queries_reference_existing_chunks(sample_rows, sample_queries):
    available_chunks = {row["chunk_id"] for row in sample_rows}
    assert sample_queries, "sample_queries.json should include at least one query"

    for query in sample_queries:
        assert REQUIRED_QUERY_FIELDS <= set(query), query
        assert isinstance(query["id"], str) and query["id"].strip()
        assert isinstance(query["question"], str) and query["question"].endswith("?")
        assert isinstance(query["expected_chunks"], list)
        assert set(query["expected_chunks"]) <= available_chunks
        assert isinstance(query["expected_answer_contains"], list)


def test_sample_data_covers_core_edge_cases(sample_rows, sample_queries):
    topics = {topic for row in sample_rows for topic in row["expected_topics"]}
    query_ids = {query["id"] for query in sample_queries}

    assert {"invoice", "refund", "retention", "negation", "security"} <= topics
    assert "unsupported_soc2_auditor" in query_ids
    assert any(query.get("expected_no_answer") for query in sample_queries)


def test_pdf_ingestion_csv_covers_extraction_status_edges():
    assert INGESTION_CSV_PATH.exists(), "sample ingestion CSV should be present"
    with INGESTION_CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert rows, "sample ingestion CSV should include rows"
    statuses = {row["extraction_status"] for row in rows}
    assert {"success", "success_partial", "blank", "requires_ocr", "unsupported_encoding", "failed"} <= statuses
    assert any(row["raw_extracted_text"] == "" for row in rows if row["extraction_status"] == "blank")
    assert any("password protected" in row["raw_extracted_text"].lower() for row in rows)
