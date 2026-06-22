from __future__ import annotations

from pathlib import Path


def _result_chunk_ids(results):
    return [result.get("chunk_id") or result.get("id") for result in results]


def _row_for_chunk(sample_rows, chunk_id):
    return next(row for row in sample_rows if row["chunk_id"] == chunk_id)


def _matches_expected_chunk(result, sample_rows, expected_chunk_id):
    row = _row_for_chunk(sample_rows, expected_chunk_id)
    text = result.get("text", "")
    document_values = {
        str(result.get("doc_id", "")),
        str(result.get("title", "")),
        str(result.get("source_path", "")),
        str(result.get("document_name", "")),
    }

    return (
        result.get("chunk_id") == expected_chunk_id
        or result.get("sample_chunk_id") == expected_chunk_id
        or row["text"] in text
        or (text and text in row["text"])
        or row["doc_id"] in document_values
        or row["title"] in document_values
        or Path(row["source_path"]).name in document_values
    )


def test_retrieval_ranks_expected_chunks_for_sample_queries(backend_adapter, sample_rows, sample_queries):
    index = backend_adapter.build_index(sample_rows)

    for query in sample_queries:
        if query.get("expected_no_answer"):
            continue

        results = backend_adapter.retrieve(index, query["question"], top_k=3)
        chunk_ids = _result_chunk_ids(results)
        assert results, f"{query['id']} should return retrieval results"
        assert any(
            _matches_expected_chunk(result, sample_rows, expected_chunk_id)
            for result in results
            for expected_chunk_id in query["expected_chunks"]
        ), (
            f"{query['id']} expected one of {query['expected_chunks']} in top results, got {chunk_ids}"
        )


def test_retrieval_preserves_source_metadata(backend_adapter, sample_rows):
    index = backend_adapter.build_index(sample_rows)
    results = backend_adapter.retrieve(
        index,
        "When is invoice INV-042 due and which ACH account is used?",
        top_k=3,
    )

    invoice_chunk_id = "vendor-invoice-042-p001-c001"
    invoice_row = _row_for_chunk(sample_rows, invoice_chunk_id)
    invoice_result = next(
        (
            result
            for result in results
            if _matches_expected_chunk(result, sample_rows, invoice_chunk_id)
        ),
        None,
    )
    assert invoice_result is not None, results
    assert invoice_result.get("page") == invoice_row["page"]
    assert (
        invoice_result.get("doc_id") == invoice_row["doc_id"]
        or invoice_result.get("document_name") == Path(invoice_row["source_path"]).name
        or invoice_result.get("source_path", "").endswith(Path(invoice_row["source_path"]).name)
    )


def test_indexing_ignores_empty_text_rows(backend_adapter, sample_rows):
    empty_row = {
        "doc_id": "empty-fixture",
        "title": "Empty Fixture",
        "source_path": "sample_data/empty.pdf",
        "page": 1,
        "chunk_id": "empty-fixture-p001-c001",
        "text": "   ",
        "expected_topics": ["empty"],
    }
    index = backend_adapter.build_index([empty_row, *sample_rows])
    results = backend_adapter.retrieve(index, "empty fixture blank text", top_k=5)

    assert all(result.get("text", "").strip() for result in results)
    assert all(result.get("chunk_id") != "empty-fixture-p001-c001" for result in results)
