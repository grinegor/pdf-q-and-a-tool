from __future__ import annotations


NO_ANSWER_PHRASES = [
    "do not know",
    "don't know",
    "not enough",
    "no relevant",
    "not provided",
    "cannot answer",
    "not have enough evidence",
    "insufficient evidence",
]


def _rows_for_query(sample_rows, query):
    expected = set(query["expected_chunks"])
    return [row for row in sample_rows if row["chunk_id"] in expected]


def _assert_answer_contains(answer_text, expected_fragments):
    lowered = answer_text.lower()
    for fragment in expected_fragments:
        assert fragment.lower() in lowered


def test_qa_answers_are_grounded_in_context(backend_adapter, sample_rows, sample_queries):
    query = next(item for item in sample_queries if item["id"] == "refund_window")
    contexts = _rows_for_query(sample_rows, query)

    answer_text, sources = backend_adapter.answer(query["question"], contexts)

    _assert_answer_contains(answer_text, query["expected_answer_contains"])
    if sources:
        source_chunk_ids = {source.get("chunk_id") for source in sources}
        assert set(query["expected_chunks"]) <= source_chunk_ids


def test_qa_preserves_negation_from_source(backend_adapter, sample_rows, sample_queries):
    query = next(item for item in sample_queries if item["id"] == "pdf_export_negation")
    contexts = _rows_for_query(sample_rows, query)

    answer_text, _sources = backend_adapter.answer(query["question"], contexts)

    _assert_answer_contains(answer_text, query["expected_answer_contains"])
    assert "approved for the beta launch" not in answer_text.lower().replace("did not approve", "")


def test_qa_handles_empty_context_without_hallucinating(backend_adapter, sample_queries):
    query = next(item for item in sample_queries if item["id"] == "unsupported_soc2_auditor")

    answer_text, sources = backend_adapter.answer(query["question"], [])

    lowered = answer_text.lower()
    assert any(phrase in lowered for phrase in NO_ANSWER_PHRASES)
    assert "soc 2" not in lowered or "audit" not in lowered or any(phrase in lowered for phrase in NO_ANSWER_PHRASES)
    assert sources == []
