from __future__ import annotations


def _index_pages(client, session_id: str, documents: list[dict]) -> dict:
    from backend.app.database import connect, init_db, replace_pages
    from backend.app.models import PageRecord

    page_records: list[PageRecord] = []
    for document in documents:
        document_name = document["source_name"]
        for page in document.get("pages", []):
            page_records.append(
                PageRecord(
                    upload_session_id=session_id,
                    document_name=document_name,
                    page_number=page["page_number"],
                    extraction_status="success",
                    raw_extracted_text=page["text"],
                )
            )
        if document.get("text"):
            page_records.append(
                PageRecord(
                    upload_session_id=session_id,
                    document_name=document_name,
                    page_number=1,
                    extraction_status="success",
                    raw_extracted_text=document["text"],
                )
            )

    conn = connect()
    try:
        init_db(conn)
        replace_pages(conn, page_records)
    finally:
        conn.close()

    response = client.post(f"/api/sessions/{session_id}/index")
    assert response.status_code == 200, response.text
    return response.json()


def _ask(client, session_id: str, question: str, *, top_k: int = 5) -> dict:
    response = client.post(
        f"/api/sessions/{session_id}/questions",
        json={"question": question, "top_k": top_k},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_retrieval_answers_api_authentication(client) -> None:
    _index_pages(
        client,
        "sess_api",
        [
            {
                "document_id": "api-doc-v2",
                "source_name": "API_Documentation_v2.pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "FluxDocs REST API v2.0. Base URL: "
                            "https://api.fluxdocs.internal/v2. "
                            "Authentication requires a valid Bearer token."
                        ),
                    },
                    {
                        "page_number": 3,
                        "text": (
                            "Endpoint: /v2/documents/upload. Method: POST. "
                            "Content-Type: multipart/form-data."
                        ),
                    },
                ],
            }
        ],
    )

    payload = _ask(client, "sess_api", "What authentication does the API require?")

    assert payload["status"] == "answered"
    assert "Bearer token" in payload["answer"]
    assert any(
        citation["document_name"] == "API_Documentation_v2.pdf"
        for citation in payload["citations"]
    )


def test_retrieval_answers_invoice_total(client) -> None:
    _index_pages(
        client,
        "sess_invoice",
        [
            {
                "document_id": "invoice-batch",
                "source_name": "Invoice_Batch_Oct.pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "Invoice #00192. Vendor: Acme Corp. Total: $450.00. "
                            "Terms: Net 30."
                        ),
                    },
                    {
                        "page_number": 2,
                        "text": (
                            "Invoice #00193. Vendor: Global Tech. Total: $120.50. "
                            "Terms: Due on receipt."
                        ),
                    },
                ],
            }
        ],
    )

    payload = _ask(client, "sess_invoice", "What is the total for Global Tech?")

    assert payload["status"] == "answered"
    assert "$120.50" in payload["answer"]
    assert payload["citations"][0]["page_number"] == 2


def test_missing_evidence_returns_insufficient(client) -> None:
    _index_pages(
        client,
        "sess_missing",
        [
            {
                "document_id": "api-doc-v2",
                "source_name": "API_Documentation_v2.pdf",
                "text": "Authentication requires a valid Bearer token.",
            }
        ],
    )

    payload = _ask(client, "sess_missing", "What is the office parking policy?")

    assert payload["status"] == "insufficient_evidence"
    assert payload["citations"] == []


def test_conflicting_sources_keep_citations(client) -> None:
    _index_pages(
        client,
        "sess_conflict",
        [
            {
                "document_id": "policy-a",
                "source_name": "Policy_A.pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Refund window is 30 days for standard customers.",
                    }
                ],
            },
            {
                "document_id": "policy-b",
                "source_name": "Policy_B.pdf",
                "pages": [
                    {
                        "page_number": 4,
                        "text": "Refund window is 60 days for enterprise customers.",
                    }
                ],
            },
        ],
    )

    payload = _ask(client, "sess_conflict", "What is the refund window?", top_k=5)
    cited_sources = {citation["document_name"] for citation in payload["citations"]}

    assert payload["status"] == "answered"
    assert {"Policy_A.pdf", "Policy_B.pdf"} <= cited_sources
