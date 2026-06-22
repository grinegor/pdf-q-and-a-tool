from __future__ import annotations

from backend.app.sample_data import load_sample_rows


def test_sample_rows_preserve_contract() -> None:
    rows = load_sample_rows()

    assert len(rows) == 17
    assert rows[0].upload_session_id == "sess_8f3a19"
    assert rows[0].document_name == "Invoice_Batch_Oct.pdf"
    assert rows[0].page_number == 1
    assert rows[0].extraction_status == "success"
    assert "Invoice #00192" in rows[0].raw_extracted_text

    api_row = next(
        row
        for row in rows
        if row.document_name == "API_Documentation_v2.pdf" and row.page_number == 1
    )
    assert api_row.upload_session_id == "sess_2b9c44"
    assert "Authentication requires a valid Bearer token" in api_row.raw_extracted_text


def test_demo_endpoint_loads_all_sample_pages(client) -> None:
    response = client.post("/api/demo/sample-session")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_pages"] == 17
    assert payload["failed_documents"] == 2
    assert {page["upload_session_id"] for page in payload["pages"]} == {
        "sess_8f3a19",
        "sess_2b9c44",
    }
