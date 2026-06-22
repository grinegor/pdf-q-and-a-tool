from __future__ import annotations

import csv
from pathlib import Path

from backend.app.models import PageRecord

try:
    from backend.app.config import ROOT_DIR
except ImportError:
    ROOT_DIR = Path(__file__).resolve().parents[2]


SAMPLE_CSV_PATH = ROOT_DIR / "sample_data" / "pdf_ingestion_sample.csv"


def load_sample_rows(
    path: Path = SAMPLE_CSV_PATH,
    upload_session_id: str | None = None,
) -> list[PageRecord]:
    if not path.exists():
        rows = _builtin_sample_rows()
        return _with_upload_session_id(rows, upload_session_id) if upload_session_id else rows

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [
            PageRecord(
                upload_session_id=row["upload_session_id"],
                document_name=row["document_name"],
                page_number=int(row["page_number"]),
                extraction_status=row["extraction_status"],
                raw_extracted_text=row["raw_extracted_text"],
            )
            for row in reader
        ]
    return _with_upload_session_id(rows, upload_session_id) if upload_session_id else rows


def _builtin_sample_rows() -> list[PageRecord]:
    upload_session_id = "sess_8f3a19"
    document_name = "builtin-sample.pdf"
    return [
        PageRecord(
            upload_session_id=upload_session_id,
            document_name=document_name,
            page_number=1,
            extraction_status="success",
            raw_extracted_text=(
                "Sample PDF Q&A document. "
                "This fallback sample is loaded when sample_data has no CSV fixture."
            ),
        ),
        PageRecord(
            upload_session_id=upload_session_id,
            document_name=document_name,
            page_number=2,
            extraction_status="requires_ocr",
            raw_extracted_text="",
        ),
    ]


def _with_upload_session_id(
    rows: list[PageRecord],
    upload_session_id: str | None,
) -> list[PageRecord]:
    if upload_session_id is None:
        return rows

    return [
        PageRecord(**{**row.model_dump(), "upload_session_id": upload_session_id})
        for row in rows
    ]
