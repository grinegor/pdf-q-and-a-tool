from __future__ import annotations

import secrets
import sqlite3
from collections.abc import Generator

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.answering import answer_question
from backend.app.database import connect, create_session, init_db, list_pages, replace_pages
from backend.app.models import (
    AnswerResponse,
    IndexResponse,
    PageRecord,
    QuestionRequest,
    SessionResponse,
    UploadResponse,
)
from backend.app.pdf_extraction import extract_pdf_pages
from backend.app.pdf_processing import PDFProcessingError, is_pdf_upload
from backend.app.retrieval import build_index
from backend.app.sample_data import load_sample_rows


app = FastAPI(title="FluxDocs PDF Q&A API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    conn = connect()
    try:
        init_db(conn)
    finally:
        conn.close()


def get_conn() -> Generator[sqlite3.Connection, None, None]:
    conn = connect()
    init_db(conn)
    try:
        yield conn
    finally:
        conn.close()


@app.post("/api/sessions", response_model=SessionResponse)
def create_upload_session(conn: sqlite3.Connection = Depends(get_conn)) -> SessionResponse:
    upload_session_id = f"sess_{secrets.token_hex(3)}"
    create_session(conn, upload_session_id)
    return SessionResponse(upload_session_id=upload_session_id)


@app.get("/api/sessions/{upload_session_id}/pages", response_model=list[PageRecord])
def get_pages(
    upload_session_id: str, conn: sqlite3.Connection = Depends(get_conn)
) -> list[PageRecord]:
    return [PageRecord(**dict(row)) for row in list_pages(conn, upload_session_id)]


@app.post("/api/sessions/{upload_session_id}/documents", response_model=UploadResponse)
async def upload_documents(
    upload_session_id: str,
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
    conn: sqlite3.Connection = Depends(get_conn),
) -> UploadResponse:
    create_session(conn, upload_session_id)
    uploads = list(files or [])
    if file is not None:
        uploads.append(file)
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload at least one PDF file.")

    all_pages: list[PageRecord] = []
    failed_documents = 0
    for upload in uploads:
        document_name = upload.filename or "document.pdf"
        if not is_pdf_upload(document_name, upload.content_type):
            raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")
        file_bytes = await upload.read()
        try:
            pages = extract_pdf_pages(upload_session_id, document_name, file_bytes)
        except PDFProcessingError as exc:
            pages = [
                PageRecord(
                    upload_session_id=upload_session_id,
                    document_name=document_name,
                    page_number=1,
                    extraction_status="failed",
                    raw_extracted_text=str(exc),
                    extraction_error=str(exc),
                )
            ]
        if all(page.extraction_status == "failed" for page in pages):
            failed_documents += 1
        all_pages.extend(pages)

    replace_pages(conn, all_pages)
    return UploadResponse(
        upload_session_id=upload_session_id,
        pages=all_pages,
        total_pages=len(all_pages),
        failed_documents=failed_documents,
    )


@app.post("/api/sessions/{upload_session_id}/index", response_model=IndexResponse)
def index_session(
    upload_session_id: str, conn: sqlite3.Connection = Depends(get_conn)
) -> IndexResponse:
    if not list_pages(conn, upload_session_id):
        raise HTTPException(status_code=404, detail="No extracted pages found for session.")
    indexed_chunks, indexed_pages, skipped_pages = build_index(conn, upload_session_id)
    return IndexResponse(
        upload_session_id=upload_session_id,
        indexed_chunks=indexed_chunks,
        indexed_pages=indexed_pages,
        skipped_pages=skipped_pages,
    )


@app.post("/api/sessions/{upload_session_id}/questions", response_model=AnswerResponse)
def ask_question(
    upload_session_id: str,
    request: QuestionRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> AnswerResponse:
    return answer_question(conn, upload_session_id, request.question, request.top_k)


@app.post("/api/demo/sample-session", response_model=UploadResponse)
def load_demo_sample(conn: sqlite3.Connection = Depends(get_conn)) -> UploadResponse:
    pages = load_sample_rows()
    replace_pages(conn, pages)
    return UploadResponse(
        upload_session_id=pages[0].upload_session_id if pages else "sess_8f3a19",
        pages=pages,
        total_pages=len(pages),
        failed_documents=len(
            {
                page.document_name
                for page in pages
                if page.extraction_status == "failed"
            }
        ),
    )
