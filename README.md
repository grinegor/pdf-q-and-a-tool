# FluxDocs PDF Q&A Tool

FluxDocs is a support-focused PDF Q&A tool for internal success and account teams. It ingests one or more PDFs, extracts page-level text, builds a metadata-aware retrieval index, and answers questions with citations back to document pages.

## What is included

- FastAPI backend with PDF upload, extraction, indexing, retrieval, and grounded Q&A endpoints.
- React/Vite frontend for loading demo data, uploading PDFs, indexing sessions, asking questions, and inspecting citations.
- SQLite persistence for sessions, pages, chunks, FTS metadata, and embeddings.
- OpenAI-first embeddings and answer generation with deterministic mock mode for tests.
- Sample FluxDocs ingestion rows in `sample_data/pdf_ingestion_sample.csv`.
- Contract fixtures in `sample_data/sample_rows.jsonl` and `sample_data/sample_queries.json`.
- Pytest coverage for ingestion, imperfect PDFs, indexing, retrieval, citations, and missing evidence.

## Local setup

Requirements:

- Python 3.11+
- Node.js 20+
- `uv`
- OpenAI API key for real embeddings and LLM answers

Backend:

```bash
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` for real OpenAI calls. To run fully local deterministic behavior, set:

```bash
PDF_QA_AI_MODE=test
PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS=1
PDF_QA_FORCE_DETERMINISTIC_ANSWERS=1
```

Run the API:

```bash
uv run uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the app at `http://127.0.0.1:5173`.

## Demo workflow

1. Click `Demo` to load the sample ingestion rows.
2. Select `sess_8f3a19` for invoices and onboarding content, or `sess_2b9c44` for API documentation and scanned/failed examples.
3. Click `Index`.
4. Ask a question such as:
   - `What is the total for Global Tech?`
   - `What authentication does the API require?`
   - `What is the upload endpoint?`
5. Inspect the cited document, page range, excerpt, score, and chunk ID.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/sessions` | Create an upload session. |
| `GET` | `/api/sessions/{upload_session_id}/pages` | List extracted page records. |
| `POST` | `/api/sessions/{upload_session_id}/documents` | Upload one or more PDF files and extract page text. |
| `POST` | `/api/sessions/{upload_session_id}/index` | Chunk, embed, and index extracted text. |
| `POST` | `/api/sessions/{upload_session_id}/questions` | Ask a grounded question against indexed evidence. |
| `POST` | `/api/demo/sample-session` | Load the provided sample rows into SQLite. |

Page records preserve:

```json
{
  "upload_session_id": "sess_8f3a19",
  "document_name": "Invoice_Batch_Oct.pdf",
  "page_number": 1,
  "extraction_status": "success",
  "raw_extracted_text": "Invoice #00192..."
}
```

Supported extraction statuses:

- `success`
- `success_partial`
- `blank`
- `requires_ocr`
- `unsupported_encoding`
- `failed`

## Validation

Run all tests:

```bash
uv run pytest
```

Run only the validation contract fixtures:

```bash
uv run pytest tests/test_sample_data_contract.py tests/test_indexing_retrieval_contract.py tests/test_qa_contract.py
```

Run the demo smoke validation:

```bash
PDF_QA_AI_MODE=test PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS=1 PDF_QA_FORCE_DETERMINISTIC_ANSWERS=1 uv run python scripts/validate_demo.py
```

Build the frontend:

```bash
cd frontend
npm run build
```

## Implementation notes

- OCR is detection-only in this version. Blank image-only pages are marked `requires_ocr` and excluded from retrieval.
- Only `success` and `success_partial` pages are indexed.
- SQLite stores embeddings as float32 blobs and uses FTS5 when available for keyword fallback.
- If evidence is weak or missing, the answer returns `low_confidence` or `insufficient_evidence` instead of inventing details.
- Runtime data in `backend/data/` and secrets in `.env` are ignored by git.

## Publishing checklist

- Confirm `.env` is ignored and no secrets are committed.
- Run `uv run pytest`.
- Run `PDF_QA_AI_MODE=test PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS=1 PDF_QA_FORCE_DETERMINISTIC_ANSWERS=1 uv run python scripts/validate_demo.py`.
- Run `npm run build` from `frontend/`.
- Initialize git, commit, create the public GitHub repo `pdf-q-and-a-tool`, and push `main`.
