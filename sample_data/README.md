# Sample Data

This directory stores deterministic fixtures for validation and smoke tests.

- `sample_rows.jsonl` represents text already extracted from PDFs. Each row has a `doc_id`, `title`, `source_path`, `page`, `chunk_id`, `text`, and `expected_topics`.
- `sample_queries.json` contains expected retrieval and answer behavior for the sample rows.

The files are intentionally small so tests can run without calling external APIs.
