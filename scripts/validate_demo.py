from __future__ import annotations

import os
import sys

from fastapi.testclient import TestClient

os.environ.setdefault("FLUXDOCS_AI_MODE", "mock")
os.environ.setdefault("FLUXDOCS_DATABASE_PATH", "backend/data/validation.sqlite3")

from backend.app.main import app  # noqa: E402


def main() -> int:
    with TestClient(app) as client:
        demo = client.post("/api/demo/sample-session")
        demo.raise_for_status()

        for session_id, question in [
            ("sess_8f3a19", "What is the total for Global Tech?"),
            ("sess_2b9c44", "What authentication does the API require?"),
        ]:
            index_response = client.post(f"/api/sessions/{session_id}/index")
            index_response.raise_for_status()
            answer = client.post(
                f"/api/sessions/{session_id}/questions",
                json={"question": question, "top_k": 5},
            )
            answer.raise_for_status()
            payload = answer.json()
            print(f"{session_id}: {payload['status']} - {payload['answer']}")
            if payload["status"] != "answered" or not payload["citations"]:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
