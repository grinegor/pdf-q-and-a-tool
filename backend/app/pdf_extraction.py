from __future__ import annotations

import re
from typing import Any

from backend.app.models import PageRecord
from backend.app.pdf_processing import extract_pdf_pages as _extract_pdf_pages


def extract_pdf_pages(
    upload_session_id: str, document_name: str, file_bytes: bytes
) -> list[PageRecord]:
    return [
        PageRecord(**page.model_dump())
        for page in _extract_pdf_pages(
            file_bytes=file_bytes,
            document_name=document_name,
            upload_session_id=upload_session_id,
        )
    ]


def classify_extracted_text(text: str, page: Any | None = None) -> str:
    stripped = text.strip()
    if not stripped:
        if page is not None and _page_has_images(page):
            return "requires_ocr"
        return "blank"

    if _looks_unsupported(stripped):
        return "unsupported_encoding"
    if _looks_partial(stripped):
        return "success_partial"
    return "success"


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _looks_unsupported(text: str) -> bool:
    if "invalid glyph mapping" in text.lower():
        return True
    visible = [char for char in text if not char.isspace()]
    if len(visible) < 8:
        return False
    alpha_numeric = sum(char.isalnum() for char in visible)
    return alpha_numeric / len(visible) < 0.35


def _looks_partial(text: str) -> bool:
    words = re.findall(r"[A-Za-z0-9@!]+", text)
    suspicious_words = 0
    for word in words:
        has_letters = any(char.isalpha() for char in word)
        has_noise = any(char.isdigit() or char in "@!" for char in word)
        if has_letters and has_noise and len(word) > 3:
            suspicious_words += 1
    return suspicious_words >= 2


def _page_has_images(page: Any) -> bool:
    try:
        images = getattr(page, "images", None)
        if images:
            return True
    except Exception:
        pass

    try:
        resources = page.get("/Resources") or {}
        xobject_ref = resources.get("/XObject")
        if not xobject_ref:
            return False
        xobjects = xobject_ref.get_object()
        for obj in xobjects.values():
            resolved = obj.get_object()
            if resolved.get("/Subtype") == "/Image":
                return True
    except Exception:
        return False
    return False
