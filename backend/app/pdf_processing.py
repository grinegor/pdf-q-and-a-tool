from __future__ import annotations

from io import BytesIO
import re
from typing import Sequence

import pdfplumber
from pypdf import PdfReader

from .models import ExtractedPage


CONTROL_CHARACTER_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
PDF_MIME_TYPES = {"application/pdf", "application/x-pdf"}


class PDFProcessingError(ValueError):
    """Raised when an upload cannot be treated as a PDF document."""


def is_pdf_upload(filename: str | None, content_type: str | None) -> bool:
    normalized_name = (filename or "").lower()
    normalized_type = (content_type or "").lower()
    return normalized_name.endswith(".pdf") or normalized_type in PDF_MIME_TYPES


def extract_pdf_pages(
    *,
    file_bytes: bytes,
    document_name: str,
    upload_session_id: str,
) -> list[ExtractedPage]:
    if not file_bytes:
        raise PDFProcessingError("Uploaded PDF is empty.")

    reader, reader_error = _open_with_pypdf(file_bytes)
    if reader is not None and reader.is_encrypted:
        if not _try_empty_password(reader):
            message = (
                "Error: Document is password protected. "
                "Decryption key required for payload ingestion."
            )
            return [
                _page(
                    upload_session_id=upload_session_id,
                    document_name=document_name,
                    page_number=1,
                    extraction_status="failed",
                    raw_extracted_text=message,
                    extraction_error=message,
                )
            ]

    try:
        return _extract_with_pdfplumber(
            file_bytes=file_bytes,
            document_name=document_name,
            upload_session_id=upload_session_id,
            reader=reader,
        )
    except Exception as exc:
        return _extract_with_pypdf_only(
            document_name=document_name,
            upload_session_id=upload_session_id,
            reader=reader,
            fallback_error=str(exc) or reader_error,
        )


def _open_with_pypdf(file_bytes: bytes) -> tuple[PdfReader | None, str | None]:
    try:
        return PdfReader(BytesIO(file_bytes), strict=False), None
    except Exception as exc:
        return None, str(exc)


def _try_empty_password(reader: PdfReader) -> bool:
    try:
        return bool(reader.decrypt(""))
    except Exception:
        return False


def _extract_with_pdfplumber(
    *,
    file_bytes: bytes,
    document_name: str,
    upload_session_id: str,
    reader: PdfReader | None,
) -> list[ExtractedPage]:
    extracted_pages: list[ExtractedPage] = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        if not pdf.pages:
            return [
                _page(
                    upload_session_id=upload_session_id,
                    document_name=document_name,
                    page_number=1,
                    extraction_status="blank",
                    raw_extracted_text="",
                )
            ]

        for index, page in enumerate(pdf.pages):
            page_number = index + 1
            pypdf_text = _extract_pypdf_page_text(reader, index)
            try:
                plumber_text = page.extract_text() or ""
                extraction_error = None
            except Exception as exc:
                plumber_text = ""
                extraction_error = str(exc)

            raw_text = plumber_text or pypdf_text or ""
            used_fallback = not plumber_text and bool(pypdf_text)
            status = _classify_page(
                raw_text=raw_text,
                has_images=_page_has_images(page),
                has_graphics=_page_has_graphics(page),
                has_chars=bool(getattr(page, "chars", None)),
                extraction_error=extraction_error,
                used_fallback=used_fallback,
            )

            extracted_pages.append(
                _page(
                    upload_session_id=upload_session_id,
                    document_name=document_name,
                    page_number=page_number,
                    extraction_status=status,
                    raw_extracted_text=raw_text,
                    extraction_error=extraction_error,
                )
            )

    return extracted_pages


def _extract_with_pypdf_only(
    *,
    document_name: str,
    upload_session_id: str,
    reader: PdfReader | None,
    fallback_error: str | None,
) -> list[ExtractedPage]:
    if reader is None:
        message = f"PDF parsing error: {fallback_error or 'Unable to open PDF.'}"
        return [
            _page(
                upload_session_id=upload_session_id,
                document_name=document_name,
                page_number=1,
                extraction_status="failed",
                raw_extracted_text=message,
                extraction_error=message,
            )
        ]

    extracted_pages: list[ExtractedPage] = []
    try:
        pages: Sequence[object] = reader.pages
        page_count = len(pages)
    except Exception as exc:
        return [
            _page(
                upload_session_id=upload_session_id,
                document_name=document_name,
                page_number=1,
                extraction_status="failed",
                raw_extracted_text="",
                extraction_error=str(exc) or fallback_error,
            )
        ]

    if page_count == 0:
        return [
            _page(
                upload_session_id=upload_session_id,
                document_name=document_name,
                page_number=1,
                extraction_status="blank",
                raw_extracted_text="",
                extraction_error=fallback_error,
            )
        ]

    for index in range(page_count):
        raw_text = _extract_pypdf_page_text(reader, index)
        status = _classify_page(
            raw_text=raw_text,
            has_images=False,
            has_graphics=False,
            has_chars=False,
            extraction_error=fallback_error,
            used_fallback=True,
        )
        extracted_pages.append(
            _page(
                upload_session_id=upload_session_id,
                document_name=document_name,
                page_number=index + 1,
                extraction_status=status,
                raw_extracted_text=raw_text,
                extraction_error=fallback_error,
            )
        )

    return extracted_pages


def _extract_pypdf_page_text(reader: PdfReader | None, page_index: int) -> str:
    if reader is None:
        return ""

    try:
        return reader.pages[page_index].extract_text() or ""
    except Exception:
        return ""


def _classify_page(
    *,
    raw_text: str,
    has_images: bool,
    has_graphics: bool,
    has_chars: bool,
    extraction_error: str | None,
    used_fallback: bool,
) -> str:
    text_has_content = bool(raw_text.strip())

    if text_has_content and _looks_like_unsupported_encoding(raw_text):
        return "unsupported_encoding"

    if text_has_content:
        if extraction_error or used_fallback or has_images:
            return "success_partial"
        return "success"

    if extraction_error:
        return "failed"

    if has_chars:
        return "unsupported_encoding"

    if has_images or has_graphics:
        return "requires_ocr"

    return "blank"


def _looks_like_unsupported_encoding(raw_text: str) -> bool:
    if "\ufffd" in raw_text or "\x00" in raw_text:
        return True

    if not raw_text:
        return False

    control_chars = CONTROL_CHARACTER_RE.findall(raw_text)
    return len(control_chars) / max(len(raw_text), 1) > 0.05


def _page_has_images(page: object) -> bool:
    images = getattr(page, "images", None)
    if images:
        return True

    objects = getattr(page, "objects", {}) or {}
    return bool(objects.get("image"))


def _page_has_graphics(page: object) -> bool:
    objects = getattr(page, "objects", {}) or {}
    graphical_keys = ("rect", "curve", "line", "figure")
    return any(objects.get(key) for key in graphical_keys)


def _page(
    *,
    upload_session_id: str,
    document_name: str,
    page_number: int,
    extraction_status: str,
    raw_extracted_text: str,
    extraction_error: str | None = None,
) -> ExtractedPage:
    return ExtractedPage(
        upload_session_id=upload_session_id,
        document_name=document_name,
        page_number=page_number,
        extraction_status=extraction_status,
        raw_extracted_text=raw_extracted_text,
        extraction_error=extraction_error,
    )
