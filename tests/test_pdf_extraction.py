from __future__ import annotations

import io

from pypdf import PdfWriter
from reportlab.pdfgen import canvas

from backend.app.pdf_extraction import classify_extracted_text, extract_pdf_pages


def make_text_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, text)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_blank_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.write(buffer)
    return buffer.getvalue()


def make_encrypted_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret")
    writer.write(buffer)
    return buffer.getvalue()


def test_extract_text_pdf_success() -> None:
    pages = extract_pdf_pages("sess_test", "policy.pdf", make_text_pdf("Policy requires approval."))

    assert len(pages) == 1
    assert pages[0].document_name == "policy.pdf"
    assert pages[0].page_number == 1
    assert pages[0].extraction_status == "success"
    assert "Policy requires approval" in pages[0].raw_extracted_text


def test_extract_blank_pdf_without_crashing() -> None:
    pages = extract_pdf_pages("sess_test", "blank.pdf", make_blank_pdf())

    assert pages[0].extraction_status == "blank"
    assert pages[0].raw_extracted_text == ""


def test_extract_encrypted_pdf_reports_failure() -> None:
    pages = extract_pdf_pages("sess_test", "secret.pdf", make_encrypted_pdf())

    assert pages[0].extraction_status == "failed"
    assert "password protected" in pages[0].raw_extracted_text


def test_extract_corrupt_pdf_reports_failure() -> None:
    pages = extract_pdf_pages("sess_test", "broken.pdf", b"not a real pdf")

    assert pages[0].extraction_status == "failed"
    assert "PDF parsing error" in pages[0].raw_extracted_text


def test_status_classification_for_ocr_and_encoding() -> None:
    class FakeImagePage:
        images = ["image-ref"]

    assert classify_extracted_text("", FakeImagePage()) == "requires_ocr"
    assert classify_extracted_text(" @@#$  *&  invalid glyph mapping") == "unsupported_encoding"
    assert classify_extracted_text("Inv01ce V3ndor Tot@l T3rms") == "success_partial"
