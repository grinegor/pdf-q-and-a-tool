"""Retrieval and AI backend for the PDF Q&A tool."""

from .config import Settings, get_settings

__all__ = ["PdfQaBackend", "Settings", "get_settings"]


def __getattr__(name: str):
    if name == "PdfQaBackend":
        from .service import PdfQaBackend

        return PdfQaBackend
    raise AttributeError(name)
