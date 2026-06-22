from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_path: Path
    openai_api_key: str | None
    ai_mode: str
    embedding_model: str
    answer_model: str
    chunk_size: int
    chunk_overlap: int
    force_deterministic_embeddings: bool
    force_deterministic_answers: bool
    fail_on_openai_error: bool
    deterministic_embedding_dimensions: int
    chunk_target_words: int
    chunk_overlap_words: int
    retrieval_top_k: int
    retrieval_min_score: float
    vector_weight: float
    lexical_weight: float
    answer_max_output_tokens: int

    @property
    def storage_path(self) -> Path:
        return self.database_path


def get_settings() -> Settings:
    data_dir = Path(os.getenv("FLUXDOCS_DATA_DIR", ROOT_DIR / "backend" / "data"))
    database_path = Path(
        os.getenv(
            "FLUXDOCS_DATABASE_PATH",
            os.getenv(
                "PDF_QA_DATABASE_PATH",
                os.getenv("PDF_QA_DB_PATH", data_dir / "fluxdocs.sqlite3"),
            ),
        )
    )
    ai_mode = os.getenv("FLUXDOCS_AI_MODE", os.getenv("PDF_QA_AI_MODE", "auto"))
    normalized_ai_mode = ai_mode.strip().lower()
    force_deterministic = normalized_ai_mode in {"mock", "deterministic", "offline", "test"}
    chunk_size = int(os.getenv("FLUXDOCS_CHUNK_SIZE", "900"))
    chunk_overlap = int(os.getenv("FLUXDOCS_CHUNK_OVERLAP", "120"))
    return Settings(
        data_dir=data_dir,
        database_path=database_path,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        ai_mode=normalized_ai_mode,
        embedding_model=os.getenv(
            "FLUXDOCS_EMBEDDING_MODEL",
            os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        ),
        answer_model=os.getenv(
            "FLUXDOCS_ANSWER_MODEL",
            os.getenv("OPENAI_ANSWER_MODEL", "gpt-4.1-mini"),
        ),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        force_deterministic_embeddings=_bool_env(
            "PDF_QA_FORCE_DETERMINISTIC_EMBEDDINGS",
            _bool_env("FLUXDOCS_FORCE_DETERMINISTIC_EMBEDDINGS", force_deterministic),
        ),
        force_deterministic_answers=_bool_env(
            "PDF_QA_FORCE_DETERMINISTIC_ANSWERS",
            _bool_env("FLUXDOCS_FORCE_DETERMINISTIC_ANSWERS", force_deterministic),
        ),
        fail_on_openai_error=_bool_env(
            "PDF_QA_FAIL_ON_OPENAI_ERROR",
            _bool_env("FLUXDOCS_FAIL_ON_OPENAI_ERROR", False),
        ),
        deterministic_embedding_dimensions=max(
            32,
            _int_env(
                "PDF_QA_DETERMINISTIC_EMBEDDING_DIM",
                _int_env("FLUXDOCS_DETERMINISTIC_EMBEDDING_DIM", 384),
            ),
        ),
        chunk_target_words=max(
            80,
            _int_env(
                "PDF_QA_CHUNK_TARGET_WORDS",
                _int_env("FLUXDOCS_CHUNK_TARGET_WORDS", max(80, chunk_size // 4)),
            ),
        ),
        chunk_overlap_words=max(
            0,
            _int_env(
                "PDF_QA_CHUNK_OVERLAP_WORDS",
                _int_env("FLUXDOCS_CHUNK_OVERLAP_WORDS", max(0, chunk_overlap // 4)),
            ),
        ),
        retrieval_top_k=max(1, _int_env("PDF_QA_RETRIEVAL_TOP_K", _int_env("FLUXDOCS_RETRIEVAL_TOP_K", 6))),
        retrieval_min_score=min(
            1.0,
            max(
                0.0,
                _float_env(
                    "PDF_QA_RETRIEVAL_MIN_SCORE",
                    _float_env("FLUXDOCS_RETRIEVAL_MIN_SCORE", 0.18),
                ),
            ),
        ),
        vector_weight=min(1.0, max(0.0, _float_env("PDF_QA_VECTOR_WEIGHT", _float_env("FLUXDOCS_VECTOR_WEIGHT", 0.65)))),
        lexical_weight=min(1.0, max(0.0, _float_env("PDF_QA_LEXICAL_WEIGHT", _float_env("FLUXDOCS_LEXICAL_WEIGHT", 0.35)))),
        answer_max_output_tokens=max(
            128,
            _int_env(
                "PDF_QA_ANSWER_MAX_OUTPUT_TOKENS",
                _int_env("FLUXDOCS_ANSWER_MAX_OUTPUT_TOKENS", 650),
            ),
        ),
    )
