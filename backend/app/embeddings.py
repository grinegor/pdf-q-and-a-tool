from __future__ import annotations

import array
import hashlib
import math
import re
import sys
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Iterable

from openai import OpenAI

from backend.app.config import get_settings


MOCK_DIMENSIONS = 384


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    provider: str
    model: str
    dimensions: int


class EmbeddingService:
    def __init__(self, settings):
        self.settings = settings

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        text_list = list(texts)
        if not text_list:
            return EmbeddingBatch([], "deterministic", "mock-hash", 0)
        try:
            vectors = embed_texts(text_list)
            provider = "deterministic" if _uses_mock(self.settings) else "openai"
            model = (
                f"mock-hash-{MOCK_DIMENSIONS}"
                if provider == "deterministic"
                else self.settings.embedding_model
            )
        except Exception:
            if getattr(self.settings, "fail_on_openai_error", False):
                raise
            vectors = [mock_embedding(text) for text in text_list]
            provider = "deterministic"
            model = f"mock-hash-{MOCK_DIMENSIONS}"
        dimensions = len(vectors[0]) if vectors else 0
        return EmbeddingBatch(vectors, provider, model, dimensions)


def embed_texts(texts: Iterable[str]) -> list[list[float]]:
    text_list = list(texts)
    settings = get_settings()
    use_mock = settings.ai_mode in {"mock", "deterministic", "offline", "test"} or (
        settings.ai_mode == "auto" and not settings.openai_api_key
    )
    if use_mock:
        return [mock_embedding(text) for text in text_list]

    try:
        client = OpenAI(api_key=settings.openai_api_key)
        response = client.embeddings.create(model=settings.embedding_model, input=text_list)
        return [item.embedding for item in response.data]
    except Exception:
        if getattr(settings, "fail_on_openai_error", False):
            raise
        return [mock_embedding(text) for text in text_list]


def _uses_mock(settings) -> bool:
    return settings.ai_mode in {"mock", "deterministic", "offline", "test"} or (
        settings.ai_mode == "auto" and not settings.openai_api_key
    )


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]


def mock_embedding(text: str) -> list[float]:
    vector = [0.0] * MOCK_DIMENSIONS
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % MOCK_DIMENSIONS
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return normalize(vector)


def normalize(vector: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        return vector
    return [value / magnitude for value in vector]


def vector_to_blob(vector: list[float]) -> bytes:
    values = array.array("f", vector)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def blob_to_vector(blob: bytes) -> list[float]:
    values = array.array("f")
    values.frombytes(blob)
    if sys.byteorder != "little":
        values.byteswap()
    return list(values)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))
