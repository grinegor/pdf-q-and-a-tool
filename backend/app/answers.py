from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import Settings
from .models import Citation
from .retrieval import ScoredChunk

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    citations: list[Citation]
    insufficient_evidence: bool
    confidence: float
    provider: str
    model: str


class AnswerService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    async def generate(
        self,
        *,
        question: str,
        hits: list[ScoredChunk],
        min_score: float,
    ) -> GeneratedAnswer:
        if not has_enough_evidence(question, hits, min_score=min_score):
            return insufficient_answer(question, self.settings.answer_model)

        citations = build_citations(question, hits)
        if self._should_use_openai:
            try:
                return await self._generate_with_openai(question, hits, citations)
            except Exception:
                if self.settings.fail_on_openai_error:
                    raise

        return deterministic_answer(question, hits, citations, self.settings.answer_model)

    @property
    def _should_use_openai(self) -> bool:
        return bool(self.settings.openai_api_key and not self.settings.force_deterministic_answers)

    async def _generate_with_openai(
        self,
        question: str,
        hits: list[ScoredChunk],
        citations: list[Citation],
    ) -> GeneratedAnswer:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.settings.openai_api_key)

        prompt = build_prompt(question, hits)
        response_text = await self._call_responses_api(prompt)
        parsed = parse_json_object(response_text)
        if parsed is None:
            return deterministic_answer(question, hits, citations, self.settings.answer_model)

        cited_ids = {str(item) for item in parsed.get("citations", [])}
        selected_citations = [
            citation for citation in citations if citation.citation_id in cited_ids
        ] or citations[:2]
        insufficient = bool(parsed.get("insufficient_evidence", False))
        answer = str(parsed.get("answer", "")).strip()
        if insufficient or not answer:
            return insufficient_answer(question, self.settings.answer_model, provider="openai")
        confidence = clamp_float(parsed.get("confidence", confidence_from_hits(hits)), 0.0, 1.0)
        return GeneratedAnswer(
            answer=answer,
            citations=selected_citations,
            insufficient_evidence=False,
            confidence=confidence,
            provider="openai",
            model=self.settings.answer_model,
        )

    async def _call_responses_api(self, prompt: str) -> str:
        instructions = (
            "Answer PDF questions using only the supplied excerpts. "
            "Return only valid JSON with keys answer, citations, "
            "insufficient_evidence, and confidence. Citation values must be excerpt IDs."
        )
        response = await self._client.responses.create(
            model=self.settings.answer_model,
            instructions=instructions,
            input=prompt,
            max_output_tokens=self.settings.answer_max_output_tokens,
        )
        output_text = getattr(response, "output_text", None)
        if output_text:
            return str(output_text)
        return str(response)


def build_prompt(question: str, hits: list[ScoredChunk]) -> str:
    excerpts = []
    for index, hit in enumerate(hits, start=1):
        page_label = format_page_label(hit.chunk.page_start, hit.chunk.page_end)
        excerpts.append(
            f"[C{index}] {hit.chunk.source_name}{page_label}\n{hit.chunk.text}"
        )
    return (
        f"Question:\n{question}\n\n"
        "Excerpts:\n"
        + "\n\n".join(excerpts)
        + "\n\nUse only these excerpts. If they do not answer the question, set "
        "insufficient_evidence to true and explain that there is not enough evidence."
    )


def deterministic_answer(
    question: str,
    hits: list[ScoredChunk],
    citations: list[Citation],
    model: str,
) -> GeneratedAnswer:
    question_tokens = content_tokens(question)
    candidates: list[tuple[float, str, str]] = []
    for index, hit in enumerate(hits, start=1):
        for sentence in split_sentences(hit.chunk.text):
            overlap = len(question_tokens & content_tokens(sentence))
            if overlap:
                candidates.append((overlap + hit.score, sentence, f"C{index}"))

    if not candidates:
        return insufficient_answer(question, model)

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, str]] = []
    seen = set()
    for _score, sentence, citation_id in candidates:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        selected.append((sentence, citation_id))
        seen.add(normalized)
        if len(selected) == 3:
            break

    answer_parts = [f"{sentence} [{citation_id}]" for sentence, citation_id in selected]
    selected_ids = {citation_id for _sentence, citation_id in selected}
    selected_citations = [
        citation for citation in citations if citation.citation_id in selected_ids
    ]
    return GeneratedAnswer(
        answer=" ".join(answer_parts),
        citations=selected_citations,
        insufficient_evidence=False,
        confidence=confidence_from_hits(hits),
        provider="deterministic",
        model="extractive-fallback",
    )


def insufficient_answer(
    _question: str,
    model: str,
    *,
    provider: str = "deterministic",
) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="I do not have enough evidence in the indexed PDF content to answer that.",
        citations=[],
        insufficient_evidence=True,
        confidence=0.0,
        provider=provider,
        model=model if provider == "openai" else "extractive-fallback",
    )


def has_enough_evidence(
    question: str,
    hits: list[ScoredChunk],
    *,
    min_score: float,
) -> bool:
    if not hits or hits[0].score < min_score:
        return False
    question_tokens = content_tokens(question)
    if not question_tokens:
        return True
    best_hits = hits[:3]
    combined_text = " ".join(hit.chunk.text for hit in best_hits)
    overlap_count = len(question_tokens & content_tokens(combined_text))
    if len(question_tokens) > 1 and overlap_count < 2:
        return False
    overlap_ratio = overlap_count / len(question_tokens)
    return overlap_ratio >= 0.15 or any(hit.lexical_score > 0 for hit in best_hits)


def build_citations(question: str, hits: list[ScoredChunk]) -> list[Citation]:
    return [
        Citation(
            citation_id=f"C{index}",
            chunk_id=hit.chunk.chunk_id,
            document_id=hit.chunk.document_id,
            source_name=hit.chunk.source_name,
            document_name=hit.chunk.source_name,
            page_start=hit.chunk.page_start,
            page_end=hit.chunk.page_end,
            page_number=hit.chunk.page_start,
            page_range=format_page_label(hit.chunk.page_start, hit.chunk.page_end).lstrip(", "),
            quote=best_quote(question, hit.chunk.text),
            excerpt=best_quote(question, hit.chunk.text),
            score=round(hit.score, 4),
            relevance_score=round(hit.score, 4),
        )
        for index, hit in enumerate(hits, start=1)
    ]


def best_quote(question: str, text: str, *, max_chars: int = 420) -> str:
    question_tokens = content_tokens(question)
    sentences = split_sentences(text)
    if not sentences:
        return text[:max_chars].strip()
    best = max(
        sentences,
        key=lambda sentence: len(question_tokens & content_tokens(sentence)),
    )
    if len(best) <= max_chars:
        return best.strip()
    return best[: max_chars - 1].rstrip() + "..."


def split_sentences(text: str) -> list[str]:
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text) if sentence.strip()]
    if len(sentences) == 1 and len(sentences[0]) > 700:
        return [sentences[0][index : index + 350].strip() for index in range(0, len(sentences[0]), 350)]
    return sentences


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def confidence_from_hits(hits: list[ScoredChunk]) -> float:
    if not hits:
        return 0.0
    top_scores = [hit.score for hit in hits[:3]]
    return round(max(0.0, min(1.0, sum(top_scores) / len(top_scores))), 4)


def format_page_label(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return ""
    if page_end is None or page_end == page_start:
        return f", p. {page_start}"
    return f", pp. {page_start}-{page_end}"


def parse_json_object(raw: str) -> dict | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None


def clamp_float(value: object, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return minimum
    return max(minimum, min(maximum, number))
