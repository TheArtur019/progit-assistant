"""Оркестрация ответа: поиск → порог отказа → Ollama → парсинг источников (M3)."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from progit_assistant.config import Config
from progit_assistant.generation.ollama_client import DEFAULT_NUM_CTX, DEFAULT_TOP_P
from progit_assistant.generation.prompts import (
    REFUSAL_TEXT,
    PromptError,
    build_messages,
)
from progit_assistant.retrieval.base import SearchResult

logger = logging.getLogger(__name__)

__all__ = [
    "AnswerError",
    "AnswerResult",
    "AnswerSource",
    "ChatClient",
    "answer_question",
    "answer_with_results",
    "parse_llm_response",
]

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_ANSWER_FIELD_RE = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)
_FOUND_FALSE_RE = re.compile(r'"found"\s*:\s*false\b', re.IGNORECASE)


class AnswerError(RuntimeError):
    """Ошибка оркестрации или разбора ответа LLM."""


class ChatClient(Protocol):
    """Интерфейс клиента генерации (OllamaClient или дублёр в тестах)."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        options: Mapping[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        timeout: float | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class AnswerSource:
    """Источник ответа: цитируемый чанк и его номер в контексте ``[n]``."""

    number: int
    chunk_id: str
    section_id: str
    source_file: str
    score: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать источник для CLI/UI/будущих eval-отчётов."""
        return {
            "number": self.number,
            "chunk_id": self.chunk_id,
            "section_id": self.section_id,
            "source_file": self.source_file,
            "score": float(self.score),
            "text": self.text,
        }


@dataclass(frozen=True)
class AnswerResult:
    """Ответ ассистента в формате spec §5.6: ``{answer, sources, found}``."""

    answer: str
    sources: list[AnswerSource]
    found: bool
    retrieved: list[SearchResult] = field(default_factory=list)
    used_llm: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Вернуть словарь с полями ``answer``, ``sources``, ``found``."""
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "found": self.found,
        }


class _InvalidPayload(ValueError):
    """Внутренняя ошибка валидации JSON-ответа модели."""


def _source_from_result(number: int, result: SearchResult) -> AnswerSource:
    return AnswerSource(
        number=number,
        chunk_id=result.chunk_id,
        section_id=result.section_id,
        source_file=result.source_file,
        score=result.score,
        text=result.text,
    )


def _sources_from_numbers(
    numbers: Sequence[int],
    results: Sequence[SearchResult],
) -> list[AnswerSource]:
    valid = _valid_numbers(numbers, len(results))
    return [_source_from_result(number, results[number - 1]) for number in valid]


def _refusal(
    results: Sequence[SearchResult] = (),
    *,
    used_llm: bool,
) -> AnswerResult:
    return AnswerResult(
        answer=REFUSAL_TEXT,
        sources=[],
        found=False,
        retrieved=list(results),
        used_llm=used_llm,
    )


def _valid_numbers(numbers: Sequence[int], n_sources: int) -> list[int]:
    valid: list[int] = []
    for number in numbers:
        if 1 <= number <= n_sources and number not in valid:
            valid.append(number)
    return valid


def _citations_from_text(text: str) -> list[int]:
    numbers: list[int] = []
    for match in _CITATION_RE.finditer(text):
        for part in match.group(1).split(","):
            if part.strip().isdigit():
                numbers.append(int(part.strip()))
    return _valid_numbers(numbers, 10**9)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    opening = re.match(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n?", cleaned)
    if opening:
        cleaned = cleaned[opening.end() :]
    if cleaned.rstrip().endswith("```"):
        cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Найти JSON-объект в ответе модели (допускаются ```json и текст вокруг)."""
    cleaned = _strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        first_error = str(exc)
    else:
        if isinstance(parsed, dict):
            return parsed, None
        return None, "JSON-ответ не является объектом"

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned, index)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, None
    return None, f"некорректный JSON: {first_error}"


def _coerce_found(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _normalize_source_numbers(value: Any) -> list[int] | None:
    if value is None:
        return []
    if not isinstance(value, list):
        return None
    numbers: list[int] = []
    for item in value:
        if isinstance(item, bool):
            return None
        if isinstance(item, int):
            numbers.append(item)
            continue
        if isinstance(item, str):
            stripped = item.strip().strip("[]").strip()
            if stripped.isdigit():
                numbers.append(int(stripped))
                continue
        return None
    return numbers


def _answer_from_json(obj: dict[str, Any], results: Sequence[SearchResult]) -> AnswerResult:
    found = _coerce_found(obj.get("found"))
    if found is None:
        raise _InvalidPayload("поле found должно быть true/false")
    raw_answer = obj.get("answer")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise _InvalidPayload("поле answer должно быть непустой строкой")

    source_numbers = _normalize_source_numbers(obj.get("sources", []))
    if source_numbers is None:
        raise _InvalidPayload("поле sources должно быть списком целых номеров")
    if not found:
        return _refusal(results, used_llm=True)

    answer = raw_answer.strip()
    if not _valid_numbers(source_numbers, len(results)):
        source_numbers = _citations_from_text(answer)
    sources = _sources_from_numbers(source_numbers, results)
    if not sources:
        logger.warning("Ollama вернул ответ found=true без ссылок на источники")
    return AnswerResult(
        answer=answer,
        sources=sources,
        found=True,
        retrieved=list(results),
        used_llm=True,
    )


def _looks_like_refusal(text: str) -> bool:
    lowered = text.casefold()
    if "в документации нет ответа" in lowered:
        return True
    return bool(_FOUND_FALSE_RE.search(text))


def _fallback_parse(raw_text: str, results: Sequence[SearchResult], reason: str) -> AnswerResult:
    """Разобрать не-JSON ответ: отказ или текст со ссылками ``[n]``."""
    logger.warning(
        "Невалидный JSON от Ollama (%s); применяю fallback-парсинг: %r",
        reason,
        raw_text[:200],
    )
    cleaned = _strip_code_fences(raw_text)
    if _looks_like_refusal(cleaned):
        return _refusal(results, used_llm=True)

    # Иногда модель отвечает почти-JSON (например, с одинарными кавычками или
    # обрывом): пробуем вытащить значение answer регулярным выражением.
    if cleaned.startswith("{"):
        match = _ANSWER_FIELD_RE.search(cleaned)
        if match:
            try:
                decoded = json.loads(f'"{match.group(1)}"')
            except json.JSONDecodeError:
                decoded = match.group(1)
            cleaned = decoded.strip()
        if not cleaned or cleaned.startswith("{"):
            raise AnswerError(f"Не удалось разобрать ответ Ollama как JSON: {reason}")

    if not cleaned:
        raise AnswerError("Ollama вернул пустой ответ")
    citations = _citations_from_text(cleaned)
    return AnswerResult(
        answer=cleaned,
        sources=_sources_from_numbers(citations, results),
        found=True,
        retrieved=list(results),
        used_llm=True,
    )


def parse_llm_response(raw_text: str, results: Sequence[SearchResult]) -> AnswerResult:
    """Разобрать ответ Ollama в ``AnswerResult``; при невалидном JSON — fallback."""
    if not isinstance(raw_text, str):
        raise AnswerError(f"Ответ Ollama должен быть строкой, получено {type(raw_text).__name__}")
    if not raw_text.strip():
        raise AnswerError("Ollama вернул пустой ответ")
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise AnswerError("results: ожидается последовательность SearchResult")
    checked_results = list(results)
    for index, result in enumerate(checked_results):
        if not isinstance(result, SearchResult):
            raise AnswerError(f"results[{index}]: ожидается SearchResult")

    obj, error = _extract_json_object(raw_text)
    if obj is not None:
        try:
            return _answer_from_json(obj, checked_results)
        except _InvalidPayload as exc:
            error = str(exc)
    return _fallback_parse(raw_text, checked_results, error or "неизвестная ошибка")


def answer_with_results(
    question: str,
    results: Sequence[SearchResult],
    client: ChatClient,
    cfg: Config,
) -> AnswerResult:
    """Получить ответ LLM по уже найденным фрагментам (без повторного поиска).

    Используется и в :func:`answer_question`, и в eval-прогоне, где поиск
    выполняется один раз с запасом до ``max(k_values)``.
    """
    if not isinstance(question, str) or not question.strip():
        raise AnswerError("Вопрос должен быть непустой строкой")
    threshold = cfg.generation.min_score
    if threshold is not None and not math.isfinite(threshold):
        raise AnswerError("generation.min_score: должно быть конечным числом или null")

    checked_question = question.strip()
    checked_results = list(results)
    if not checked_results:
        logger.info("Поиск не дал результатов — отказ без вызова Ollama")
        return _refusal(used_llm=False)
    if threshold is not None and max(result.score for result in checked_results) < threshold:
        logger.info(
            "Лучший score %.6f ниже порога generation.min_score=%.6f — отказ без вызова Ollama",
            max(result.score for result in checked_results),
            threshold,
        )
        return _refusal(checked_results, used_llm=False)

    try:
        messages = build_messages(checked_question, checked_results, style=cfg.generation.prompt)
    except PromptError as exc:
        raise AnswerError(str(exc)) from exc

    options = {
        "temperature": cfg.generation.temperature,
        "top_p": DEFAULT_TOP_P,
        "num_ctx": DEFAULT_NUM_CTX,
        "seed": cfg.seed,
    }
    raw = client.chat(
        model=cfg.generation.model,
        messages=messages,
        options=options,
        json_mode=True,
        think=False,
    )
    return parse_llm_response(raw, checked_results)


def answer_question(
    question: str,
    retriever: Any,
    client: ChatClient,
    cfg: Config,
) -> AnswerResult:
    """Найти фрагменты, получить ответ LLM и вернуть его с источниками.

    Если поиск ничего не дал или лучший score ниже ``generation.min_score``,
    возвращается канонический отказ без вызова Ollama.
    """
    if not isinstance(question, str) or not question.strip():
        raise AnswerError("Вопрос должен быть непустой строкой")
    results = retriever.search(question.strip())
    return answer_with_results(question, results, client, cfg)
