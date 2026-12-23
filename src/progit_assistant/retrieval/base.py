"""Общие типы, константы и ошибки поиска (этап M2.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from progit_assistant.chunking import Chunk

__all__ = [
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "RETRIEVAL_MODES",
    "QueryEncoder",
    "RetrievalError",
    "SearchResult",
    "make_search_result",
    "validate_positive_int",
    "validate_query",
]

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20
DEFAULT_RRF_K = 60
RETRIEVAL_MODES = ("dense", "sparse", "hybrid")


class RetrievalError(RuntimeError):
    """Ошибка поиска: некорректный запрос, параметры или выдача ретривера."""


@dataclass(frozen=True)
class SearchResult:
    """Найденный чанк в формате ответа spec §5.5."""

    chunk_id: str
    score: float
    section_id: str
    source_file: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать результат в словарь с пятью полями spec §5.5."""
        return {
            "chunk_id": self.chunk_id,
            "score": float(self.score),
            "section_id": self.section_id,
            "source_file": self.source_file,
            "text": self.text,
        }


class QueryEncoder(Protocol):
    """Минимальный интерфейс кодировщика запросов (Embedder или дублёр в тестах)."""

    def encode_query(self, query: str) -> Any: ...


def validate_query(query: Any, context: str) -> str:
    """Проверить, что вопрос — непустая строка."""
    if not isinstance(query, str):
        raise RetrievalError(
            f"{context}: вопрос должен быть строкой, получено {type(query).__name__}"
        )
    if not query.strip():
        raise RetrievalError(f"{context}: пустой вопрос")
    return query


def validate_positive_int(value: Any, name: str) -> int:
    """Проверить, что параметр — целое число > 0 (bool не принимается)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RetrievalError(f"{name}: должно быть целым числом > 0")
    return value


def make_search_result(chunk: Chunk, score: Any, *, context: str) -> SearchResult:
    """Собрать ``SearchResult`` из чанка и конечной числовой оценки."""
    try:
        value = float(score)
    except (TypeError, ValueError) as exc:
        raise RetrievalError(f"{context}: некорректная оценка {score!r}") from exc
    if not math.isfinite(value):
        raise RetrievalError(f"{context}: нечисловая оценка {value!r}")
    return SearchResult(
        chunk_id=chunk.chunk_id,
        score=value,
        section_id=chunk.section_id,
        source_file=chunk.source_file,
        text=chunk.text,
    )
