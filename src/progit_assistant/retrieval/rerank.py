"""Реранкер Qwen3-Reranker-0.6B для top-20 → top-5 (этап M2.3).

Модель опциональна: при `retrieval.rerank.enabled: true` она загружается лениво
при первом поиске. Если модель не скачана/недоступна, выбрасывается
``RerankError`` с командой для скачивания — без тихого fallback на порядок
исходного поиска.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from progit_assistant.indexing import EmbeddingError, resolve_device
from progit_assistant.retrieval.base import (
    DEFAULT_TOP_K,
    RetrievalError,
    SearchResult,
    validate_positive_int,
    validate_query,
)

__all__ = [
    "DEFAULT_RERANK_BATCH_SIZE",
    "DEFAULT_RERANK_MAX_LENGTH",
    "DEFAULT_RERANK_MODEL",
    "Qwen3Reranker",
    "RerankError",
    "Reranker",
    "load_qwen3_reranker",
    "resolve_reranker_source",
]

DEFAULT_RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_RERANK_BATCH_SIZE = 16
DEFAULT_RERANK_MAX_LENGTH = 1024


class RerankError(RetrievalError):
    """Ошибка загрузки модели реранкера или реранжирования кандидатов."""


class Reranker(Protocol):
    """Интерфейс реранкера (Qwen3Reranker или дублёр в тестах)."""

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[SearchResult]: ...


def _download_hint() -> str:
    return (
        f" Скачайте модель: `uv run hf download {DEFAULT_RERANK_MODEL} --local-dir <папка>` "
        "и укажите путь в retrieval.rerank.model (или отключите retrieval.rerank.enabled)."
    )


def resolve_reranker_source(model: str | Path) -> str:
    """Разрешить ``retrieval.rerank.model``: локальная папка или имя HF-модели."""
    if not isinstance(model, (str, Path)):
        raise RerankError(
            f"retrieval.rerank.model: ожидается строка или путь, получено {type(model).__name__}"
        )
    raw = str(model).strip()
    if not raw:
        raise RerankError("retrieval.rerank.model: пустое имя или путь модели")

    path = Path(raw).expanduser()
    if path.is_dir():
        return str(path.resolve())

    looks_like_path = (
        path.is_absolute()
        or raw.startswith((".", "~"))
        or "\\" in raw
        or bool(re.match(r"^[A-Za-z]:[/\\]", raw))
    )
    if looks_like_path:
        raise RerankError(f"Локальная модель реранкера не найдена: {path}.{_download_hint()}")
    return raw


def _resolve_reranker_device(device: str) -> str:
    try:
        return resolve_device(device)
    except EmbeddingError as exc:
        raise RerankError(f"Реранкер: {exc}") from exc


def load_qwen3_reranker(
    source: str,
    device: str,
    *,
    max_length: int = DEFAULT_RERANK_MAX_LENGTH,
) -> Any:
    """Загрузить ``CrossEncoder`` для Qwen3-Reranker из локальной папки или HF."""
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise RerankError("rerank: max_length должно быть целым числом > 0")
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - зависимость есть в pyproject
        raise RerankError("Не установлен sentence-transformers: выполните `uv sync`") from exc

    local_only = Path(source).is_dir()
    load_kwargs: dict[str, Any] = {
        "device": device,
        "local_files_only": local_only,
        "max_length": max_length,
    }
    if device == "cpu":
        # Qwen3-Reranker размечен как bfloat16; на CPU без аппаратной поддержки
        # bf16 надёжнее и быстрее считать во float32.
        try:
            import torch
        except ImportError:
            pass
        else:
            load_kwargs["model_kwargs"] = {"dtype": torch.float32}
    try:
        return CrossEncoder(source, **load_kwargs)
    except Exception as exc:
        if local_only:
            hint = f" Проверьте файлы локальной модели в {source} или отключите rerank."
        else:
            hint = _download_hint()
        raise RerankError(f"Не удалось загрузить реранкер {source!r}: {exc}.{hint}") from exc


class Qwen3Reranker:
    """Лениво загружаемый CrossEncoder-реранкер Qwen3-Reranker-0.6B."""

    def __init__(
        self,
        model: str | Path = DEFAULT_RERANK_MODEL,
        *,
        device: str = "auto",
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        encoder: Any | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise RerankError("rerank: batch_size должно быть целым числом > 0")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise RerankError("rerank: max_length должно быть целым числом > 0")
        source = resolve_reranker_source(model)
        self.model = source
        self.source = source
        self.device = _resolve_reranker_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self._encoder = encoder

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = load_qwen3_reranker(
                self.source,
                self.device,
                max_length=self.max_length,
            )
        return self._encoder

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[SearchResult]:
        """Переупорядочить кандидатов моделью и вернуть top-``top_k``.

        ``score`` результата — логит реранкера (чем больше, тем релевантнее).
        Исходные объекты ``SearchResult`` не изменяются.
        """
        try:
            checked_query = validate_query(query, "rerank")
            checked_top_k = validate_positive_int(top_k, "rerank: top_k")
        except RetrievalError as exc:
            raise RerankError(str(exc)) from exc
        if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
            raise RerankError("rerank: ожидается последовательность SearchResult")
        items = list(results)
        for index, item in enumerate(items):
            if not isinstance(item, SearchResult):
                raise RerankError(
                    f"rerank: элемент [{index}] должен быть SearchResult, "
                    f"получено {type(item).__name__}"
                )
        if not items:
            return []

        pairs = [(checked_query, item.text) for item in items]
        try:
            encoder = self._get_encoder()
            raw_scores = encoder.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except RerankError:
            raise
        except Exception as exc:
            raise RerankError(
                f"Ошибка реранжирования моделью {self.model!r}: {exc}. "
                "Проверьте доступность модели реранкера или отключите retrieval.rerank.enabled."
            ) from exc

        try:
            scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise RerankError(f"rerank: модель вернула некорректные оценки: {exc}") from exc
        if scores.size != len(items):
            raise RerankError(f"rerank: модель вернула {scores.size} оценок вместо {len(items)}")
        if not np.isfinite(scores).all():
            raise RerankError("rerank: модель вернула нечисловые оценки")

        order = sorted(range(len(items)), key=lambda i: (-float(scores[i]), i))
        return [replace(items[i], score=float(scores[i])) for i in order[:checked_top_k]]
