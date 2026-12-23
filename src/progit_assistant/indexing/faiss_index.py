"""FAISS-индекс для dense-поиска по нормализованным эмбеддингам (этап M2.2).

Используется ``IndexFlatIP`` (точное скалярное произведение): после L2-нормализации
векторов оно равно косинусной близости. Векторы документов и запросов нормализуются
здесь повторно, чтобы индекс и поиск не зависели от того, насколько аккуратно их
подготовил вызывающий код.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np

__all__ = ["FaissError", "FaissIndex"]


class FaissError(RuntimeError):
    """Ошибка построения, сохранения, загрузки или поиска FAISS-индекса."""


def _normalize_matrix(vectors: Any, what: str) -> np.ndarray:
    """Проверить матрицу ``(n, dim)`` и вернуть float32-строки единичной L2-нормы."""
    try:
        array = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise FaissError(f"{what}: не удалось преобразовать в числовой массив: {exc}") from exc

    if array.ndim != 2:
        raise FaissError(
            f"{what}: ожидается двумерный массив (n, dim), получено измерение {array.ndim}"
        )
    if array.shape[1] <= 0:
        raise FaissError(f"{what}: размерность векторов должна быть > 0")

    if array.shape[0] == 0:
        return np.empty((0, array.shape[1]), dtype=np.float32)

    norms = np.linalg.norm(array.astype(np.float64, copy=False), axis=1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise FaissError(f"{what}: нулевой или нечисловой вектор")
    normalized = (array.astype(np.float64, copy=False) / norms).astype(np.float32)
    return np.ascontiguousarray(normalized, dtype=np.float32)


class FaissIndex:
    """Обёртка над ``faiss.IndexFlatIP`` с L2-нормализацией и удобным поиском."""

    def __init__(self, index: Any) -> None:
        if not isinstance(index, faiss.IndexFlatIP):
            raise FaissError(f"Ожидался faiss.IndexFlatIP, получено {type(index).__name__}")
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise FaissError("FAISS-индекс должен использовать метрику inner product")
        if index.d is None or int(index.d) <= 0:
            raise FaissError("FAISS-индекс имеет некорректную размерность")
        self._index = index

    @classmethod
    def build(cls, vectors: Any) -> FaissIndex:
        """Построить точный индекс по векторам ``(n, dim)`` (нормализует их)."""
        matrix = _normalize_matrix(vectors, "faiss.build")
        index = faiss.IndexFlatIP(int(matrix.shape[1]))
        if matrix.shape[0] > 0:
            index.add(matrix)
        return cls(index)

    @property
    def dimension(self) -> int:
        """Размерность векторов индекса."""
        return int(self._index.d)

    @property
    def count(self) -> int:
        """Число векторов (чанков) в индексе."""
        return int(self._index.ntotal)

    def search(
        self,
        queries: Any,
        k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Найти top-k по косинусу.

        ``queries`` — вектор ``(dim,)`` или матрица ``(n, dim)``. Возвращает
        ``(scores, indices)``: для одного запроса — одномерные массивы ``(k,)``,
        для матрицы — двумерные ``(n, k)``. Если в индексе меньше ``k`` векторов
        или он пуст, возвращаются только реально найденные элементы.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise FaissError("faiss.search: k должно быть целым числом > 0")

        try:
            query_array = np.asarray(queries, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise FaissError(f"faiss.search: не удалось преобразовать запрос: {exc}") from exc
        single = query_array.ndim == 1
        if single:
            query_array = query_array.reshape(1, -1)
        matrix = _normalize_matrix(query_array, "faiss.search")
        if matrix.shape[1] != self.dimension:
            raise FaissError(
                f"faiss.search: размерность запроса {matrix.shape[1]} "
                f"не совпадает с размерностью индекса {self.dimension}"
            )

        n_queries = int(matrix.shape[0])
        effective_k = min(k, self.count)
        if n_queries == 0 or effective_k == 0:
            scores = np.empty((n_queries, 0), dtype=np.float32)
            ids = np.empty((n_queries, 0), dtype=np.int64)
        else:
            try:
                raw_scores, raw_ids = self._index.search(matrix, effective_k)
            except Exception as exc:
                raise FaissError(f"Ошибка поиска в FAISS-индексе: {exc}") from exc
            scores = np.asarray(raw_scores, dtype=np.float32)
            ids = np.asarray(raw_ids, dtype=np.int64)
            # На всякий случай отбрасываем «пустые» позиции FAISS (-1).
            if np.any(ids < 0):
                scores = np.where(ids < 0, -np.inf, scores)
            scores = scores.reshape(n_queries, effective_k)
            ids = ids.reshape(n_queries, effective_k)

        if single:
            return scores[0], ids[0]
        return scores, ids

    def save(self, path: str | Path) -> None:
        """Сохранить индекс в файл (родительские каталоги создаются)."""
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(target))
        except Exception as exc:
            raise FaissError(f"Не удалось сохранить FAISS-индекс {target}: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> FaissIndex:
        """Загрузить индекс, сохранённый :meth:`save`."""
        source = Path(path)
        if not source.is_file():
            raise FaissError(f"FAISS-индекс не найден: {source}")
        try:
            index = faiss.read_index(str(source))
        except Exception as exc:
            raise FaissError(f"Не удалось прочитать FAISS-индекс {source}: {exc}") from exc
        return cls(index)
