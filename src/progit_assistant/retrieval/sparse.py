"""Разреженный (sparse) поиск по BM25-индексу (этап M2.3)."""

from __future__ import annotations

from progit_assistant.indexing import LoadedIndex
from progit_assistant.retrieval.base import (
    DEFAULT_TOP_K,
    RetrievalError,
    SearchResult,
    make_search_result,
    validate_positive_int,
    validate_query,
)

__all__ = ["SparseRetriever"]


class SparseRetriever:
    """Top-k чанков по BM25-оценке."""

    def __init__(self, index: LoadedIndex) -> None:
        self.index = index

    def search(self, query: str, k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """Найти до ``k`` чанков с положительной BM25-оценкой.

        Если в запросе нет токенов или ни один документ не совпал, возвращается
        пустой список.
        """
        checked_query = validate_query(query, "sparse.search")
        checked_k = validate_positive_int(k, "sparse.search: k")
        if not self.index.chunks:
            return []

        try:
            hits = self.index.bm25.search(checked_query, k=checked_k)
        except Exception as exc:
            raise RetrievalError(f"sparse.search: ошибка BM25: {exc}") from exc

        results: list[SearchResult] = []
        for doc_id, score in hits:
            index = int(doc_id)
            if index < 0 or index >= len(self.index.chunks):
                raise RetrievalError(
                    f"sparse.search: BM25 вернул индекс {index} вне metadata "
                    f"(чанков: {len(self.index.chunks)})"
                )
            results.append(
                make_search_result(self.index.chunks[index], score, context="sparse.search")
            )
        return results
