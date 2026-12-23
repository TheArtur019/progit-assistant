"""Плотный (dense) поиск по FAISS-индексу (этап M2.3)."""

from __future__ import annotations

from progit_assistant.indexing import LoadedIndex
from progit_assistant.retrieval.base import (
    DEFAULT_TOP_K,
    QueryEncoder,
    RetrievalError,
    SearchResult,
    make_search_result,
    validate_positive_int,
    validate_query,
)

__all__ = ["DenseRetriever"]


class DenseRetriever:
    """Top-k чанков по косинусной близости через FAISS и эмбеддер запросов."""

    def __init__(self, index: LoadedIndex, embedder: QueryEncoder) -> None:
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """Найти до ``k`` ближайших к запросу чанков (порядок — по убыванию score)."""
        checked_query = validate_query(query, "dense.search")
        checked_k = validate_positive_int(k, "dense.search: k")
        if not self.index.chunks:
            return []

        try:
            vector = self.embedder.encode_query(checked_query)
        except Exception as exc:
            raise RetrievalError(f"dense.search: не удалось закодировать запрос: {exc}") from exc

        try:
            scores, ids = self.index.faiss.search(vector, k=checked_k)
        except Exception as exc:
            raise RetrievalError(f"dense.search: ошибка FAISS: {exc}") from exc

        results: list[SearchResult] = []
        for score, doc_id in zip(scores, ids, strict=True):
            index = int(doc_id)
            if index < 0 or index >= len(self.index.chunks):
                raise RetrievalError(
                    f"dense.search: FAISS вернул индекс {index} вне metadata "
                    f"(чанков: {len(self.index.chunks)})"
                )
            results.append(
                make_search_result(self.index.chunks[index], score, context="dense.search")
            )
        return results
