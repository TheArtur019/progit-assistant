"""Гибридный поиск: Reciprocal Rank Fusion плотной и разреженной выдачи (M2.3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from progit_assistant.indexing import LoadedIndex
from progit_assistant.retrieval.base import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    QueryEncoder,
    RetrievalError,
    SearchResult,
    validate_positive_int,
    validate_query,
)
from progit_assistant.retrieval.dense import DenseRetriever
from progit_assistant.retrieval.sparse import SparseRetriever

__all__ = ["HybridRetriever", "reciprocal_rank_fusion"]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Слить ранжированные списки идентификаторов формулой RRF.

    ``score(id) = sum(1 / (k + rank))`` по всем спискам, где ``rank`` начинается
    с 1. Возвращает пары ``(id, score)`` по убыванию score; при равенстве —
    по лучшему (минимальному) рангу, затем по идентификатору. ``k`` — константа
    RRF (по умолчанию 60), ``top_k`` — необязательное ограничение длины выдачи.
    """
    rrf_k = validate_positive_int(k, "rrf: k")
    limit = None if top_k is None else validate_positive_int(top_k, "rrf: top_k")
    if isinstance(rankings, (str, bytes)) or not isinstance(rankings, Sequence):
        raise RetrievalError("rrf: rankings должен быть последовательностью списков")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for list_index, ranking in enumerate(rankings):
        if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
            raise RetrievalError(f"rrf: выдача #{list_index} должна быть списком идентификаторов")
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if not isinstance(item, str) or not item.strip():
                raise RetrievalError(
                    f"rrf: выдача #{list_index}, позиция {rank}: "
                    "идентификатор должен быть непустой строкой"
                )
            if item in seen:
                raise RetrievalError(f"rrf: выдача #{list_index} содержит дубликат {item!r}")
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (rrf_k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)

    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))
    return ordered[:limit] if limit is not None else ordered


class HybridRetriever:
    """RRF-слияние dense и sparse выдачи с глубиной кандидатов ``candidate_k``."""

    def __init__(
        self,
        index: LoadedIndex,
        embedder: QueryEncoder,
        *,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.index = index
        self.rrf_k = validate_positive_int(rrf_k, "hybrid: rrf_k")
        self.dense = DenseRetriever(index, embedder)
        self.sparse = SparseRetriever(index)

    def search(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        *,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> list[SearchResult]:
        """Dense и sparse берут по ``candidate_k`` чанков, RRF возвращает top-``k``."""
        checked_query = validate_query(query, "hybrid.search")
        checked_k = validate_positive_int(k, "hybrid.search: k")
        checked_candidates = validate_positive_int(candidate_k, "hybrid.search: candidate_k")
        if checked_candidates < checked_k:
            raise RetrievalError("hybrid.search: candidate_k должно быть >= k")
        if not self.index.chunks:
            return []

        dense_results = self.dense.search(checked_query, k=checked_candidates)
        sparse_results = self.sparse.search(checked_query, k=checked_candidates)
        rankings = [
            [result.chunk_id for result in dense_results],
            [result.chunk_id for result in sparse_results],
        ]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, top_k=checked_k)

        by_id: dict[str, SearchResult] = {}
        for result in [*dense_results, *sparse_results]:
            by_id.setdefault(result.chunk_id, result)
        return [replace(by_id[chunk_id], score=float(score)) for chunk_id, score in fused]
