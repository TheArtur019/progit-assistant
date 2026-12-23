"""Оркестратор поиска по конфигу: режим, top-k/candidate-k и реранкер (M2.3)."""

from __future__ import annotations

from progit_assistant.config import Config
from progit_assistant.indexing import Embedder, EmbeddingError, LoadedIndex
from progit_assistant.retrieval.base import (
    RETRIEVAL_MODES,
    QueryEncoder,
    RetrievalError,
    SearchResult,
    validate_positive_int,
    validate_query,
)
from progit_assistant.retrieval.dense import DenseRetriever
from progit_assistant.retrieval.hybrid import HybridRetriever
from progit_assistant.retrieval.rerank import Qwen3Reranker, Reranker
from progit_assistant.retrieval.sparse import SparseRetriever

__all__ = ["Retriever", "build_retriever"]


class Retriever:
    """Поиск по загруженному индексу с параметрами ``config.retrieval``.

    Без реранкера возвращается top-``top_k`` выбранного режима. С включённым
    реранкером базовый поиск (dense/sparse/hybrid) готовит до ``candidate_k``
    кандидатов, после чего реранкер переупорядочивает их в top-``top_k``.
    """

    def __init__(
        self,
        index: LoadedIndex,
        cfg: Config,
        *,
        embedder: QueryEncoder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        retrieval = cfg.retrieval
        if retrieval.mode not in RETRIEVAL_MODES:
            raise RetrievalError(f"retrieval.mode: {retrieval.mode!r} не из {RETRIEVAL_MODES}")
        self.mode = retrieval.mode
        self.index = index
        self.top_k = validate_positive_int(retrieval.top_k, "retrieval.top_k")
        self.candidate_k = validate_positive_int(retrieval.candidate_k, "retrieval.candidate_k")
        if self.candidate_k < self.top_k:
            raise RetrievalError("retrieval.candidate_k: должно быть >= retrieval.top_k")
        self.rrf_k = validate_positive_int(retrieval.rrf_k, "retrieval.rrf_k")

        encoder = embedder
        if self.mode in ("dense", "hybrid") and encoder is None:
            try:
                encoder = Embedder.from_config(cfg.embedding)
            except EmbeddingError as exc:
                raise RetrievalError(f"Не удалось подготовить эмбеддер для поиска: {exc}") from exc

        self._dense: DenseRetriever | None = None
        self._sparse: SparseRetriever | None = None
        self._hybrid: HybridRetriever | None = None
        if self.mode == "dense":
            assert encoder is not None
            self._dense = DenseRetriever(index, encoder)
        elif self.mode == "sparse":
            self._sparse = SparseRetriever(index)
        else:
            assert encoder is not None
            self._hybrid = HybridRetriever(index, encoder, rrf_k=self.rrf_k)

        self.reranker: Reranker | None
        if retrieval.rerank.enabled:
            self.reranker = (
                reranker
                if reranker is not None
                else Qwen3Reranker(retrieval.rerank.model, device=cfg.embedding.device)
            )
        else:
            self.reranker = None

    def search(self, query: str) -> list[SearchResult]:
        """Найти релевантные чанки по вопросу с учётом настроек конфига."""
        checked_query = validate_query(query, "retriever.search")
        if not self.index.chunks:
            return []
        reranking = self.reranker is not None
        target_k = self.candidate_k if reranking else self.top_k

        if self._dense is not None:
            candidates = self._dense.search(checked_query, k=target_k)
        elif self._sparse is not None:
            candidates = self._sparse.search(checked_query, k=target_k)
        else:
            assert self._hybrid is not None
            candidates = self._hybrid.search(
                checked_query,
                k=target_k,
                candidate_k=self.candidate_k,
            )

        if self.reranker is None:
            return candidates[: self.top_k]
        candidates = candidates[: self.candidate_k]
        if not candidates:
            return []
        return self.reranker.rerank(checked_query, candidates, top_k=self.top_k)


def build_retriever(
    index: LoadedIndex,
    cfg: Config,
    *,
    embedder: QueryEncoder | None = None,
    reranker: Reranker | None = None,
) -> Retriever:
    """Собрать :class:`Retriever` по полному конфигу и загруженному индексу."""
    return Retriever(index, cfg, embedder=embedder, reranker=reranker)
