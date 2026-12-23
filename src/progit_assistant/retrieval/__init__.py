"""Поиск по индексу: dense, sparse, hybrid (RRF) и реранкер (этап M2.3)."""

from __future__ import annotations

from progit_assistant.retrieval.base import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    RETRIEVAL_MODES,
    QueryEncoder,
    RetrievalError,
    SearchResult,
)
from progit_assistant.retrieval.dense import DenseRetriever
from progit_assistant.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from progit_assistant.retrieval.pipeline import Retriever, build_retriever
from progit_assistant.retrieval.rerank import (
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_MODEL,
    Qwen3Reranker,
    Reranker,
    RerankError,
    load_qwen3_reranker,
    resolve_reranker_source,
)
from progit_assistant.retrieval.sparse import SparseRetriever

__all__ = [
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RERANK_BATCH_SIZE",
    "DEFAULT_RERANK_MAX_LENGTH",
    "DEFAULT_RERANK_MODEL",
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "RETRIEVAL_MODES",
    "DenseRetriever",
    "HybridRetriever",
    "QueryEncoder",
    "Qwen3Reranker",
    "RerankError",
    "Reranker",
    "RetrievalError",
    "Retriever",
    "SearchResult",
    "SparseRetriever",
    "build_retriever",
    "load_qwen3_reranker",
    "reciprocal_rank_fusion",
    "resolve_reranker_source",
]
