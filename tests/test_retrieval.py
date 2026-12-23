"""Тесты поиска M2.3: игрушечный корпус, dense, sparse, RRF, hybrid, конфиг."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import progit_assistant.retrieval.pipeline as pipeline_module
import progit_assistant.retrieval.rerank as rerank_module
from progit_assistant.chunking import Chunk
from progit_assistant.config import Config, RetrievalConfig, config_from_dict, load_config
from progit_assistant.indexing import BM25Index, Embedder, FaissIndex, LoadedIndex
from progit_assistant.retrieval import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    DenseRetriever,
    HybridRetriever,
    Qwen3Reranker,
    RerankError,
    RetrievalError,
    SearchResult,
    SparseRetriever,
    build_retriever,
    load_qwen3_reranker,
    reciprocal_rank_fusion,
    resolve_reranker_source,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "base.yaml"
LOCAL_CONFIG = ROOT / "configs" / "local.yaml"


def _local_or_base_config() -> Path:
    return LOCAL_CONFIG if LOCAL_CONFIG.is_file() else BASE_CONFIG


def _configured_real_reranker() -> str | None:
    override = os.environ.get("PROGIT_TEST_RERANKER_MODEL")
    if override:
        return override
    model = load_config(_local_or_base_config()).retrieval.rerank.model
    if Path(model).expanduser().is_dir():
        return model
    return None


REAL_RERANKER = _configured_real_reranker()

TEXTS = [
    "git revert создаёт новый коммит, отменяющий изменения выбранного коммита",
    "git commit сохраняет изменения в локальной истории репозитория",
    "git branch создаёт ветку — перемещаемый указатель на коммит",
    "git merge объединяет изменения двух веток в один коммит",
    "git push отправляет коммиты в удалённый репозиторий",
]
SECTIONS = [
    "ch07-git-tools#revert",
    "ch02-git-basics-chapter#commit",
    "ch03-git-branching#branch",
    "ch03-git-branching#merge",
    "ch05-distributed-git#push",
]
VECTORS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.6, 0.8, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.5, 0.0, 0.0, 0.9],
    ],
    dtype=np.float32,
)
QUERY_VECTORS: dict[str, list[float]] = {
    "git revert коммит": [1.0, 0.0, 0.0, 0.0],
    "git revert": [1.0, 0.0, 0.0, 0.0],
    "git branch": [0.0, 1.0, 0.0, 0.0],
    "git коммит revert ветку": [0.8, 0.0, 0.6, 0.0],
}


class FakeQueryEncoder:
    """Запрос -> заранее заданный вектор; фиксирует вызовы encode_query."""

    def __init__(self, mapping: dict[str, list[float]] | None = None) -> None:
        self.mapping = mapping if mapping is not None else QUERY_VECTORS
        self.queries: list[str] = []

    def encode_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        vector = self.mapping.get(query, [0.25, 0.25, 0.25, 0.25])
        return np.asarray(vector, dtype=np.float32)


def _make_chunk(index: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{index}",
        section_id=SECTIONS[index],
        text=TEXTS[index],
        source_file="book.asc",
        chapter="Глава",
        section="Раздел",
        subsection="",
        anchor=None,
        chunk_index=0,
        n_chunks_in_section=1,
    )


def _toy_index() -> tuple[LoadedIndex, FakeQueryEncoder]:
    chunks = [_make_chunk(i) for i in range(len(TEXTS))]
    index = LoadedIndex(
        key="toy",
        directory=Path("artifacts/indexes/toy"),
        manifest={"key": "toy"},
        chunks=chunks,
        faiss=FaissIndex.build(VECTORS),
        bm25=BM25Index.build(TEXTS),
    )
    return index, FakeQueryEncoder()


def _empty_index() -> LoadedIndex:
    # BM25 не поддерживает пустой корпус, но ретриверы не должны к нему обращаться
    # при пустом metadata; заглушка нужна только для соблюдения типа LoadedIndex.
    return LoadedIndex(
        key="empty",
        directory=Path("artifacts/indexes/empty"),
        manifest={"key": "empty"},
        chunks=[],
        faiss=FaissIndex.build(np.empty((0, 4), dtype=np.float32)),
        bm25=BM25Index.build(["заглушка"]),
    )


def _make_cfg(
    *,
    mode: str = "hybrid",
    top_k: int = 3,
    candidate_k: int = 4,
    rrf_k: int = 60,
    rerank_enabled: bool = False,
    rerank_model: str = "fake/reranker",
) -> Config:
    return config_from_dict(
        {
            "embedding": {"model": "fake/model", "device": "cpu"},
            "retrieval": {
                "mode": mode,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "rrf_k": rrf_k,
                "rerank": {"enabled": rerank_enabled, "model": rerank_model},
            },
        }
    )


# --- Dense -------------------------------------------------------------------


def test_dense_search_returns_top_k_with_metadata() -> None:
    index, encoder = _toy_index()
    retriever = DenseRetriever(index, encoder)

    results = retriever.search("git revert", k=2)

    assert [result.chunk_id for result in results] == ["c0", "c1"]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[0].score >= results[1].score
    assert results[0].section_id == SECTIONS[0]
    assert results[0].source_file == "book.asc"
    assert results[0].text == TEXTS[0]
    assert results[0].to_dict() == {
        "chunk_id": "c0",
        "score": pytest.approx(1.0, abs=1e-5),
        "section_id": SECTIONS[0],
        "source_file": "book.asc",
        "text": TEXTS[0],
    }
    assert encoder.queries == ["git revert"]


def test_dense_search_k_larger_than_index_and_other_query() -> None:
    index, encoder = _toy_index()
    retriever = DenseRetriever(index, encoder)

    all_results = retriever.search("git branch", k=10)
    assert len(all_results) == len(TEXTS)
    assert all_results[0].chunk_id == "c2"
    assert all_results[0].score == pytest.approx(1.0, abs=1e-5)

    one = retriever.search("git branch", k=1)
    assert len(one) == 1
    assert one[0].chunk_id == "c2"


def test_dense_search_empty_index_does_not_encode() -> None:
    encoder = FakeQueryEncoder()
    results = DenseRetriever(_empty_index(), encoder).search("git revert", k=3)
    assert results == []
    assert encoder.queries == []


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5, "2", None])
def test_dense_search_rejects_invalid_k(bad_k: Any) -> None:
    index, encoder = _toy_index()
    with pytest.raises(RetrievalError, match="k"):
        DenseRetriever(index, encoder).search("git revert", k=bad_k)


@pytest.mark.parametrize("bad_query", ["", "   ", None, 123, ["git"]])
def test_dense_search_rejects_invalid_query(bad_query: Any) -> None:
    index, encoder = _toy_index()
    with pytest.raises(RetrievalError):
        DenseRetriever(index, encoder).search(bad_query, k=2)


def test_dense_search_wraps_encoder_error() -> None:
    class FailingEncoder:
        def encode_query(self, query: str) -> np.ndarray:
            raise RuntimeError("booom")

    index, _ = _toy_index()
    with pytest.raises(RetrievalError, match="закодировать") as info:
        DenseRetriever(index, FailingEncoder()).search("git revert", k=2)
    assert isinstance(info.value.__cause__, RuntimeError)


# --- Sparse ------------------------------------------------------------------


def test_sparse_search_finds_matching_chunks_and_metadata() -> None:
    index, _ = _toy_index()
    retriever = SparseRetriever(index)

    results = retriever.search("revert", k=3)

    assert [result.chunk_id for result in results] == ["c0"]
    assert results[0].score > 0.0
    assert results[0].section_id == SECTIONS[0]
    assert results[0].source_file == "book.asc"
    assert results[0].text == TEXTS[0]
    assert set(results[0].to_dict()) == {
        "chunk_id",
        "score",
        "section_id",
        "source_file",
        "text",
    }


def test_sparse_search_top_k_and_scores_sorted() -> None:
    index, _ = _toy_index()
    retriever = SparseRetriever(index)

    results = retriever.search("git коммит ветку revert", k=3)

    assert len(results) == 3
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert "c2" in [result.chunk_id for result in results]
    all_hits = retriever.search("git", k=10)
    assert len(all_hits) == len(TEXTS)
    assert len(retriever.search("git", k=1)) == 1


def test_sparse_search_no_matches_returns_empty() -> None:
    index, _ = _toy_index()
    retriever = SparseRetriever(index)

    assert retriever.search("квантовая хромодинамика", k=5) == []
    assert retriever.search("!!! --- ???", k=5) == []


def test_sparse_search_empty_index_returns_empty() -> None:
    assert SparseRetriever(_empty_index()).search("git", k=3) == []


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5, "2"])
def test_sparse_search_rejects_invalid_k(bad_k: Any) -> None:
    index, _ = _toy_index()
    with pytest.raises(RetrievalError, match="k"):
        SparseRetriever(index).search("git", k=bad_k)


@pytest.mark.parametrize("bad_query", ["", "  \n\t ", None, 3])
def test_sparse_search_rejects_invalid_query(bad_query: Any) -> None:
    index, _ = _toy_index()
    with pytest.raises(RetrievalError):
        SparseRetriever(index).search(bad_query, k=2)


# --- RRF ---------------------------------------------------------------------


def test_reciprocal_rank_fusion_known_scores_and_order() -> None:
    rankings = [["a", "b", "c"], ["c", "d"]]

    fused = reciprocal_rank_fusion(rankings, k=60)

    assert [chunk_id for chunk_id, _ in fused] == ["c", "a", "b", "d"]
    scores = dict(fused)
    assert scores["c"] == pytest.approx(1.0 / 61.0 + 1.0 / 63.0)
    assert scores["a"] == pytest.approx(1.0 / 61.0)
    assert scores["d"] == pytest.approx(1.0 / 62.0)
    assert scores["b"] == pytest.approx(1.0 / 62.0)


def test_reciprocal_rank_fusion_k_constant_and_limit() -> None:
    assert reciprocal_rank_fusion([["a"]], k=1) == [("a", pytest.approx(0.5))]
    assert reciprocal_rank_fusion([["a"]]) == [("a", pytest.approx(1.0 / 61.0))]
    assert reciprocal_rank_fusion([["a", "b"], ["b"]], top_k=1) == [
        ("b", pytest.approx(1.0 / 62.0 + 1.0 / 61.0))
    ]


def test_reciprocal_rank_fusion_empty_rankings() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert reciprocal_rank_fusion([["a"], []], top_k=5) == [("a", pytest.approx(1.0 / 61.0))]


@pytest.mark.parametrize(
    "rankings",
    [
        "abc",
        123,
        ["abc"],
        [["a"], "bc"],
        [["a", "a"]],
        [[""]],
        [["  "]],
        [[1]],
        [["a"], [None]],
    ],
)
def test_reciprocal_rank_fusion_rejects_invalid_rankings(rankings: Any) -> None:
    with pytest.raises(RetrievalError, match="rrf"):
        reciprocal_rank_fusion(rankings)


@pytest.mark.parametrize("bad_k", [0, -5, True, 1.5, "60"])
def test_reciprocal_rank_fusion_rejects_invalid_k(bad_k: Any) -> None:
    with pytest.raises(RetrievalError, match="rrf"):
        reciprocal_rank_fusion([["a"]], k=bad_k)


@pytest.mark.parametrize("bad_top_k", [0, -1, True, 1.5, "2"])
def test_reciprocal_rank_fusion_rejects_invalid_top_k(bad_top_k: Any) -> None:
    with pytest.raises(RetrievalError, match="rrf"):
        reciprocal_rank_fusion([["a"]], top_k=bad_top_k)


# --- Hybrid ------------------------------------------------------------------


def test_hybrid_search_fuses_dense_and_sparse_by_rrf() -> None:
    index, encoder = _toy_index()
    query = "git revert коммит"
    retriever = HybridRetriever(index, encoder, rrf_k=60)
    dense = DenseRetriever(index, encoder).search(query, k=4)
    sparse = SparseRetriever(index).search(query, k=4)
    assert dense and sparse
    expected = reciprocal_rank_fusion(
        [[r.chunk_id for r in dense], [r.chunk_id for r in sparse]], k=60, top_k=3
    )

    results = retriever.search(query, k=3, candidate_k=4)

    assert [result.chunk_id for result in results] == [chunk_id for chunk_id, _ in expected]
    assert [result.score for result in results] == pytest.approx([score for _, score in expected])
    by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    for result in results:
        chunk = by_id[result.chunk_id]
        assert result.section_id == chunk.section_id
        assert result.source_file == chunk.source_file
        assert result.text == chunk.text


def test_hybrid_search_handles_sparse_empty_and_dense_empty() -> None:
    index, encoder = _toy_index()
    retriever = HybridRetriever(index, encoder)

    unknown = retriever.search("квантовая хромодинамика", k=2, candidate_k=3)
    dense_only = DenseRetriever(index, encoder).search("квантовая хромодинамика", k=3)
    assert [r.chunk_id for r in unknown] == [r.chunk_id for r in dense_only[:2]]
    assert all(r.score == pytest.approx(1.0 / (60 + rank)) for rank, r in enumerate(unknown, 1))

    empty = HybridRetriever(_empty_index(), FakeQueryEncoder()).search("git", k=2, candidate_k=3)
    assert empty == []


def test_hybrid_search_validation() -> None:
    index, encoder = _toy_index()
    with pytest.raises(RetrievalError, match="rrf_k"):
        HybridRetriever(index, encoder, rrf_k=0)
    retriever = HybridRetriever(index, encoder)
    with pytest.raises(RetrievalError, match="candidate_k"):
        retriever.search("git", k=3, candidate_k=2)
    with pytest.raises(RetrievalError, match="k"):
        retriever.search("git", k=0)
    with pytest.raises(RetrievalError):
        retriever.search("   ", k=2)


# --- Retriever по конфигу -----------------------------------------------------


def test_retriever_dense_mode_uses_top_k_from_config() -> None:
    index, encoder = _toy_index()
    cfg = _make_cfg(mode="dense", top_k=2, candidate_k=4)
    retriever = build_retriever(index, cfg, embedder=encoder)

    results = retriever.search("git revert")

    assert retriever.mode == "dense"
    assert retriever.reranker is None
    assert [result.chunk_id for result in results] == ["c0", "c1"]
    assert encoder.queries == ["git revert"]


def test_retriever_sparse_mode_does_not_create_embedder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index, _ = _toy_index()

    def forbidden(cls: type[Embedder], cfg: Any) -> Embedder:
        raise AssertionError("sparse-режим не должен создавать Embedder")

    monkeypatch.setattr(Embedder, "from_config", classmethod(forbidden))
    retriever = build_retriever(index, _make_cfg(mode="sparse", top_k=2, candidate_k=4))

    results = retriever.search("git revert коммит")

    assert retriever.mode == "sparse"
    assert len(results) == 2
    assert {result.chunk_id for result in results} <= {f"c{i}" for i in range(len(TEXTS))}


def test_retriever_hybrid_mode_uses_rrf_k_from_config() -> None:
    index, encoder = _toy_index()
    query = "git revert коммит"
    cfg = _make_cfg(mode="hybrid", top_k=4, candidate_k=5, rrf_k=2)
    retriever = build_retriever(index, cfg, embedder=encoder)

    results = retriever.search(query)
    dense = DenseRetriever(index, encoder).search(query, k=5)
    sparse = SparseRetriever(index).search(query, k=5)
    expected = reciprocal_rank_fusion(
        [[r.chunk_id for r in dense], [r.chunk_id for r in sparse]], k=2, top_k=4
    )

    assert [r.chunk_id for r in results] == [chunk_id for chunk_id, _ in expected]
    assert [r.score for r in results] == pytest.approx([score for _, score in expected])


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[SearchResult], int]] = []

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        items = list(results)
        self.calls.append((query, items, top_k))
        chosen = list(reversed(items))[:top_k]
        return [replace(item, score=100.0 - index) for index, item in enumerate(chosen)]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_retriever_with_reranker_passes_candidate_pool_and_returns_top_k(mode: str) -> None:
    index, encoder = _toy_index()
    cfg = _make_cfg(
        mode=mode,
        top_k=2,
        candidate_k=3,
        rerank_enabled=True,
        rerank_model="fake/reranker",
    )
    fake = FakeReranker()
    retriever = build_retriever(index, cfg, embedder=encoder, reranker=fake)

    results = retriever.search("git revert коммит")

    assert len(fake.calls) == 1
    query, candidates, top_k = fake.calls[0]
    assert query == "git revert коммит"
    assert top_k == 2
    assert len(candidates) == 3
    assert len(results) == 2
    assert [result.chunk_id for result in results] == [
        chunk.chunk_id for chunk in list(reversed(candidates))[:2]
    ]
    assert [result.score for result in results] == [100.0, 99.0]


def test_retriever_rerank_disabled_ignores_injected_reranker() -> None:
    index, encoder = _toy_index()
    cfg = _make_cfg(mode="dense", top_k=2, candidate_k=4, rerank_enabled=False)
    fake = FakeReranker()
    retriever = build_retriever(index, cfg, embedder=encoder, reranker=fake)

    results = retriever.search("git revert")

    assert fake.calls == []
    assert len(results) == 2


def test_retriever_rerank_enabled_missing_local_model_has_clear_error(tmp_path: Path) -> None:
    index, _ = _toy_index()
    missing = tmp_path / "Qwen3-Reranker-0.6B"
    cfg = _make_cfg(
        mode="sparse",
        top_k=2,
        candidate_k=4,
        rerank_enabled=True,
        rerank_model=str(missing),
    )

    with pytest.raises(RerankError) as info:
        build_retriever(index, cfg)

    message = str(info.value)
    assert "Локальная модель реранкера не найдена" in message
    assert "hf download" in message
    assert "retrieval.rerank.model" in message
    assert "отключите" in message


def test_retriever_rerank_default_uses_embedding_device_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index, encoder = _toy_index()
    captured: list[tuple[str, str]] = []

    class FakeQwen3Reranker:
        def __init__(self, model: str, *, device: str = "auto") -> None:
            captured.append((model, device))

        def rerank(
            self,
            query: str,
            results: Sequence[SearchResult],
            *,
            top_k: int = DEFAULT_TOP_K,
        ) -> list[SearchResult]:
            return list(results)[:top_k]

    monkeypatch.setattr(pipeline_module, "Qwen3Reranker", FakeQwen3Reranker)
    cfg = _make_cfg(
        mode="sparse",
        top_k=2,
        candidate_k=4,
        rerank_enabled=True,
        rerank_model="fake/reranker",
    )

    retriever = build_retriever(index, cfg, embedder=encoder)

    assert captured == [("fake/reranker", "cpu")]
    assert isinstance(retriever.reranker, FakeQwen3Reranker)


def test_retriever_private_empty_index_returns_empty() -> None:
    encoder = FakeQueryEncoder()
    fake = FakeReranker()
    cfg = _make_cfg(
        mode="dense",
        top_k=2,
        candidate_k=4,
        rerank_enabled=True,
        rerank_model="fake/reranker",
    )
    retriever = build_retriever(_empty_index(), cfg, embedder=encoder, reranker=fake)

    assert retriever.search("git revert") == []
    assert encoder.queries == []
    assert fake.calls == []


def test_retriever_validates_query() -> None:
    index, encoder = _toy_index()
    retriever = build_retriever(index, _make_cfg(mode="dense"), embedder=encoder)
    with pytest.raises(RetrievalError):
        retriever.search("  ")


def test_retriever_validates_raw_retrieval_config() -> None:
    index, encoder = _toy_index()
    with pytest.raises(RetrievalError, match="mode"):
        build_retriever(
            index,
            Config(retrieval=RetrievalConfig(mode="unknown")),
            embedder=encoder,
        )
    with pytest.raises(RetrievalError, match="candidate_k"):
        build_retriever(
            index,
            Config(retrieval=RetrievalConfig(top_k=5, candidate_k=3)),
            embedder=encoder,
        )
    with pytest.raises(RetrievalError, match="rrf_k"):
        build_retriever(
            index,
            Config(retrieval=RetrievalConfig(rrf_k=0)),
            embedder=encoder,
        )


def test_retriever_default_config_uses_hybrid_defaults() -> None:
    index, encoder = _toy_index()
    retriever = build_retriever(index, Config(), embedder=encoder)

    assert (
        retriever.mode,
        retriever.top_k,
        retriever.candidate_k,
        retriever.rrf_k,
    ) == ("hybrid", DEFAULT_TOP_K, DEFAULT_CANDIDATE_K, DEFAULT_RRF_K)
    assert retriever.top_k == 5
    assert retriever.candidate_k == 20
    assert retriever.rrf_k == 60
    assert retriever.reranker is None
    assert len(retriever.search("git revert коммит")) == len(TEXTS)


# --- Реранкер ------------------------------------------------------------------


def _make_results(count: int = 4) -> list[SearchResult]:
    return [
        SearchResult(
            chunk_id=f"c{index}",
            score=float(index + 1),
            section_id=SECTIONS[index],
            source_file="book.asc",
            text=TEXTS[index],
        )
        for index in range(count)
    ]


class FakeCrossEncoder:
    """Заглушка ``CrossEncoder.predict``: возвращает заданные оценки или падает."""

    def __init__(self, scores: Any) -> None:
        self.scores = scores
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []

    def predict(self, pairs: Sequence[tuple[str, str]], **kwargs: Any) -> Any:
        self.calls.append((list(pairs), kwargs))
        if isinstance(self.scores, Exception):
            raise self.scores
        return np.asarray(self.scores)


def test_rerank_default_model_constant() -> None:
    assert DEFAULT_RERANK_MODEL == "Qwen/Qwen3-Reranker-0.6B"
    assert DEFAULT_RERANK_BATCH_SIZE > 0
    assert DEFAULT_RERANK_MAX_LENGTH > 0


def test_qwen3_reranker_sorts_by_model_scores_and_preserves_metadata() -> None:
    items = _make_results()
    encoder = FakeCrossEncoder([0.1, 2.5, -1.0, 3.0])
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=encoder)

    results = reranker.rerank("что такое revert?", items, top_k=2)

    assert [result.chunk_id for result in results] == ["c3", "c1"]
    assert [result.score for result in results] == [3.0, 2.5]
    by_id = {item.chunk_id: item for item in items}
    for result in results:
        original = by_id[result.chunk_id]
        assert result.section_id == original.section_id
        assert result.source_file == original.source_file
        assert result.text == original.text
    assert [item.score for item in items] == [1.0, 2.0, 3.0, 4.0]
    pairs, kwargs = encoder.calls[0]
    assert pairs == [("что такое revert?", item.text) for item in items]
    assert kwargs == {
        "batch_size": DEFAULT_RERANK_BATCH_SIZE,
        "show_progress_bar": False,
        "convert_to_numpy": True,
    }


def test_qwen3_reranker_large_top_k_and_score_ties_keep_input_order() -> None:
    encoder = FakeCrossEncoder([1.0, 2.0, 2.0, 0.0])
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=encoder)

    results = reranker.rerank("вопрос", _make_results(), top_k=10)

    assert [result.chunk_id for result in results] == ["c1", "c2", "c0", "c3"]
    assert [result.score for result in results] == [2.0, 2.0, 1.0, 0.0]


def test_qwen3_reranker_loads_encoder_lazily_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, int]] = []
    encoder = FakeCrossEncoder([1.0, 2.0])

    def fake_loader(source: str, device: str, *, max_length: int) -> Any:
        calls.append((source, device, max_length))
        return encoder

    monkeypatch.setattr(rerank_module, "load_qwen3_reranker", fake_loader)
    reranker = Qwen3Reranker("fake/reranker", device="cpu", max_length=512)

    assert calls == []
    assert reranker.rerank("q", [], top_k=2) == []
    assert calls == []

    items = _make_results()[:2]
    first = reranker.rerank("q", items, top_k=2)
    second = reranker.rerank("q", items, top_k=1)

    assert calls == [("fake/reranker", "cpu", 512)]
    assert [result.chunk_id for result in first] == ["c1", "c0"]
    assert [result.chunk_id for result in second] == ["c1"]


@pytest.mark.parametrize(
    "raw_scores",
    [
        [1.0],
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, float("nan")],
        [1.0, float("inf")],
        ["bad", "scores"],
    ],
)
def test_qwen3_reranker_rejects_invalid_model_output(raw_scores: Any) -> None:
    encoder = FakeCrossEncoder(raw_scores)
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=encoder)

    with pytest.raises(RerankError, match="оцен"):
        reranker.rerank("q", _make_results()[:2], top_k=2)


def test_qwen3_reranker_wraps_predict_error() -> None:
    encoder = FakeCrossEncoder(RuntimeError("boom"))
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=encoder)

    with pytest.raises(RerankError, match="Ошибка реранжирования") as info:
        reranker.rerank("q", _make_results()[:2], top_k=2)

    assert "retrieval.rerank.enabled" in str(info.value)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_qwen3_reranker_propagates_loader_rerank_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_loader(source: str, device: str, *, max_length: int) -> Any:
        raise RerankError("модель реранкера недоступна")

    monkeypatch.setattr(rerank_module, "load_qwen3_reranker", failing_loader)
    reranker = Qwen3Reranker("fake/reranker", device="cpu")

    with pytest.raises(RerankError, match="модель реранкера недоступна"):
        reranker.rerank("q", _make_results()[:1], top_k=1)


@pytest.mark.parametrize("bad_query", ["", "   ", None, 12, ["q"]])
def test_qwen3_reranker_validates_query(bad_query: Any) -> None:
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=FakeCrossEncoder([1.0]))

    with pytest.raises(RerankError, match="rerank"):
        reranker.rerank(bad_query, _make_results()[:1], top_k=1)


@pytest.mark.parametrize("bad_top_k", [0, -1, True, 1.5, "2", None])
def test_qwen3_reranker_validates_top_k(bad_top_k: Any) -> None:
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=FakeCrossEncoder([1.0]))

    with pytest.raises(RerankError, match="top_k"):
        reranker.rerank("q", _make_results()[:1], top_k=bad_top_k)


@pytest.mark.parametrize("bad_results", [None, "abc", 123, [object()], [None], ["c0"]])
def test_qwen3_reranker_rejects_invalid_results(bad_results: Any) -> None:
    reranker = Qwen3Reranker("fake/reranker", device="cpu", encoder=FakeCrossEncoder([1.0]))

    with pytest.raises(RerankError, match="rerank"):
        reranker.rerank("q", bad_results, top_k=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"model": ""}, "пустое"),
        ({"model": "   "}, "пустое"),
        ({"model": None}, "ожидается строка или путь"),
        ({"model": 123}, "ожидается строка или путь"),
        ({"model": "fake/reranker", "batch_size": 0}, "batch_size"),
        ({"model": "fake/reranker", "batch_size": True}, "batch_size"),
        ({"model": "fake/reranker", "max_length": 0}, "max_length"),
        ({"model": "fake/reranker", "max_length": 1.5}, "max_length"),
        ({"model": "fake/reranker", "device": "tpu"}, "device"),
    ],
)
def test_qwen3_reranker_validates_constructor_args(
    kwargs: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(RerankError, match=match):
        Qwen3Reranker(**kwargs)


def test_resolve_reranker_source_accepts_hf_name_and_local_dir(tmp_path: Path) -> None:
    local = tmp_path / "Qwen3-Reranker-0.6B"
    local.mkdir()

    assert resolve_reranker_source(" Qwen/Qwen3-Reranker-0.6B ") == "Qwen/Qwen3-Reranker-0.6B"
    assert resolve_reranker_source(local) == str(local.resolve())
    assert resolve_reranker_source(str(local)) == str(local.resolve())


def test_resolve_reranker_source_missing_local_model_has_clear_error(
    tmp_path: Path,
) -> None:
    for model in (
        str(tmp_path / "missing-reranker"),
        "Z:/models/missing-reranker",
        "missing\\reranker",
    ):
        with pytest.raises(RerankError, match="Локальная модель реранкера не найдена") as info:
            resolve_reranker_source(model)

        message = str(info.value)
        assert "hf download Qwen/Qwen3-Reranker-0.6B --local-dir" in message
        assert "retrieval.rerank.model" in message
        assert "отключите" in message


@pytest.mark.parametrize("bad_model", ["", "  ", None, 123])
def test_resolve_reranker_source_rejects_invalid_model(bad_model: Any) -> None:
    with pytest.raises(RerankError):
        resolve_reranker_source(bad_model)


def test_load_qwen3_reranker_local_model_cpu_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sentence_transformers
    import torch

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeCrossEncoder:
        def __init__(self, source: str, **kwargs: Any) -> None:
            calls.append((source, kwargs))

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)
    local = tmp_path / "Qwen3-Reranker-0.6B"
    local.mkdir()

    loaded = load_qwen3_reranker(str(local), "cpu", max_length=512)

    assert isinstance(loaded, FakeCrossEncoder)
    source, kwargs = calls[0]
    assert source == str(local)
    assert kwargs["device"] == "cpu"
    assert kwargs["local_files_only"] is True
    assert kwargs["max_length"] == 512
    assert kwargs["model_kwargs"]["dtype"] is torch.float32


def test_load_qwen3_reranker_hf_model_non_cpu_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sentence_transformers

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeCrossEncoder:
        def __init__(self, source: str, **kwargs: Any) -> None:
            calls.append((source, kwargs))

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    loaded = load_qwen3_reranker("Qwen/Qwen3-Reranker-0.6B", "cuda")

    assert isinstance(loaded, FakeCrossEncoder)
    source, kwargs = calls[0]
    assert source == "Qwen/Qwen3-Reranker-0.6B"
    assert kwargs == {
        "device": "cuda",
        "local_files_only": False,
        "max_length": DEFAULT_RERANK_MAX_LENGTH,
    }


def test_load_qwen3_reranker_error_hints_for_hf_and_local(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sentence_transformers

    class BrokenCrossEncoder:
        def __init__(self, source: str, **kwargs: Any) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", BrokenCrossEncoder)

    with pytest.raises(RerankError, match="Не удалось загрузить реранкер") as hf_info:
        load_qwen3_reranker("Qwen/Qwen3-Reranker-0.6B", "cuda")
    assert "hf download Qwen/Qwen3-Reranker-0.6B" in str(hf_info.value)
    assert "boom" in str(hf_info.value)
    assert isinstance(hf_info.value.__cause__, RuntimeError)

    local = tmp_path / "broken-model"
    local.mkdir()
    with pytest.raises(RerankError, match="Не удалось загрузить реранкер") as local_info:
        load_qwen3_reranker(str(local), "cpu")
    assert f"Проверьте файлы локальной модели в {local}" in str(local_info.value)
    assert "отключите rerank" in str(local_info.value)


@pytest.mark.skipif(
    REAL_RERANKER is None,
    reason=(
        "модель реранкера не найдена локально: укажите путь в configs/base.yaml "
        "или переменную PROGIT_TEST_RERANKER_MODEL"
    ),
)
def test_real_qwen3_reranker_puts_relevant_passage_first() -> None:
    assert REAL_RERANKER is not None
    reranker = Qwen3Reranker(REAL_RERANKER, device="auto", batch_size=2, max_length=512)
    candidates = [
        SearchResult(
            chunk_id="irrelevant",
            score=0.9,
            section_id="ch01-getting-started#intro",
            source_file="book.asc",
            text=(
                "Git хранит снимки файлов и позволяет фиксировать изменения "
                "в локальной истории репозитория."
            ),
        ),
        SearchResult(
            chunk_id="relevant",
            score=0.1,
            section_id="ch02-git-basics-chapter#restore",
            source_file="book.asc",
            text=(
                "Чтобы отменить изменения в файле, не трогая индекс, "
                "используйте git restore <file>."
            ),
        ),
        SearchResult(
            chunk_id="other",
            score=0.5,
            section_id="ch03-git-branching#branch",
            source_file="book.asc",
            text="Ветка в Git — это перемещаемый указатель на один из коммитов.",
        ),
    ]

    ranked = reranker.rerank(
        "Как отменить изменения в файле, не трогая индекс?",
        candidates,
        top_k=2,
    )

    assert [result.chunk_id for result in ranked][0] == "relevant"
    assert ranked[0].score > ranked[1].score
    assert len(ranked) == 2


@pytest.mark.parametrize("bad_max_length", [0, -1, True, 1.5, "512"])
def test_load_qwen3_reranker_validates_max_length(bad_max_length: Any) -> None:
    with pytest.raises(RerankError, match="max_length"):
        load_qwen3_reranker(
            "Qwen/Qwen3-Reranker-0.6B",
            "cpu",
            max_length=bad_max_length,
        )
