"""Тесты FAISS-индекса: cosine top-k, batch/одиночный запрос, save/load, ошибки."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest

from progit_assistant.indexing import FaissError, FaissIndex


def _sample_vectors() -> np.ndarray:
    # Намеренно разной длины: FaissIndex обязан нормализовать строки сам.
    return np.array(
        [
            [10.0, 0.0],
            [4.0, 1.0],
            [1.0, 4.0],
            [0.0, 7.0],
        ],
        dtype=np.float32,
    )


def test_build_and_search_orders_by_cosine() -> None:
    index = FaissIndex.build(_sample_vectors())

    scores, ids = index.search(np.array([3.0, 0.0], dtype=np.float32), k=3)

    assert index.dimension == 2
    assert index.count == 4
    assert ids.tolist() == [0, 1, 2]
    expected = np.array([1.0, 4.0 / np.sqrt(17.0), 1.0 / np.sqrt(17.0)], dtype=np.float32)
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-6)
    assert scores.dtype == np.float32
    assert ids.dtype == np.int64
    assert scores[0] > scores[1] > scores[2] >= 0.0


def test_search_normalizes_query() -> None:
    index = FaissIndex.build(_sample_vectors())

    a, a_ids = index.search(np.array([1.0, 0.0], dtype=np.float32), k=4)
    b, b_ids = index.search(np.array([1000.0, 0.0], dtype=np.float32), k=4)

    np.testing.assert_allclose(a, b, atol=1e-6)
    assert a_ids.tolist() == b_ids.tolist()


def test_search_batch_and_single_query_shapes() -> None:
    index = FaissIndex.build(_sample_vectors())
    queries = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    scores, ids = index.search(queries, k=2)

    assert scores.shape == (3, 2)
    assert ids.shape == (3, 2)
    assert ids[0].tolist() == [0, 1]
    assert ids[1].tolist() == [3, 2]

    single_scores, single_ids = index.search(queries[1], k=2)
    assert single_scores.shape == (2,)
    assert single_ids.shape == (2,)
    np.testing.assert_allclose(single_scores, scores[1], atol=1e-6)
    assert single_ids.tolist() == ids[1].tolist()


def test_search_k_larger_than_index_and_empty_queries() -> None:
    index = FaissIndex.build(_sample_vectors())

    scores, ids = index.search(np.array([1.0, 0.0], dtype=np.float32), k=10)
    assert scores.shape == (4,)
    assert ids.shape == (4,)
    assert sorted(ids.tolist()) == [0, 1, 2, 3]

    empty_scores, empty_ids = index.search(np.empty((0, 2), dtype=np.float32), k=3)
    assert empty_scores.shape == (0, 0)
    assert empty_ids.shape == (0, 0)


def test_empty_index_is_supported(tmp_path: Path) -> None:
    index = FaissIndex.build(np.empty((0, 3), dtype=np.float32))

    assert index.dimension == 3
    assert index.count == 0
    scores, ids = index.search(np.array([1.0, 2.0, 3.0], dtype=np.float32), k=5)
    assert scores.shape == (0,)
    assert ids.shape == (0,)

    target = tmp_path / "empty.index"
    index.save(target)
    loaded = FaissIndex.load(target)
    assert loaded.dimension == 3
    assert loaded.count == 0


def test_save_load_roundtrip(tmp_path: Path) -> None:
    index = FaissIndex.build(_sample_vectors())
    target = tmp_path / "nested" / "faiss.index"
    index.save(target)

    assert target.is_file()
    loaded = FaissIndex.load(target)
    assert loaded.dimension == index.dimension
    assert loaded.count == index.count
    query = np.array([0.25, 0.75], dtype=np.float32)
    scores, ids = index.search(query, k=4)
    loaded_scores, loaded_ids = loaded.search(query, k=4)
    np.testing.assert_allclose(scores, loaded_scores, atol=1e-6)
    assert ids.tolist() == loaded_ids.tolist()


@pytest.mark.parametrize(
    "vectors",
    [
        [1.0, 2.0],
        np.zeros((2, 2), dtype=np.float32),
        np.array([[1.0, 0.0], [np.nan, 1.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [np.inf, 1.0]], dtype=np.float32),
        np.empty((0, 0), dtype=np.float32),
        np.zeros((2, 2, 1), dtype=np.float32),
        [["a", "b"]],
    ],
)
def test_build_rejects_invalid_vectors(vectors: object) -> None:
    with pytest.raises(FaissError):
        FaissIndex.build(vectors)


def test_search_rejects_invalid_inputs() -> None:
    index = FaissIndex.build(_sample_vectors())

    for bad_k in (0, -1, True, 1.5, "3"):
        with pytest.raises(FaissError, match="k"):
            index.search(np.array([1.0, 0.0], dtype=np.float32), k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(FaissError, match="размерность"):
        index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2)
    with pytest.raises(FaissError, match="нулевой"):
        index.search(np.zeros(2, dtype=np.float32), k=2)
    with pytest.raises(FaissError):
        index.search("not-a-vector", k=2)


def test_constructor_rejects_wrong_faiss_index() -> None:
    with pytest.raises(FaissError, match="IndexFlatIP"):
        FaissIndex(faiss.IndexFlatL2(4))


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(FaissError, match="не найден"):
        FaissIndex.load(tmp_path / "missing.index")

    corrupt = tmp_path / "corrupt.index"
    corrupt.write_bytes(b"not a faiss index")
    with pytest.raises(FaissError, match="Не удалось прочитать"):
        FaissIndex.load(corrupt)
