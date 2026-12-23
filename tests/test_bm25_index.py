"""Тесты BM25-индекса: русская токенизация, ранжирование, save/load, ошибки."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from progit_assistant.indexing import (
    TOKENIZER_VERSION,
    BM25Error,
    BM25Index,
    tokenize,
)

DOCS = [
    "Git хранит снимки файлов и историю изменений.",
    "Команда git revert создаёт коммит, отменяющий изменения выбранного коммита.",
    "Ветка в Git — это перемещаемый указатель на коммит.",
    "Настройка редактора и алиасов через git config.",
    "Удалённые репозитории и отправка изменений через git push.",
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Git-коммит ПЕРЕЙДЁМ, ёлка!", ["git", "коммит", "перейдем", "елка"]),
        ("a_b 123 ёЁ", ["a", "b", "123", "ее"]),
        ("!!! ... ---", []),
        ("   \n\t ", []),
        ("", []),
        ("Ветка → указатель", ["ветка", "указатель"]),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


@pytest.mark.parametrize("value", [None, 1, b"bytes", ["text"]])
def test_tokenize_rejects_non_string(value: object) -> None:
    with pytest.raises(BM25Error, match="строка"):
        tokenize(value)  # type: ignore[arg-type]


def test_search_ranks_relevant_documents_first() -> None:
    index = BM25Index.build(DOCS)
    assert index.count == len(DOCS)

    hits = index.search("отменить изменения revert", k=3)
    assert hits
    assert hits[0][0] == 1
    assert hits[0][1] > 0.0
    assert [score for _, score in hits] == sorted((score for _, score in hits), reverse=True)
    assert len(hits) <= 3

    branch_hits = index.search("ветка указатель", k=2)
    assert branch_hits[0][0] == 2


def test_search_is_case_and_yo_insensitive() -> None:
    index = BM25Index.build(
        [
            "Первый документ про перейдём в каталог.",
            "Второй документ про ветки и слияние.",
            "Третий документ про удалённые репозитории.",
            "Четвёртый документ про настройку редактора.",
        ]
    )

    hits = index.search("ПЕРЕЙДЕМ", k=1)
    assert hits and hits[0][0] == 0


def test_single_document_corpus_is_ranked_positive() -> None:
    index = BM25Index.build(["git revert отменяет коммит"])

    hits = index.search("revert", k=3)

    assert len(hits) == 1
    assert hits[0][0] == 0
    assert hits[0][1] > 0.0
    assert index.search("неизвестноеслово", k=3) == []


def test_search_empty_unknown_and_k_limit() -> None:
    index = BM25Index.build(DOCS)

    assert index.search("", k=5) == []
    assert index.search("   !!!   ", k=3) == []
    assert index.search("абракадабра-ксерокс", k=5) == []

    all_hits = index.search("git", k=10)
    assert 0 < len(all_hits) <= len(DOCS)
    assert len(index.search("git", k=1)) == 1
    assert index.search("git", k=1)[0] == all_hits[0]


def test_tie_break_is_deterministic_by_document_index() -> None:
    index = BM25Index.build(
        [
            "git commit",
            "git commit",
            "ветка слияние",
            "ветка указатель",
            "редактор настройка",
        ]
    )
    hits = index.search("git", k=5)
    assert [doc_id for doc_id, _ in hits] == [0, 1]
    assert hits[0][1] == hits[1][1] > 0.0


def test_get_scores_shape_and_empty_query() -> None:
    index = BM25Index.build(DOCS)

    scores = index.get_scores("git revert")
    assert scores.shape == (len(DOCS),)
    assert scores.dtype == np.float64
    assert scores[1] > 0.0

    empty = index.get_scores("")
    np.testing.assert_array_equal(empty, np.zeros(len(DOCS)))


@pytest.mark.parametrize("bad_k", [0, -3, True, 1.5, "2"])
def test_search_rejects_invalid_k(bad_k: object) -> None:
    index = BM25Index.build(DOCS)
    with pytest.raises(BM25Error, match="k"):
        index.search("git", k=bad_k)  # type: ignore[arg-type]


def test_search_rejects_non_string_query() -> None:
    index = BM25Index.build(DOCS)
    with pytest.raises(BM25Error, match="строка"):
        index.search(["git"], k=2)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "texts",
    [
        [],
        "git commit",
        ["git commit", 42],
        [""],
        ["   "],
        ["!!! ---"],
        ["нормальный текст", "???"],
    ],
)
def test_build_rejects_invalid_documents(texts: object) -> None:
    with pytest.raises(BM25Error):
        BM25Index.build(texts)  # type: ignore[arg-type]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    index = BM25Index.build(DOCS)
    target = tmp_path / "nested" / "bm25.pkl"
    index.save(target)

    assert target.is_file()
    loaded = BM25Index.load(target)
    assert loaded.count == index.count
    np.testing.assert_allclose(loaded.get_scores("git revert"), index.get_scores("git revert"))
    assert loaded.search("отменить коммит", k=4) == index.search("отменить коммит", k=4)


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(BM25Error, match="не найден"):
        BM25Index.load(tmp_path / "missing.pkl")

    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"not a pickle")
    with pytest.raises(BM25Error, match="прочитать"):
        BM25Index.load(corrupt)

    wrong_format = tmp_path / "wrong.pkl"
    wrong_format.write_bytes(pickle.dumps({"format": "other"}))
    with pytest.raises(BM25Error, match="не является"):
        BM25Index.load(wrong_format)

    old_tokenizer = tmp_path / "old.pkl"
    payload = {
        "format": "progit-bm25",
        "format_version": 1,
        "tokenizer": "ru-v0",
        "bm25": BM25Okapi([["git", "commit"], ["git", "revert"]]),
    }
    old_tokenizer.write_bytes(pickle.dumps(payload))
    with pytest.raises(BM25Error, match="токенизатор"):
        BM25Index.load(old_tokenizer)

    bad_payload = tmp_path / "bad.pkl"
    bad_payload.write_bytes(
        pickle.dumps({"format": "progit-bm25", "tokenizer": TOKENIZER_VERSION, "bm25": "nope"})
    )
    with pytest.raises(BM25Error, match="повреждённые"):
        BM25Index.load(bad_payload)


def test_constructor_rejects_wrong_object() -> None:
    with pytest.raises(BM25Error, match="BM25Okapi"):
        BM25Index("not a bm25")  # type: ignore[arg-type]
