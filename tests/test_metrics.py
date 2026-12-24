"""Тесты section-level retrieval-метрик: Recall@k, Hit@k, MRR и edge cases (M5)."""

from __future__ import annotations

import pytest

from progit_assistant.evaluation.dataset import EvalQuestion
from progit_assistant.evaluation.retrieval_metrics import (
    RetrievalMetricsError,
    evaluate_retrieval,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_sections,
)


def _question(
    qid: str,
    gold: tuple[str, ...],
    *,
    qtype: str = "answerable",
) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        question=f"Вопрос {qid}?",
        type=qtype,
        gold_sections=gold,
        gold_answer="эталон" if qtype == "answerable" else "",
        gold_quote="цитата" if qtype == "answerable" else "",
        notes="",
    )


def test_unique_sections_preserves_first_occurrence_order() -> None:
    assert unique_sections(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_recall_hit_and_mrr_on_known_ranking() -> None:
    ranking = ["a", "b", "c", "d"]

    assert recall_at_k(ranking, ["c"], 2) == 0.0
    assert recall_at_k(ranking, ["c"], 3) == 1.0
    assert hit_at_k(ranking, ["c"], 2) == 0.0
    assert hit_at_k(ranking, ["c"], 3) == 1.0
    assert reciprocal_rank(ranking, ["c"]) == pytest.approx(1 / 3)


def test_recall_at_k_averages_multiple_gold_sections() -> None:
    ranking = ["a", "b", "c", "d"]

    assert recall_at_k(ranking, ["a", "d"], 2) == 0.5
    assert recall_at_k(ranking, ["a", "d"], 5) == 1.0
    assert hit_at_k(ranking, ["a", "d"], 1) == 1.0
    assert reciprocal_rank(ranking, ["b", "d"]) == 0.5


def test_duplicate_chunks_of_same_section_count_once() -> None:
    ranking = ["gold", "gold", "other", "gold2"]

    # Уникальные разделы: [gold, other, gold2]; на k=2 gold2 ещё не найден.
    assert recall_at_k(ranking, ["gold", "gold2"], 2) == 0.5
    assert recall_at_k(ranking, ["gold", "gold2"], 3) == 1.0
    assert hit_at_k(ranking, ["gold", "gold2"], 2) == 1.0
    assert reciprocal_rank(ranking, ["gold", "gold2"]) == 1.0


def test_missing_positives_and_k_larger_than_ranking_give_zero() -> None:
    assert recall_at_k(["a", "b"], ["c"], 10) == 0.0
    assert hit_at_k(["a", "b"], ["c"], 10) == 0.0
    assert reciprocal_rank([], ["c"]) == 0.0
    assert recall_at_k([], ["c"], 1) == 0.0


def test_empty_gold_set_is_zero() -> None:
    assert recall_at_k(["a", "b"], [], 2) == 0.0
    assert hit_at_k(["a", "b"], [], 2) == 0.0
    assert reciprocal_rank(["a", "b"], []) == 0.0


def test_k_larger_than_short_ranking_saturates() -> None:
    assert recall_at_k(["a"], ["a", "b"], 10) == 0.5


def test_evaluate_retrieval_aggregates_answerable_and_skips_unanswerable() -> None:
    questions = [
        _question("q1", ("s1",)),
        _question("q2", ("s2", "s3")),
        _question("q3", (), qtype="unanswerable"),
    ]
    rankings = {
        "q1": ["s1", "x"],
        "q2": ["x", "s2", "y"],
        # q3 отсутствует — не должен учитываться
    }

    metrics = evaluate_retrieval(questions, rankings, [1, 3, 5, 10])
    payload = metrics.to_dict()

    assert metrics.n_questions == 2
    assert metrics.n_skipped == 1
    assert payload["recall@1"] == pytest.approx(0.5)
    assert payload["recall@3"] == pytest.approx((1.0 + 0.5) / 2)
    assert payload["hit@1"] == pytest.approx(0.5)
    assert payload["hit@3"] == 1.0
    assert payload["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert payload["n_questions"] == 2


def test_evaluate_retrieval_missing_ranking_treated_as_empty() -> None:
    questions = [_question("q1", ("s1",))]
    metrics = evaluate_retrieval(questions, {}, (1, 5))
    assert metrics.recall[5] == 0.0
    assert metrics.hit[5] == 0.0
    assert metrics.mrr == 0.0


def test_evaluate_retrieval_without_answerable_returns_zeros() -> None:
    questions = [_question("q1", (), qtype="unanswerable")]
    metrics = evaluate_retrieval(questions, {"q1": ["a"]}, (1,))
    assert metrics.n_questions == 0
    assert metrics.recall[1] == 0.0
    assert metrics.mrr == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_rejected(k: object) -> None:
    with pytest.raises(RetrievalMetricsError):
        recall_at_k(["a"], ["a"], k)  # type: ignore[arg-type]


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(RetrievalMetricsError):
        unique_sections("abc")  # type: ignore[arg-type]
    with pytest.raises(RetrievalMetricsError):
        unique_sections(["a", "  "])
    with pytest.raises(RetrievalMetricsError):
        evaluate_retrieval([_question("q1", ("a",))], {"q1": ["a"]}, [])
    with pytest.raises(RetrievalMetricsError):
        evaluate_retrieval([_question("q1", ("a",))], {"q1": ["a"]}, [1, 1])
