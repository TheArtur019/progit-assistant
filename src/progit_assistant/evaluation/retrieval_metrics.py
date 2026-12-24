"""Section-level метрики поиска: Recall@k, Hit@k и MRR (этап M5).

Ранжирование задаётся списком ``section_id`` (чанки одного раздела
схлопываются до первого появления), поэтому метрики не зависят от стратегии
чанкинга. Recall@k — доля найденных эталонных разделов в первых ``k``
уникальных разделах выдачи, усреднённая по answerable-вопросам. Hit@k — доля
вопросов, где в первых ``k`` разделах есть хотя бы один эталонный.
MRR — среднее обратных рангов первого эталонного раздела.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from progit_assistant.evaluation.dataset import ANSWERABLE, EvalQuestion

__all__ = [
    "RetrievalMetrics",
    "RetrievalMetricsError",
    "evaluate_retrieval",
    "hit_at_k",
    "reciprocal_rank",
    "recall_at_k",
    "unique_sections",
]


class RetrievalMetricsError(ValueError):
    """Некорректный вход или параметры retrieval-метрик."""


def _validate_sections(values: Sequence[str], name: str) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise RetrievalMetricsError(f"{name}: ожидается последовательность строк")
    cleaned: list[str] = []
    for index, value in enumerate(values):
        if not isinstance(value, str) or not value.strip():
            raise RetrievalMetricsError(f"{name}[{index}]: ожидается непустая строка с section_id")
        cleaned.append(value.strip())
    return cleaned


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RetrievalMetricsError("k: ожидается целое число > 0")
    return k


def unique_sections(ranked_sections: Sequence[str]) -> list[str]:
    """Схлопнуть повторяющиеся ``section_id``, сохранив порядок первого появления."""
    checked = _validate_sections(ranked_sections, "ranked_sections")
    seen: set[str] = set()
    result: list[str] = []
    for section in checked:
        if section not in seen:
            seen.add(section)
            result.append(section)
    return result


def _gold_set(gold_sections: Sequence[str]) -> set[str]:
    return set(_validate_sections(gold_sections, "gold_sections"))


def recall_at_k(
    ranked_sections: Sequence[str],
    gold_sections: Sequence[str],
    k: int,
) -> float:
    """Доля эталонных разделов в топ-``k`` уникальных разделов выдачи.

    ``k`` может превышать длину выдачи — недостающие позиции считаются
    промахами. При пустом списке эталонов возвращается ``0.0``.
    """
    checked_k = _validate_k(k)
    ranked = unique_sections(ranked_sections)
    gold = _gold_set(gold_sections)
    if not gold:
        return 0.0
    return len(set(ranked[:checked_k]) & gold) / len(gold)


def hit_at_k(
    ranked_sections: Sequence[str],
    gold_sections: Sequence[str],
    k: int,
) -> float:
    """1.0, если в топ-``k`` уникальных разделов есть хотя бы один эталонный."""
    checked_k = _validate_k(k)
    ranked = unique_sections(ranked_sections)
    gold = _gold_set(gold_sections)
    if not gold:
        return 0.0
    return 1.0 if set(ranked[:checked_k]) & gold else 0.0


def reciprocal_rank(
    ranked_sections: Sequence[str],
    gold_sections: Sequence[str],
) -> float:
    """Обратный ранг первого эталонного раздела (0.0, если его нет в выдаче)."""
    ranked = unique_sections(ranked_sections)
    gold = _gold_set(gold_sections)
    if not gold:
        return 0.0
    for rank, section in enumerate(ranked, start=1):
        if section in gold:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True)
class RetrievalMetrics:
    """Агрегированные retrieval-метрики по answerable-вопросам."""

    k_values: tuple[int, ...]
    recall: Mapping[int, float]
    hit: Mapping[int, float]
    mrr: float
    n_questions: int
    n_skipped: int = 0

    def to_dict(self) -> dict[str, float | int]:
        """Плоский словарь для ``metrics.json``: ``recall@1``, ``hit@1``, ``mrr``."""
        payload: dict[str, float | int] = {}
        for k in self.k_values:
            payload[f"recall@{k}"] = round(float(self.recall[k]), 6)
        for k in self.k_values:
            payload[f"hit@{k}"] = round(float(self.hit[k]), 6)
        payload["mrr"] = round(float(self.mrr), 6)
        payload["n_questions"] = self.n_questions
        payload["n_skipped"] = self.n_skipped
        return payload


def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    rankings: Mapping[str, Sequence[str]],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> RetrievalMetrics:
    """Усреднить Recall@k, Hit@k и MRR по answerable-вопросам.

    ``rankings`` отображает ``question.id`` в ранжированный список
    ``section_id``. Unanswerable-вопросы (и вопросы без эталонных разделов)
    пропускаются и учитываются в ``n_skipped``; отсутствие ключа в ``rankings``
    трактуется как пустая выдача.
    """
    if isinstance(questions, (str, bytes)) or not isinstance(questions, Sequence):
        raise RetrievalMetricsError("questions: ожидается последовательность EvalQuestion")
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence) or not k_values:
        raise RetrievalMetricsError("k_values: ожидается непустая последовательность целых > 0")
    if not isinstance(rankings, Mapping):
        raise RetrievalMetricsError("rankings: ожидается отображение id вопроса в список разделов")

    checked_ks: list[int] = []
    for k in k_values:
        checked = _validate_k(k)
        if checked in checked_ks:
            raise RetrievalMetricsError("k_values: значения не должны повторяться")
        checked_ks.append(checked)
    ordered_ks = tuple(sorted(checked_ks))

    eligible: list[tuple[EvalQuestion, list[str]]] = []
    skipped = 0
    for index, question in enumerate(questions):
        if not isinstance(question, EvalQuestion):
            raise RetrievalMetricsError(f"questions[{index}]: ожидается EvalQuestion")
        if question.type != ANSWERABLE or not question.gold_sections:
            skipped += 1
            continue
        raw_ranking = rankings.get(question.id, ())
        if raw_ranking is None:
            raw_ranking = ()
        ranking = unique_sections(raw_ranking)
        eligible.append((question, ranking))

    n = len(eligible)
    if n == 0:
        return RetrievalMetrics(
            k_values=ordered_ks,
            recall={k: 0.0 for k in ordered_ks},
            hit={k: 0.0 for k in ordered_ks},
            mrr=0.0,
            n_questions=0,
            n_skipped=skipped,
        )

    recall = {
        k: sum(recall_at_k(ranking, q.gold_sections, k) for q, ranking in eligible) / n
        for k in ordered_ks
    }
    hit = {
        k: sum(hit_at_k(ranking, q.gold_sections, k) for q, ranking in eligible) / n
        for k in ordered_ks
    }
    mrr = sum(reciprocal_rank(ranking, q.gold_sections) for q, ranking in eligible) / n
    return RetrievalMetrics(
        k_values=ordered_ks,
        recall=recall,
        hit=hit,
        mrr=mrr,
        n_questions=n,
        n_skipped=skipped,
    )
