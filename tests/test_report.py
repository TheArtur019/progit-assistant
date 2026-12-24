"""Тесты eval-прогона и отчётов: metrics.json, predictions.jsonl, report.md (M5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from progit_assistant.config import config_from_dict
from progit_assistant.evaluation.dataset import EvalQuestion, write_questions
from progit_assistant.evaluation.report import (
    EvaluationError,
    Prediction,
    compute_judge_agreement,
    error_examples,
    render_comparison_report,
    render_report,
    run_evaluation,
)
from progit_assistant.retrieval import SearchResult


def _questions() -> list[EvalQuestion]:
    return [
        EvalQuestion(
            id="q1",
            question="Как отменить изменения?",
            type="answerable",
            gold_sections=("ch02-git-basics-chapter#undo",),
            gold_answer="git restore",
            gold_quote="git restore file",
            notes="",
        ),
        EvalQuestion(
            id="q2",
            question="Как создать ветку?",
            type="answerable",
            gold_sections=("ch03-git-branching#branch", "ch03-git-branching#create"),
            gold_answer="git branch",
            gold_quote="git branch name",
            notes="",
        ),
        EvalQuestion(
            id="q3",
            question="Как испечь шарлотку?",
            type="unanswerable",
            gold_sections=(),
            gold_answer="",
            gold_quote="",
            notes="вне книги",
        ),
    ]


class FakeRetriever:
    def __init__(self, rankings: dict[str, list[SearchResult]]) -> None:
        self.rankings = rankings
        self.calls: list[tuple[str, int | None]] = []

    def search(self, query: str, *, top_k: int | None = None) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return list(self.rankings.get(query, []))


class RoutingClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][-1]["content"]
        if "судья" in system.casefold():
            if "Тип вопроса: unanswerable" in user:
                return json.dumps(
                    {
                        "correctness": 2,
                        "faithfulness": 1,
                        "citation_ok": 1,
                        "refusal_ok": 1,
                        "reason": "корректный отказ",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "correctness": 2,
                    "faithfulness": 1,
                    "citation_ok": 1,
                    "refusal_ok": 1,
                    "reason": "ответ верный",
                },
                ensure_ascii=False,
            )
        if "шарлотк" in user.casefold():
            return json.dumps(
                {
                    "found": False,
                    "answer": "В документации нет ответа на этот вопрос.",
                    "sources": [],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "found": True,
                "answer": "Ответ по документации [1].",
                "sources": [1],
            },
            ensure_ascii=False,
        )


def _result(chunk_id: str, section_id: str, score: float = 1.0) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        score=score,
        section_id=section_id,
        source_file="book.asc",
        text=f"Текст {section_id}",
    )


def test_run_evaluation_writes_metrics_predictions_and_report(tmp_path: Path) -> None:
    dataset_path = tmp_path / "questions.jsonl"
    write_questions(dataset_path, _questions())
    cfg = config_from_dict(
        {
            "retrieval": {"mode": "hybrid", "top_k": 2},
            "generation": {"prompt": "strict"},
            "eval": {"dataset": str(dataset_path), "k_values": [1, 3, 5, 10]},
        }
    )
    rankings = {
        "Как отменить изменения?": [
            _result("c1", "ch02-git-basics-chapter#undo"),
            _result("c2", "ch02-git-basics-chapter#other"),
            _result("c3", "ch02-git-basics-chapter#undo"),
        ],
        "Как создать ветку?": [
            _result("c4", "ch03-git-branching#other"),
            _result("c5", "ch03-git-branching#branch"),
        ],
        "Как испечь шарлотку?": [_result("c6", "ch01-getting-started#intro")],
    }
    retriever = FakeRetriever(rankings)
    client = RoutingClient()
    results_dir = tmp_path / "results"

    run = run_evaluation(
        cfg,
        retriever=retriever,
        client=client,
        run_id="test-run",
        config_name="cfg_name",
        results_dir=results_dir,
        dataset_path=dataset_path,
    )

    assert run.metrics_path.is_file()
    assert run.predictions_path.is_file()
    assert run.report_path.is_file()
    metrics = json.loads(run.metrics_path.read_text(encoding="utf-8"))
    assert metrics["schema_version"] == 1
    assert metrics["config_name"] == "cfg_name"
    assert metrics["dataset"]["evaluated"] == 3
    assert metrics["dataset"]["answerable"] == 2
    assert metrics["dataset"]["unanswerable"] == 1
    assert metrics["retrieval"]["recall@1"] == pytest.approx(0.5)
    assert metrics["retrieval"]["recall@3"] == pytest.approx(0.75)
    assert metrics["retrieval"]["hit@1"] == pytest.approx(0.5)
    assert metrics["retrieval"]["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert metrics["answers"]["refusal_accuracy"] == 1.0
    assert metrics["answers"]["correctness"] == 2.0

    # Ретривер вызывается один раз на вопрос с глубиной max(k_values).
    assert retriever.calls == [
        ("Как отменить изменения?", 10),
        ("Как создать ветку?", 10),
        ("Как испечь шарлотку?", 10),
    ]
    # 3 генерации + 3 judge
    assert len(client.calls) == 6
    prediction_lines = run.predictions_path.read_text(encoding="utf-8").splitlines()
    assert len(prediction_lines) == 3
    first = json.loads(prediction_lines[0])
    assert first["question_id"] == "q1"
    assert first["found"] is True
    assert first["judge"]["correctness"] == 2
    assert first["retrieved_sections"][0] == "ch02-git-basics-chapter#undo"
    report = run.report_path.read_text(encoding="utf-8")
    assert "# Eval-отчёт: cfg_name" in report
    assert "Recall@5" in report
    assert "MRR" in report
    assert "Конфигурация" in report
    assert "Выводы" in report
    assert "Примеры ошибок" in report


def test_run_evaluation_respects_limit_and_can_inject_questions(tmp_path: Path) -> None:
    cfg = config_from_dict({"retrieval": {"top_k": 1}, "eval": {"k_values": [1, 3]}})
    retriever = FakeRetriever(
        {
            "Как отменить изменения?": [_result("c1", "ch02-git-basics-chapter#undo")],
            "Как создать ветку?": [_result("c2", "ch03-git-branching#other")],
        }
    )
    run = run_evaluation(
        cfg,
        retriever=retriever,
        client=RoutingClient(),
        run_id="limited",
        config_name="limited",
        results_dir=tmp_path,
        limit=1,
        questions=_questions(),
    )
    assert run.metrics["dataset"]["evaluated"] == 1
    assert run.metrics["dataset"]["total"] == 3
    assert len(run.predictions) == 1


@pytest.mark.parametrize("limit", [0, -1, True])
def test_run_evaluation_rejects_invalid_limit(tmp_path: Path, limit: Any) -> None:
    cfg = config_from_dict({})
    with pytest.raises(EvaluationError):
        run_evaluation(
            cfg,
            retriever=FakeRetriever({}),
            client=RoutingClient(),
            run_id="x",
            config_name="x",
            results_dir=tmp_path,
            limit=limit,
            questions=_questions(),
        )


def test_error_examples_selects_several_errors_and_deduplicates() -> None:
    predictions = [
        Prediction(
            question_id=f"q{i:02d}",
            question=f"Вопрос {i}",
            type="answerable",
            gold_sections=("s#gold",),
            gold_answer="эталон",
            gold_quote="цитата",
            retrieved=(),
            retrieved_sections=("other",),
            answer="ответ",
            found=(i != 1),
            sources=(),
            used_llm=True,
            judge={
                "correctness": 0 if i < 4 else 2,
                "faithfulness": 1,
                "citation_ok": 0 if i == 4 else 1,
                "refusal_ok": 1,
                "reason": "тест",
            },
        )
        for i in range(1, 9)
    ]
    examples = error_examples(predictions, limit=5)
    assert len(examples) == 5
    assert examples[0][0].question_id == "q01"  # неверный отказ — самый важный
    assert all(reasons for _, reasons in examples)


def test_render_report_includes_5_to_10_error_examples() -> None:
    predictions = [
        Prediction(
            question_id=f"q{i:02d}",
            question="Вопрос?",
            type="answerable",
            gold_sections=("s#gold",),
            gold_answer="эталон",
            gold_quote="цитата",
            retrieved=(),
            retrieved_sections=("s#other",),
            answer="Неверный ответ",
            found=True,
            sources=(),
            used_llm=True,
            judge={
                "correctness": 0,
                "faithfulness": 0,
                "citation_ok": 0,
                "refusal_ok": 1,
                "reason": "ошибка",
            },
        )
        for i in range(8)
    ]
    metrics = {
        "run_id": "r",
        "config_name": "c",
        "dataset": {"path": "d", "evaluated": 8, "total": 8, "answerable": 8, "unanswerable": 0},
        "config": {
            "retrieval": {},
            "chunking": {},
            "generation": {},
            "eval": {"k_values": [1, 3, 5, 10]},
        },
        "retrieval": {"recall@5": 0.0, "mrr": 0.0, "n_questions": 8},
        "answers": {},
        "timings": {"total_seconds": 1.0, "seconds_per_question": 0.125},
    }
    report = render_report(metrics, predictions)
    assert report.count("### ") == 8


def test_render_comparison_report_builds_table_and_conclusions() -> None:
    def run(
        name: str, strategy: str, mode: str, rerank: bool, prompt: str, recall5: float, mrr: float
    ) -> dict[str, Any]:
        return {
            "run_id": name,
            "config_name": name,
            "config": {
                "chunking": {"strategy": strategy},
                "retrieval": {"mode": mode, "rerank": {"enabled": rerank}},
                "generation": {"prompt": prompt},
            },
            "retrieval": {"recall@5": recall5, "recall@10": recall5, "mrr": mrr, "hit@5": recall5},
            "answers": {
                "refusal_accuracy": 0.9,
                "correctness": 1.5,
                "faithfulness": 0.9,
                "citation_ok": 0.9,
                "refusal_ok": 0.9,
            },
            "timings": {"total_seconds": 10.0},
        }

    runs = [
        run("01_fixed_dense", "fixed", "dense", False, "strict", 0.5, 0.6),
        run("02_headings_dense", "headings", "dense", False, "strict", 0.6, 0.7),
        run("04_hybrid", "headings", "hybrid", False, "strict", 0.7, 0.8),
        run("05_hybrid_rerank", "headings", "hybrid", True, "strict", 0.8, 0.9),
        run("06_hybrid_rerank_concise", "headings", "hybrid", True, "concise", 0.8, 0.9),
    ]
    report = render_comparison_report(runs, baseline_name="02_headings_dense")
    assert "| Конфиг |" in report
    assert "01_fixed_dense" in report
    assert "05_hybrid_rerank" in report
    assert "Лучший конфиг" in report
    assert "05_hybrid_rerank" in report
    assert "+33.3%" in report
    assert "Вклад чанкинга" in report
    assert "Влияние промпта" in report


def test_compute_judge_agreement() -> None:
    records = [
        {
            "judge": {"correctness": 2, "faithfulness": 1, "citation_ok": 1, "refusal_ok": 1},
            "manual": {"correctness": 2, "faithfulness": 1, "citation_ok": 1, "refusal_ok": 1},
        },
        {
            "judge": {"correctness": 1, "faithfulness": 0, "citation_ok": 1, "refusal_ok": 1},
            "manual": {"correctness": 2, "faithfulness": 0, "citation_ok": 1, "refusal_ok": 1},
        },
    ]
    result = compute_judge_agreement(records)
    assert result["n_checked"] == 2
    assert result["field_agreement"]["correctness"] == 0.5
    assert result["field_agreement"]["faithfulness"] == 1.0
    assert result["overall_agreement"] == pytest.approx(7 / 8)
    assert result["all_fields_agreement"] == 0.5
    with pytest.raises(EvaluationError):
        compute_judge_agreement([{"judge": {}}])
