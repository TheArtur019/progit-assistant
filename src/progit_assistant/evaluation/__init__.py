"""Eval-харнесс ProGit Assistant: датасет, метрики, judge и отчёты."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from progit_assistant.evaluation.dataset import (
        ANSWERABLE,
        APPENDIX_ROOTS,
        CHAPTER_ROOTS,
        DEFAULT_DATASET_PATH,
        KNOWN_ROOTS,
        UNANSWERABLE,
        DatasetError,
        DatasetStats,
        EvalQuestion,
        dataset_stats,
        format_dataset_stats,
        load_questions,
        normalize_question,
        parse_question,
        section_root,
        validate_dataset,
        write_questions,
    )
    from progit_assistant.evaluation.judge import (
        JudgeCache,
        JudgeError,
        JudgeResult,
        build_judge_messages,
        judge_prediction,
        parse_judge_response,
    )
    from progit_assistant.evaluation.report import (
        DEFAULT_RESULTS_DIR,
        EvaluationError,
        EvaluationRun,
        Prediction,
        compute_judge_agreement,
        error_examples,
        metrics_summary,
        render_comparison_report,
        render_report,
        run_evaluation,
        write_predictions,
    )
    from progit_assistant.evaluation.retrieval_metrics import (
        RetrievalMetrics,
        RetrievalMetricsError,
        evaluate_retrieval,
        hit_at_k,
        recall_at_k,
        reciprocal_rank,
        unique_sections,
    )

_EXPORTS: dict[str, str] = {
    "ANSWERABLE": "dataset",
    "APPENDIX_ROOTS": "dataset",
    "CHAPTER_ROOTS": "dataset",
    "DEFAULT_DATASET_PATH": "dataset",
    "KNOWN_ROOTS": "dataset",
    "UNANSWERABLE": "dataset",
    "DatasetError": "dataset",
    "DatasetStats": "dataset",
    "EvalQuestion": "dataset",
    "dataset_stats": "dataset",
    "format_dataset_stats": "dataset",
    "load_questions": "dataset",
    "normalize_question": "dataset",
    "parse_question": "dataset",
    "section_root": "dataset",
    "validate_dataset": "dataset",
    "write_questions": "dataset",
    "JudgeCache": "judge",
    "JudgeError": "judge",
    "JudgeResult": "judge",
    "build_judge_messages": "judge",
    "judge_prediction": "judge",
    "parse_judge_response": "judge",
    "DEFAULT_RESULTS_DIR": "report",
    "EvaluationError": "report",
    "EvaluationRun": "report",
    "Prediction": "report",
    "compute_judge_agreement": "report",
    "error_examples": "report",
    "metrics_summary": "report",
    "render_comparison_report": "report",
    "render_report": "report",
    "run_evaluation": "report",
    "write_predictions": "report",
    "RetrievalMetrics": "retrieval_metrics",
    "RetrievalMetricsError": "retrieval_metrics",
    "evaluate_retrieval": "retrieval_metrics",
    "hit_at_k": "retrieval_metrics",
    "reciprocal_rank": "retrieval_metrics",
    "recall_at_k": "retrieval_metrics",
    "unique_sections": "retrieval_metrics",
}

__all__ = [
    "ANSWERABLE",
    "APPENDIX_ROOTS",
    "CHAPTER_ROOTS",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_RESULTS_DIR",
    "KNOWN_ROOTS",
    "UNANSWERABLE",
    "DatasetError",
    "DatasetStats",
    "EvaluationError",
    "EvaluationRun",
    "EvalQuestion",
    "JudgeCache",
    "JudgeError",
    "JudgeResult",
    "Prediction",
    "RetrievalMetrics",
    "RetrievalMetricsError",
    "build_judge_messages",
    "compute_judge_agreement",
    "dataset_stats",
    "error_examples",
    "evaluate_retrieval",
    "format_dataset_stats",
    "hit_at_k",
    "judge_prediction",
    "load_questions",
    "metrics_summary",
    "normalize_question",
    "parse_judge_response",
    "parse_question",
    "recall_at_k",
    "reciprocal_rank",
    "render_comparison_report",
    "render_report",
    "run_evaluation",
    "section_root",
    "unique_sections",
    "validate_dataset",
    "write_predictions",
    "write_questions",
]


def __getattr__(name: str) -> Any:
    """Лениво импортировать публичные объекты, чтобы ``python -m`` не дублировал модуль."""
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        module = import_module(f"progit_assistant.evaluation.{module_name}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
