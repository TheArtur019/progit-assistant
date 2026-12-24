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

__all__ = [
    "ANSWERABLE",
    "APPENDIX_ROOTS",
    "CHAPTER_ROOTS",
    "DEFAULT_DATASET_PATH",
    "KNOWN_ROOTS",
    "UNANSWERABLE",
    "DatasetError",
    "DatasetStats",
    "EvalQuestion",
    "dataset_stats",
    "format_dataset_stats",
    "load_questions",
    "normalize_question",
    "parse_question",
    "section_root",
    "validate_dataset",
    "write_questions",
]


def __getattr__(name: str) -> Any:
    """Лениво импортировать публичные объекты, чтобы ``python -m`` не дублировал модуль."""
    if name in __all__:
        module = import_module("progit_assistant.evaluation.dataset")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
