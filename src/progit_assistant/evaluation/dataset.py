"""Eval-датасет ProGit Assistant: схема, загрузка, валидация и покрытие (M4).

Формат одной записи ``data/eval/questions.jsonl`` описан в spec.md §5.7::

    {
      "id": "q001",
      "question": "Как отменить изменения в файле, не трогая индекс?",
      "type": "answerable",
      "gold_sections": ["ch02-git-basics-chapter#отмена-изменений"],
      "gold_answer": "Использовать git restore <file> ...",
      "gold_quote": "git restore ...",
      "notes": ""
    }

Разметка ведётся на уровне разделов (``gold_sections``), а не чанков, чтобы
retrieval-метрики не зависели от стратегии чанкинга. Для unanswerable-вопросов
``gold_sections``, ``gold_answer`` и ``gold_quote`` пустые.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ANSWERABLE",
    "APPENDIX_ROOTS",
    "CHAPTER_ROOTS",
    "DEFAULT_DATASET_PATH",
    "KNOWN_ROOTS",
    "MAX_ANSWERABLE",
    "MAX_TOTAL",
    "MAX_UNANSWERABLE",
    "MIN_ANSWERABLE",
    "MIN_APPENDICES",
    "MIN_TOTAL",
    "MIN_UNANSWERABLE",
    "QUESTION_FIELDS",
    "QUESTION_TYPES",
    "UNANSWERABLE",
    "DatasetError",
    "DatasetStats",
    "EvalQuestion",
    "dataset_stats",
    "format_dataset_stats",
    "load_questions",
    "main",
    "normalize_question",
    "parse_question",
    "section_root",
    "validate_dataset",
    "write_questions",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"
QUESTION_TYPES = (ANSWERABLE, UNANSWERABLE)

# Корни section_id из корпуса progit2-ru (см. spec.md §5.7: все 10 глав + приложения).
CHAPTER_ROOTS = (
    "ch01-getting-started",
    "ch02-git-basics-chapter",
    "ch03-git-branching",
    "ch04-git-on-the-server",
    "ch05-distributed-git",
    "ch06-github",
    "ch07-git-tools",
    "ch08-customizing-git",
    "ch09-git-and-other-systems",
    "ch10-git-internals",
)
APPENDIX_ROOTS = (
    "A-git-in-other-environments",
    "B-embedding-git-in-your-applications",
    "C-git-commands",
)
KNOWN_ROOTS = CHAPTER_ROOTS + APPENDIX_ROOTS

QUESTION_FIELDS = (
    "id",
    "question",
    "type",
    "gold_sections",
    "gold_answer",
    "gold_quote",
    "notes",
)

MIN_TOTAL = 60
MAX_TOTAL = 80
MIN_ANSWERABLE = 45
MAX_ANSWERABLE = 60
MIN_UNANSWERABLE = 15
MAX_UNANSWERABLE = 20
MIN_APPENDICES = 2

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_NON_WORD_RE = re.compile(r"[^\w\s]+", re.UNICODE)


class DatasetError(ValueError):
    """Ошибка схемы, дубликатов или покрытия eval-датасета."""


def normalize_question(text: str) -> str:
    """Нормализовать вопрос для проверки дубликатов (регистр, пунктуация, ё)."""
    if not isinstance(text, str):
        raise TypeError("normalize_question: ожидается строка")
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    cleaned = _NON_WORD_RE.sub(" ", folded)
    return " ".join(cleaned.split())


def section_root(section_id: str) -> str:
    """Корень ``section_id``: ``ch02-git-basics-chapter#...`` → ``ch02-git-basics-chapter``."""
    if not isinstance(section_id, str) or not section_id.strip():
        raise DatasetError("section_id: ожидается непустая строка")
    return section_id.strip().split("#", 1)[0]


def _require_string(
    obj: Mapping[str, Any],
    field: str,
    where: str,
    *,
    allow_empty: bool = False,
) -> str:
    value = obj.get(field)
    if not isinstance(value, str):
        raise DatasetError(f"{where}: поле {field} должно быть строкой")
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise DatasetError(f"{where}: поле {field} не может быть пустым")
    return cleaned


@dataclass(frozen=True)
class EvalQuestion:
    """Одна запись eval-датасета (spec.md §5.7)."""

    id: str
    question: str
    type: str
    gold_sections: tuple[str, ...]
    gold_answer: str
    gold_quote: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать запись в JSON-объект формата spec.md §5.7."""
        return {
            "id": self.id,
            "question": self.question,
            "type": self.type,
            "gold_sections": list(self.gold_sections),
            "gold_answer": self.gold_answer,
            "gold_quote": self.gold_quote,
            "notes": self.notes,
        }


def parse_question(data: Any, *, where: str = "question") -> EvalQuestion:
    """Проверить и превратить JSON-объект в ``EvalQuestion``."""
    if not isinstance(data, Mapping):
        raise DatasetError(f"{where}: ожидается JSON-объект")
    expected = set(QUESTION_FIELDS)
    actual = set(data)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append("нет полей: " + ", ".join(missing))
        if extra:
            parts.append("лишние поля: " + ", ".join(extra))
        raise DatasetError(f"{where}: неверный набор полей ({'; '.join(parts)})")

    question_id = _require_string(data, "id", where)
    if not _ID_RE.match(question_id):
        raise DatasetError(
            f"{where}: id {question_id!r} должен состоять из латинских букв, цифр, '_' или '-'"
        )
    question = _require_string(data, "question", where)
    qtype = data.get("type")
    if not isinstance(qtype, str) or qtype not in QUESTION_TYPES:
        raise DatasetError(
            f"{where}: type должен быть одним из {QUESTION_TYPES}, получено {qtype!r}"
        )

    raw_sections = data.get("gold_sections")
    if not isinstance(raw_sections, list) or not all(
        isinstance(item, str) for item in raw_sections
    ):
        raise DatasetError(f"{where}: gold_sections должен быть списком строк")
    gold_sections: list[str] = []
    for section in raw_sections:
        cleaned_section = section.strip()
        if not cleaned_section:
            raise DatasetError(f"{where}: gold_sections не может содержать пустые строки")
        if cleaned_section in gold_sections:
            raise DatasetError(f"{where}: дубликат в gold_sections: {cleaned_section!r}")
        root = section_root(cleaned_section)
        if root not in KNOWN_ROOTS:
            raise DatasetError(f"{where}: неизвестный корень раздела в gold_sections: {root!r}")
        gold_sections.append(cleaned_section)

    notes = data.get("notes")
    if not isinstance(notes, str):
        raise DatasetError(f"{where}: notes должен быть строкой")
    notes = notes.strip()

    gold_answer = data.get("gold_answer")
    gold_quote = data.get("gold_quote")
    if not isinstance(gold_answer, str):
        raise DatasetError(f"{where}: gold_answer должен быть строкой")
    if not isinstance(gold_quote, str):
        raise DatasetError(f"{where}: gold_quote должен быть строкой")
    gold_answer = gold_answer.strip()
    gold_quote = gold_quote.strip()

    if qtype == ANSWERABLE:
        if not gold_sections:
            raise DatasetError(f"{where}: answerable-вопрос должен иметь непустой gold_sections")
        if not gold_answer:
            raise DatasetError(f"{where}: answerable-вопрос должен иметь непустой gold_answer")
        if not gold_quote:
            raise DatasetError(f"{where}: answerable-вопрос должен иметь непустой gold_quote")
    else:
        if gold_sections:
            raise DatasetError(f"{where}: unanswerable-вопрос должен иметь пустой gold_sections")
        if gold_answer:
            raise DatasetError(f"{where}: unanswerable-вопрос должен иметь пустой gold_answer")
        if gold_quote:
            raise DatasetError(f"{where}: unanswerable-вопрос должен иметь пустой gold_quote")

    return EvalQuestion(
        id=question_id,
        question=question,
        type=qtype,
        gold_sections=tuple(gold_sections),
        gold_answer=gold_answer,
        gold_quote=gold_quote,
        notes=notes,
    )


def _check_duplicates(questions: Sequence[EvalQuestion]) -> None:
    seen_ids: dict[str, int] = {}
    seen_questions: dict[str, str] = {}
    for index, item in enumerate(questions, start=1):
        if not isinstance(item, EvalQuestion):
            raise DatasetError(f"questions[{index}]: ожидается EvalQuestion")
        if item.id in seen_ids:
            raise DatasetError(f"Дубликат id {item.id!r}: записи {seen_ids[item.id]} и {index}")
        seen_ids[item.id] = index
        normalized = normalize_question(item.question)
        if not normalized:
            raise DatasetError(f"{item.id}: вопрос пуст после нормализации")
        if normalized in seen_questions:
            raise DatasetError(
                f"Дубликат вопроса: {item.id!r} и {seen_questions[normalized]!r}: {item.question!r}"
            )
        seen_questions[normalized] = item.id


def load_questions(path: str | Path = DEFAULT_DATASET_PATH) -> list[EvalQuestion]:
    """Прочитать JSONL-датасет и проверить схему, уникальность id и вопросов."""
    source = Path(path)
    if not source.is_file():
        raise DatasetError(f"Файл датасета не найден: {source}")
    questions: list[EvalQuestion] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                where = f"{source}:{line_no}"
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"{where}: некорректный JSON: {exc}") from exc
                questions.append(parse_question(data, where=where))
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetError(f"Не удалось прочитать датасет {source}: {exc}") from exc
    if not questions:
        raise DatasetError(f"Датасет {source} пуст")
    _check_duplicates(questions)
    return questions


def write_questions(path: str | Path, questions: Sequence[EvalQuestion]) -> int:
    """Записать вопросы в JSONL в порядке последовательности; вернуть число строк."""
    target = Path(path)
    lines: list[str] = []
    for index, item in enumerate(questions, start=1):
        if not isinstance(item, EvalQuestion):
            raise DatasetError(f"questions[{index}]: ожидается EvalQuestion")
        lines.append(json.dumps(item.to_dict(), ensure_ascii=False, separators=(",", ":")))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Не удалось записать датасет {target}: {exc}") from exc
    return len(lines)


@dataclass(frozen=True)
class DatasetStats:
    """Сводка по датасету: размеры и покрытие глав/приложений."""

    total: int
    answerable: int
    unanswerable: int
    chapters: dict[str, int]
    appendices: dict[str, int]

    @property
    def covered_chapters(self) -> tuple[str, ...]:
        return tuple(root for root in CHAPTER_ROOTS if self.chapters.get(root, 0) > 0)

    @property
    def covered_appendices(self) -> tuple[str, ...]:
        return tuple(root for root in APPENDIX_ROOTS if self.appendices.get(root, 0) > 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "answerable": self.answerable,
            "unanswerable": self.unanswerable,
            "chapters": dict(self.chapters),
            "appendices": dict(self.appendices),
            "covered_chapters": list(self.covered_chapters),
            "covered_appendices": list(self.covered_appendices),
        }


def dataset_stats(questions: Sequence[EvalQuestion]) -> DatasetStats:
    """Посчитать количество вопросов и покрытие корней разделов."""
    _check_duplicates(questions)
    chapter_counts = Counter[str]()
    appendix_counts = Counter[str]()
    answerable = 0
    unanswerable = 0
    for item in questions:
        if item.type == ANSWERABLE:
            answerable += 1
        else:
            unanswerable += 1
        roots = {section_root(section) for section in item.gold_sections}
        for root in roots:
            if root in CHAPTER_ROOTS:
                chapter_counts[root] += 1
            elif root in APPENDIX_ROOTS:
                appendix_counts[root] += 1
    chapters = {root: chapter_counts.get(root, 0) for root in CHAPTER_ROOTS}
    appendices = {root: appendix_counts.get(root, 0) for root in APPENDIX_ROOTS}
    return DatasetStats(
        total=len(questions),
        answerable=answerable,
        unanswerable=unanswerable,
        chapters=chapters,
        appendices=appendices,
    )


def validate_dataset(
    questions: Sequence[EvalQuestion],
    *,
    known_sections: Collection[str] | None = None,
) -> DatasetStats:
    """Проверить DoD датасета: 60–80 записей, 45–60 answerable, 15–20 unanswerable, покрытие."""
    stats = dataset_stats(questions)
    problems: list[str] = []
    if not MIN_TOTAL <= stats.total <= MAX_TOTAL:
        problems.append(f"всего вопросов {stats.total}, нужно {MIN_TOTAL}–{MAX_TOTAL}")
    if not MIN_ANSWERABLE <= stats.answerable <= MAX_ANSWERABLE:
        problems.append(f"answerable {stats.answerable}, нужно {MIN_ANSWERABLE}–{MAX_ANSWERABLE}")
    if not MIN_UNANSWERABLE <= stats.unanswerable <= MAX_UNANSWERABLE:
        problems.append(
            f"unanswerable {stats.unanswerable}, нужно {MIN_UNANSWERABLE}–{MAX_UNANSWERABLE}"
        )
    missing_chapters = [root for root in CHAPTER_ROOTS if stats.chapters[root] == 0]
    if missing_chapters:
        problems.append("нет вопросов по главам: " + ", ".join(missing_chapters))
    covered_appendices = list(stats.covered_appendices)
    if len(covered_appendices) < MIN_APPENDICES:
        problems.append(
            f"покрыто приложений {len(covered_appendices)}, нужно минимум {MIN_APPENDICES}: "
            + ", ".join(covered_appendices or ("нет",))
        )

    if known_sections is not None:
        known = set(known_sections)
        unknown: list[str] = []
        for item in questions:
            for section in item.gold_sections:
                if section not in known and section not in unknown:
                    unknown.append(section)
        if unknown:
            problems.append("gold_sections отсутствуют в индексе/корпусе: " + ", ".join(unknown))

    if problems:
        raise DatasetError("Датасет не прошёл проверку: " + "; ".join(problems))
    return stats


def format_dataset_stats(stats: DatasetStats) -> str:
    """Человекочитаемая сводка по датасету для stdout."""
    lines = [
        f"Всего вопросов: {stats.total} "
        f"(answerable: {stats.answerable}, unanswerable: {stats.unanswerable})",
        f"Покрытие глав: {len(stats.covered_chapters)}/{len(CHAPTER_ROOTS)}",
    ]
    for root in CHAPTER_ROOTS:
        lines.append(f"  {root}: {stats.chapters[root]}")
    lines.append(f"Покрытие приложений: {len(stats.covered_appendices)}/{len(APPENDIX_ROOTS)}")
    for root in APPENDIX_ROOTS:
        lines.append(f"  {root}: {stats.appendices[root]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Проверить датасет из командной строки: ``python -m ...dataset [PATH]``."""
    parser = argparse.ArgumentParser(description="Проверить eval-датасет questions.jsonl.")
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_DATASET_PATH),
        help=f"путь к JSONL-датасету (по умолчанию {DEFAULT_DATASET_PATH})",
    )
    args = parser.parse_args(argv)
    try:
        questions = load_questions(args.path)
        stats = validate_dataset(questions)
    except DatasetError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(format_dataset_stats(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
