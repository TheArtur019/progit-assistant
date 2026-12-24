#!/usr/bin/env python3
"""Выборка 20% ответов для ручной проверки и расчёт согласия с LLM-judge (M5).

Пример:
    python scripts/check_judge_agreement.py select \\
        --predictions results/experiments/05_hybrid_rerank_strict/predictions.jsonl \\
        --out results/reference/manual_check.jsonl

После заполнения поля ``manual`` у каждой записи (словарь с полями
``correctness``, ``faithfulness``, ``citation_ok``, ``refusal_ok``):
    python scripts/check_judge_agreement.py score \\
        --manual-check results/reference/manual_check.jsonl \\
        --out results/reference/judge_agreement.json \\
        --report results/reference/report.md \\
        --summary results/reference/summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:  # запуск без установленного пакета
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from progit_assistant.evaluation.report import (  # noqa: E402
    EvaluationError,
    compute_judge_agreement,
)

logger = logging.getLogger(__name__)

SCORE_FIELDS = ("correctness", "faithfulness", "citation_ok", "refusal_ok")
ALLOWED_SCORES: dict[str, tuple[int, ...]] = {
    "correctness": (0, 1, 2),
    "faithfulness": (0, 1),
    "citation_ok": (0, 1),
    "refusal_ok": (0, 1),
}
MANUAL_SECTION_MARKER = "## Ручная проверка judge"
TARGET_ROW_PREFIX = "| Согласие judge с ручной проверкой (20%) |"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise EvaluationError(f"Файл не найден: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"{path}:{line_number}: некорректный JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise EvaluationError(f"{path}:{line_number}: ожидается JSON-объект")
        records.append(loaded)
    return records


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dict(record), ensure_ascii=False) for record in records]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return len(lines)


def select_manual_sample(
    predictions: Sequence[Mapping[str, Any]],
    *,
    fraction: float = 0.2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Детерминированно отобрать ``ceil(fraction * N)`` ответов для проверки."""
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise EvaluationError("fraction: ожидается число в диапазоне (0, 1]")
    if not math.isfinite(float(fraction)) or not 0.0 < float(fraction) <= 1.0:
        raise EvaluationError("fraction: ожидается число в диапазоне (0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvaluationError("seed: ожидается целое число")
    if not predictions:
        raise EvaluationError("predictions: нет записей для выборки")
    for index, item in enumerate(predictions):
        if not isinstance(item, Mapping):
            raise EvaluationError(f"predictions[{index}]: ожидается объект")
        if not isinstance(item.get("question_id"), str) or not item["question_id"].strip():
            raise EvaluationError(f"predictions[{index}]: нет question_id")
        judge = item.get("judge")
        if not isinstance(judge, Mapping):
            raise EvaluationError(f"predictions[{index}]: нет оценок judge")

    size = max(1, math.ceil(len(predictions) * float(fraction)))
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(predictions)), min(size, len(predictions))))
    selected: list[dict[str, Any]] = []
    for index in indices:
        item = predictions[index]
        retrieved = item.get("retrieved", [])
        context: list[dict[str, Any]] = []
        if isinstance(retrieved, Sequence) and not isinstance(retrieved, (str, bytes)):
            for entry in list(retrieved)[:5]:
                if not isinstance(entry, Mapping):
                    continue
                context.append(
                    {
                        "section_id": entry.get("section_id", ""),
                        "source_file": entry.get("source_file", ""),
                        "score": entry.get("score"),
                        "text": entry.get("text", ""),
                    }
                )
        selected.append(
            {
                "question_id": item["question_id"],
                "question": item.get("question", ""),
                "type": item.get("type", ""),
                "gold_sections": item.get("gold_sections", []),
                "gold_answer": item.get("gold_answer", ""),
                "gold_quote": item.get("gold_quote", ""),
                "found": item.get("found"),
                "answer": item.get("answer", ""),
                "sources": item.get("sources", []),
                "context": context,
                "judge": {name: item["judge"].get(name) for name in (*SCORE_FIELDS, "reason")},
                "manual": None,
            }
        )
    return selected


def _validate_scores(scores: Mapping[str, Any], *, label: str) -> dict[str, int]:
    validated: dict[str, int] = {}
    for name in SCORE_FIELDS:
        if name not in scores:
            raise EvaluationError(f"{label}: нет поля {name}")
        value = scores[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in ALLOWED_SCORES[name]
        ):
            raise EvaluationError(
                f"{label}.{name}: ожидается целое из {ALLOWED_SCORES[name]}, получено {value!r}"
            )
        validated[name] = value
    return validated


def score_manual_check(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Проверить заполненные записи и посчитать согласие с judge."""
    if not records:
        raise EvaluationError("manual_check: нет записей")
    cleaned: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise EvaluationError(f"records[{index}]: ожидается объект")
        question_id = record.get("question_id", f"#{index}")
        judge_raw = record.get("judge")
        manual_raw = record.get("manual")
        if not isinstance(judge_raw, Mapping):
            raise EvaluationError(f"{question_id}: отсутствует объект judge")
        if not isinstance(manual_raw, Mapping):
            raise EvaluationError(
                f"{question_id}: поле manual не заполнено (нужен объект с 4 оценками)"
            )
        judge = _validate_scores(judge_raw, label=f"{question_id}.judge")
        manual = _validate_scores(manual_raw, label=f"{question_id}.manual")
        cleaned.append({"question_id": question_id, "judge": judge, "manual": manual})

    agreement = compute_judge_agreement(cleaned)
    agreement["questions"] = [
        {
            "question_id": item["question_id"],
            "judge": item["judge"],
            "manual": item["manual"],
        }
        for item in cleaned
    ]
    return agreement


def render_agreement_section(agreement: Mapping[str, Any]) -> str:
    """Собрать markdown-раздел о ручной проверке для ``report.md``."""
    n_checked = int(agreement.get("n_checked", 0))
    field_agreement = agreement.get("field_agreement", {})
    names = {
        "correctness": "correctness",
        "faithfulness": "faithfulness",
        "citation_ok": "citation_ok",
        "refusal_ok": "refusal_ok",
    }
    overall = float(agreement.get("overall_agreement", 0.0))
    all_equal = float(agreement.get("all_fields_agreement", 0.0))
    target_ok = overall >= 0.80
    lines = [
        MANUAL_SECTION_MARKER,
        "",
        f"- Проверено ответов вручную: {n_checked}.",
        "- Оценки judge сверялись с ручными по 4 полям: "
        "correctness, faithfulness, citation_ok, refusal_ok.",
        "",
        "| Поле | Согласие |",
        "|---|---:|",
    ]
    if isinstance(field_agreement, Mapping):
        for name, title in names.items():
            value = field_agreement.get(name, 0.0)
            value_float = float(value) if isinstance(value, (int, float)) else 0.0
            lines.append(f"| {title} | {value_float * 100:.1f}% |")
    lines.extend(
        [
            "",
            f"- Общее согласие по всем оценкам: **{overall * 100:.1f}%** "
            f"(цель ≥ 80%) — {'достигнуто' if target_ok else 'не достигнуто'}.",
            f"- Полное совпадение всех 4 полей: {all_equal * 100:.1f}%.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _update_target_row(report: str, agreement: Mapping[str, Any]) -> str:
    overall = float(agreement.get("overall_agreement", 0.0))
    achieved = "да" if overall >= 0.80 else "нет"
    row = f"{TARGET_ROW_PREFIX} {overall * 100:.1f}% | ≥ 80% | {achieved} |"
    pattern = re.compile(rf"^{re.escape(TARGET_ROW_PREFIX)}.*$", re.MULTILINE)
    if not pattern.search(report):
        return report
    return pattern.sub(row, report, count=1)


def _append_or_replace_report(
    report_path: Path, section: str, agreement: Mapping[str, Any]
) -> None:
    report = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    if MANUAL_SECTION_MARKER in report:
        report = report.split(MANUAL_SECTION_MARKER, 1)[0].rstrip() + "\n\n"
    else:
        report = report.rstrip() + "\n\n"
    report = _update_target_row(report, agreement)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + section, encoding="utf-8")


def _update_summary(summary_path: Path, agreement: Mapping[str, Any]) -> None:
    if not summary_path.is_file():
        raise EvaluationError(f"summary.json не найден: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"{summary_path}: некорректный JSON: {exc}") from exc
    if not isinstance(summary, dict):
        raise EvaluationError(f"{summary_path}: ожидается JSON-объект")
    overall = float(agreement.get("overall_agreement", 0.0))
    summary["manual_check"] = {
        "n_checked": agreement.get("n_checked", 0),
        "overall_agreement": overall,
        "all_fields_agreement": agreement.get("all_fields_agreement", 0.0),
        "field_agreement": agreement.get("field_agreement", {}),
    }
    targets = summary.setdefault("quality_targets", {})
    if isinstance(targets, dict):
        targets["judge_agreement_ge_80pct"] = overall >= 0.80
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _cmd_select(args: argparse.Namespace) -> int:
    predictions = _read_jsonl(Path(args.predictions))
    sample = select_manual_sample(predictions, fraction=args.fraction, seed=args.seed)
    written = _write_jsonl(Path(args.out), sample)
    print(
        f"Выбрано {written} из {len(predictions)} ответов ({written / len(predictions) * 100:.1f}%)."
    )
    print(f"Файл для ручной разметки: {args.out}")
    print("Заполните поле manual у каждой записи и запустите команду `score`.")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    records = _read_jsonl(Path(args.manual_check))
    agreement = score_manual_check(records)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(agreement, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Согласие записано: {out_path}")
    print(f"Проверено ответов: {agreement['n_checked']}")
    for name, value in agreement["field_agreement"].items():
        print(f"  {name}: {float(value) * 100:.1f}%")
    print(f"  общее согласие: {float(agreement['overall_agreement']) * 100:.1f}%")
    print(f"  полное совпадение: {float(agreement['all_fields_agreement']) * 100:.1f}%")
    if args.report:
        _append_or_replace_report(Path(args.report), render_agreement_section(agreement), agreement)
        print(f"Раздел добавлен в отчёт: {args.report}")
    if args.summary:
        _update_summary(Path(args.summary), agreement)
        print(f"summary.json обновлён: {args.summary}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ручная проверка 20% ответов и согласие с LLM-judge."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    select_p = sub.add_parser("select", help="отобрать 20% ответов из predictions.jsonl")
    select_p.add_argument("--predictions", required=True, help="путь к predictions.jsonl")
    select_p.add_argument("--out", required=True, help="куда записать manual_check.jsonl")
    select_p.add_argument("--fraction", type=float, default=0.2, help="доля выборки (0.2)")
    select_p.add_argument("--seed", type=int, default=42, help="seed детерминированной выборки")
    select_p.set_defaults(handler=_cmd_select)

    score_p = sub.add_parser("score", help="посчитать согласие judge с заполненным manual")
    score_p.add_argument("--manual-check", required=True, help="заполненный manual_check.jsonl")
    score_p.add_argument("--out", default=None, help="куда записать judge_agreement.json")
    score_p.add_argument("--report", default=None, help="append-раздел в report.md")
    score_p.add_argument("--summary", default=None, help="обновить summary.json")
    score_p.set_defaults(handler=_cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (EvaluationError, OSError, ValueError) as exc:
        logger.error("Ошибка ручной проверки: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
