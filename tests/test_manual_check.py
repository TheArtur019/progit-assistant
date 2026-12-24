"""Тесты скрипта ручной проверки judge и согласия (M5)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_judge_agreement.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_judge_agreement", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


manual_script = _load_script()


def _predictions(count: int = 10) -> list[dict[str, Any]]:
    return [
        {
            "question_id": f"q{i:03d}",
            "question": f"Вопрос {i}?",
            "type": "answerable",
            "gold_sections": ["s#gold"],
            "gold_answer": "эталон",
            "gold_quote": "цитата",
            "found": True,
            "answer": "Ответ [1].",
            "sources": [{"number": 1, "section_id": "s#gold"}],
            "retrieved": [
                {
                    "chunk_id": f"c{i}",
                    "section_id": "s#gold",
                    "source_file": "book.asc",
                    "score": 0.9,
                    "text": "Текст контекста",
                }
            ],
            "judge": {
                "correctness": 2,
                "faithfulness": 1,
                "citation_ok": 1,
                "refusal_ok": 1,
                "reason": "ok",
            },
        }
        for i in range(count)
    ]


def test_select_sample_is_deterministic_twenty_percent() -> None:
    sample = manual_script.select_manual_sample(_predictions(10), fraction=0.2, seed=42)
    assert len(sample) == 2
    first = manual_script.select_manual_sample(_predictions(10), fraction=0.2, seed=42)
    assert [item["question_id"] for item in sample] == [item["question_id"] for item in first]
    assert [item["question_id"] for item in sample] == ["q000", "q001"]
    assert sample[0]["manual"] is None
    assert sample[0]["judge"]["correctness"] == 2
    assert sample[0]["context"][0]["section_id"] == "s#gold"
    assert len(sample[0]["context"][0]["text"]) > 0


def test_select_sample_rounds_up_and_validates() -> None:
    sample = manual_script.select_manual_sample(_predictions(71))
    assert len(sample) == 15
    with pytest.raises(manual_script.EvaluationError):
        manual_script.select_manual_sample([], fraction=0.2)
    with pytest.raises(manual_script.EvaluationError):
        manual_script.select_manual_sample(_predictions(2), fraction=0.0)
    with pytest.raises(manual_script.EvaluationError):
        manual_script.select_manual_sample(_predictions(2), fraction=1.5)


def test_score_manual_check_and_report_update(tmp_path: Path) -> None:
    records = manual_script.select_manual_sample(_predictions(10), fraction=0.2, seed=42)
    records[0]["manual"] = {
        "correctness": 2,
        "faithfulness": 1,
        "citation_ok": 1,
        "refusal_ok": 1,
    }
    records[1]["manual"] = {
        "correctness": 1,
        "faithfulness": 0,
        "citation_ok": 1,
        "refusal_ok": 1,
    }
    agreement = manual_script.score_manual_check(records)
    assert agreement["n_checked"] == 2
    assert agreement["overall_agreement"] == pytest.approx(6 / 8)
    assert agreement["field_agreement"]["correctness"] == 0.5
    assert agreement["field_agreement"]["faithfulness"] == 0.5
    assert agreement["all_fields_agreement"] == 0.5

    report_path = tmp_path / "report.md"
    report_path.write_text(
        "# Отчёт\n\n"
        "| Согласие judge с ручной проверкой (20%) | см. раздел | ≥ 80% | — |\n\n"
        "## Выводы\n\n- всё\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"quality_targets": {"x": True}}, ensure_ascii=False), encoding="utf-8"
    )
    check_path = tmp_path / "manual_check.jsonl"
    check_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    out_path = tmp_path / "agreement.json"

    code = manual_script.main(
        [
            "score",
            "--manual-check",
            str(check_path),
            "--out",
            str(out_path),
            "--report",
            str(report_path),
            "--summary",
            str(summary_path),
        ]
    )
    assert code == 0
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["n_checked"] == 2

    report = report_path.read_text(encoding="utf-8")
    assert "## Ручная проверка judge" in report
    assert "75.0%" in report
    assert "не достигнуто" in report
    assert "| Согласие judge с ручной проверкой (20%) | 75.0% | ≥ 80% | нет |" in report
    # Повторный запуск не дублирует раздел.
    assert (
        manual_script.main(
            ["score", "--manual-check", str(check_path), "--report", str(report_path)]
        )
        == 0
    )
    assert report_path.read_text(encoding="utf-8").count("## Ручная проверка judge") == 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["manual_check"]["n_checked"] == 2
    assert summary["quality_targets"]["judge_agreement_ge_80pct"] is False
    assert summary["quality_targets"]["x"] is True


def test_score_rejects_unfilled_or_invalid_manual(tmp_path: Path) -> None:
    records = manual_script.select_manual_sample(_predictions(3), fraction=0.2, seed=1)
    with pytest.raises(manual_script.EvaluationError, match="manual"):
        manual_script.score_manual_check(records)
    records[0]["manual"] = {
        "correctness": 9,
        "faithfulness": 1,
        "citation_ok": 1,
        "refusal_ok": 1,
    }
    with pytest.raises(manual_script.EvaluationError, match="correctness"):
        manual_script.score_manual_check(records)
    path = tmp_path / "bad.jsonl"
    path.write_text("{не json}\n", encoding="utf-8")
    assert manual_script.main(["score", "--manual-check", str(path)]) == 1
