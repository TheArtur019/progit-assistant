"""Тесты скрипта матрицы экспериментов spec.md §6 (M5)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from progit_assistant.config import Config, config_to_dict
from progit_assistant.evaluation import EvaluationRun, Prediction

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_experiments.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_experiments", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


experiments = _load_script()


def test_load_experiment_specs_covers_eight_config_matrix() -> None:
    specs = experiments.load_experiment_specs(local_config=None)

    assert [spec.name for spec in specs] == [
        "01_fixed_dense",
        "02_headings_dense",
        "03_recursive_dense",
        "04_hybrid",
        "05_hybrid_rerank_strict",
        "06_hybrid_rerank_concise",
        "07_dense_rerank_strict",
        "08_fixed_hybrid",
    ]
    by_name = {spec.name: spec for spec in specs}
    assert by_name["01_fixed_dense"].cfg.chunking.strategy == "fixed"
    assert by_name["01_fixed_dense"].cfg.retrieval.mode == "dense"
    assert by_name["01_fixed_dense"].cfg.retrieval.rerank.enabled is False
    assert by_name["02_headings_dense"].cfg.chunking.strategy == "headings"
    assert by_name["03_recursive_dense"].cfg.chunking.strategy == "recursive"
    assert by_name["04_hybrid"].cfg.retrieval.mode == "hybrid"
    assert by_name["05_hybrid_rerank_strict"].cfg.retrieval.rerank.enabled is True
    assert by_name["05_hybrid_rerank_strict"].cfg.generation.prompt == "strict"
    assert by_name["06_hybrid_rerank_concise"].cfg.retrieval.mode == "hybrid"
    assert by_name["06_hybrid_rerank_concise"].cfg.retrieval.rerank.enabled is True
    assert by_name["06_hybrid_rerank_concise"].cfg.generation.prompt == "concise"
    assert by_name["07_dense_rerank_strict"].cfg.retrieval.mode == "dense"
    assert by_name["07_dense_rerank_strict"].cfg.retrieval.rerank.enabled is True
    assert by_name["08_fixed_hybrid"].cfg.chunking.strategy == "fixed"
    assert by_name["08_fixed_hybrid"].cfg.retrieval.mode == "hybrid"
    assert [spec.uses_best_chunking for spec in specs] == [
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]


def test_local_config_overrides_only_model_paths(tmp_path: Path) -> None:
    local = tmp_path / "local.yaml"
    local.write_text(
        "embedding:\n"
        "  model: E:/models/emb\n"
        "  device: cuda\n"
        "retrieval:\n"
        "  rerank:\n"
        "    enabled: true\n"
        "    model: E:/models/rerank\n",
        encoding="utf-8",
    )
    specs = experiments.load_experiment_specs(local_config=local)
    by_name = {spec.name: spec for spec in specs}

    for spec in specs:
        assert spec.cfg.embedding.model == "E:/models/emb"
        assert spec.cfg.embedding.device == "cuda"
        assert spec.cfg.retrieval.rerank.model == "E:/models/rerank"
    # enabled из local.yaml не должен включать реранкер в экспериментах без него.
    assert by_name["01_fixed_dense"].cfg.retrieval.rerank.enabled is False
    assert by_name["05_hybrid_rerank_strict"].cfg.retrieval.rerank.enabled is True


def test_explicit_cli_model_override_wins_over_local(tmp_path: Path) -> None:
    local = tmp_path / "local.yaml"
    local.write_text("embedding:\n  model: E:/models/emb\n", encoding="utf-8")
    specs = experiments.load_experiment_specs(
        local_config=local,
        embedding_model="E:/models/cli-emb",
        rerank_model="E:/models/cli-rerank",
    )
    assert specs[0].cfg.embedding.model == "E:/models/cli-emb"
    assert specs[0].cfg.retrieval.rerank.model == "E:/models/cli-rerank"


def _fake_run(
    spec: Any, cfg: Config, results_root: Path, scores: dict[str, float]
) -> EvaluationRun:
    recall5 = scores[spec.name]
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "run_id": spec.name,
        "config_name": spec.name,
        "dataset": {"total": 2, "evaluated": 2, "answerable": 1, "unanswerable": 1},
        "config": config_to_dict(cfg),
        "retrieval": {
            "recall@5": recall5,
            "recall@10": recall5 + 0.01,
            "mrr": recall5,
            "hit@5": recall5,
            "n_questions": 1,
        },
        "answers": {
            "refusal_accuracy": 0.9,
            "correctness": 1.5,
            "faithfulness": 0.9,
            "citation_ok": 0.9,
            "refusal_ok": 0.9,
        },
        "timings": {"total_seconds": 1.0, "seconds_per_question": 0.5},
    }
    predictions = tuple(
        Prediction(
            question_id=f"{spec.name}-q{i:02d}",
            question="Вопрос?",
            type="answerable",
            gold_sections=("s#gold",),
            gold_answer="эталон",
            gold_quote="цитата",
            retrieved=(),
            retrieved_sections=("s#other",),
            answer="ответ",
            found=True,
            sources=(),
            used_llm=True,
            judge={
                "correctness": 0,
                "faithfulness": 1,
                "citation_ok": 1,
                "refusal_ok": 1,
                "reason": "тест",
            },
        )
        for i in range(6)
    )
    return EvaluationRun(
        run_id=spec.name,
        config_name=spec.name,
        run_dir=results_root / spec.name,
        metrics=metrics,
        predictions=predictions,
    )


def test_run_experiments_chooses_best_chunking_and_writes_reports(tmp_path: Path) -> None:
    scores = {
        "01_fixed_dense": 0.40,
        "02_headings_dense": 0.50,
        "03_recursive_dense": 0.35,
        "04_hybrid": 0.55,
        "05_hybrid_rerank_strict": 0.62,
        "06_hybrid_rerank_concise": 0.60,
        "07_dense_rerank_strict": 0.58,
        "08_fixed_hybrid": 0.42,
    }
    applied_chunking: dict[str, str] = {}
    results_dir = tmp_path / "experiments"
    reference_dir = tmp_path / "reference"

    def fake_executor(
        spec: Any,
        cfg: Config,
        *,
        results_dir: Path,
        indexes_dir: Path,
        judge_cache_path: Path,
        limit: int | None,
    ) -> tuple[EvaluationRun, dict[str, Any]]:
        applied_chunking[spec.name] = cfg.chunking.strategy
        return _fake_run(spec, cfg, results_dir, scores), {
            "index_seconds": 0.01,
            "index_reused": True,
        }

    summary = experiments.run_experiments(
        configs_dir=ROOT / "configs" / "experiments",
        results_dir=results_dir,
        reference_dir=reference_dir,
        local_config=None,
        indexes_dir=tmp_path / "indexes",
        judge_cache_path=tmp_path / "judge.sqlite3",
        executor=fake_executor,
    )

    assert applied_chunking["01_fixed_dense"] == "fixed"
    assert applied_chunking["02_headings_dense"] == "headings"
    assert applied_chunking["03_recursive_dense"] == "recursive"
    for name in (
        "04_hybrid",
        "05_hybrid_rerank_strict",
        "06_hybrid_rerank_concise",
        "07_dense_rerank_strict",
    ):
        assert applied_chunking[name] == "headings"
    assert applied_chunking["08_fixed_hybrid"] == "fixed"

    assert summary["best_config"] == "05_hybrid_rerank_strict"
    assert summary["baseline_config"] == "02_headings_dense"
    assert summary["best_chunking"] == "headings"
    assert summary["relative_recall5_gain"] == 0.24
    assert summary["quality_targets"]["recall5_gain_ge_10pct"] is True
    assert summary["quality_targets"]["refusal_accuracy_ge_0_80"] is True
    # 6 ошибок лучшего конфига + 4 из следующих по матрице.
    assert len(summary["error_examples"]) == 10
    assert [item["config_name"] for item in summary["error_examples"][:6]] == [
        "05_hybrid_rerank_strict"
    ] * 6

    report = (results_dir / "report.md").read_text(encoding="utf-8")
    assert "Сводная таблица" in report
    assert "05_hybrid_rerank_strict" in report
    assert "+24.0%" in report
    assert "Проверка целевых критериев" in report
    assert report.count("### ") == 10
    # Нумерация примеров ошибок сквозная, без повторного «### 1.».
    assert report.count("### 1. ") == 1
    assert "### 10. " in report
    assert (reference_dir / "report.md").read_text(encoding="utf-8") == report
    written = json.loads((reference_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["total_configs"] == 8
    assert (results_dir / "summary.json").is_file()
    reference_metrics = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    assert reference_metrics["config_name"] == "05_hybrid_rerank_strict"


def test_run_experiments_rejects_invalid_limit(tmp_path: Path) -> None:
    with pytest.raises(experiments.EvaluationError):
        experiments.run_experiments(
            results_dir=tmp_path,
            reference_dir=None,
            local_config=None,
            limit=0,
        )
