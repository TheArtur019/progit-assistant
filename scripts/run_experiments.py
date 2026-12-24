#!/usr/bin/env python3
"""Прогон 8 экспериментов из spec.md §6 и сборка сводного отчёта (этап M5).

Скрипт проходит матрицу экспериментов по порядку файлов в ``configs/experiments``:

1–3. fixed / headings / recursive + dense + strict — выбираем лучший чанкинг
     по Recall@5 и MRR;
4–7. гибрид/реранкер/промпт на лучшем чанкинге (подставляется автоматически);
8.   fixed + hybrid + strict.

Для каждого конфига строится (или переиспользуется из кэша) индекс, выполняются
retrieval-метрики, генерация и LLM-judge с temperature=0. Результаты пишутся в
``results/experiments/<имя конфига>/``, сводный отчёт — в ``results/experiments/report.md``
и (по умолчанию) в ``results/reference/report.md``.

Пример:
    .venv\\Scripts\\python.exe scripts/run_experiments.py --limit 10
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:  # запуск без установленного пакета
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from progit_assistant.chunking import ChunkingError  # noqa: E402
from progit_assistant.config import (  # noqa: E402
    Config,
    ConfigError,
    config_from_dict,
    validate_config,
)
from progit_assistant.evaluation import (  # noqa: E402
    EvaluationError,
    EvaluationRun,
    JudgeCache,
    error_examples,
    render_comparison_report,
    run_evaluation,
)
from progit_assistant.generation import (  # noqa: E402
    OllamaClient,
    OllamaError,
    OllamaUnavailableError,
)
from progit_assistant.indexing import (  # noqa: E402
    DEFAULT_INDEXES_DIR,
    BM25Error,
    EmbeddingError,
    FaissError,
    StoreError,
    build_index,
    load_index_for_config,
)
from progit_assistant.ingest.loader import LoadError  # noqa: E402
from progit_assistant.retrieval import RetrievalError, build_retriever  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs" / "experiments"
DEFAULT_EXPERIMENTS_RESULTS_DIR = PROJECT_ROOT / "results" / "experiments"
DEFAULT_REFERENCE_DIR = PROJECT_ROOT / "results" / "reference"
DEFAULT_LOCAL_CONFIG = PROJECT_ROOT / "configs" / "local.yaml"
DEFAULT_JUDGE_CACHE = PROJECT_ROOT / "artifacts" / "cache" / "judge.sqlite3"

# Позиции конфигов 4–7 (0-based) в матрице spec.md §6: «лучший из 1–3».
BEST_CHUNKING_POSITIONS = (3, 4, 5, 6)


@dataclass(frozen=True)
class ExperimentSpec:
    """Описание одного эксперимента: имя (stem файла), путь и конфиг."""

    name: str
    path: Path
    cfg: Config
    uses_best_chunking: bool = False


def _ensure_section(raw: dict[str, Any], section: str, source: Path) -> dict[str, Any]:
    value = raw.get(section)
    if value is None:
        value = {}
        raw[section] = value
    if not isinstance(value, dict):
        raise ConfigError(f"{source}: секция {section!r} должна быть словарём")
    return value


def load_local_model_paths(path: str | Path | None) -> dict[str, str]:
    """Прочитать из ``configs/local.yaml`` только пути/устройство моделей.

    Флаги вроде ``retrieval.rerank.enabled`` из локального файла намеренно
    игнорируются: они задаются экспериментом, локально подменяются лишь
    расположения скачанных моделей.
    """
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.is_file():
        return {}
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Некорректный YAML в {config_path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path}: корень должен быть словарём")

    overrides: dict[str, str] = {}
    embedding = raw.get("embedding")
    if isinstance(embedding, dict):
        if isinstance(embedding.get("model"), str) and embedding["model"].strip():
            overrides["embedding_model"] = embedding["model"].strip()
        if isinstance(embedding.get("device"), str) and embedding["device"].strip():
            overrides["embedding_device"] = embedding["device"].strip()
    retrieval = raw.get("retrieval")
    if isinstance(retrieval, dict):
        rerank = retrieval.get("rerank")
        if isinstance(rerank, dict):
            model = rerank.get("model")
            if isinstance(model, str) and model.strip():
                overrides["rerank_model"] = model.strip()
    return overrides


def _apply_model_overrides(
    raw: dict[str, Any],
    *,
    source: Path,
    embedding_model: str | None = None,
    embedding_device: str | None = None,
    rerank_model: str | None = None,
) -> None:
    if embedding_model is not None:
        _ensure_section(raw, "embedding", source)["model"] = embedding_model
    if embedding_device is not None:
        _ensure_section(raw, "embedding", source)["device"] = embedding_device
    if rerank_model is not None:
        retrieval = _ensure_section(raw, "retrieval", source)
        rerank_value = retrieval.get("rerank")
        if rerank_value is None:
            rerank_value = {}
            retrieval["rerank"] = rerank_value
        if not isinstance(rerank_value, dict):
            raise ConfigError(f"{source}: секция retrieval.rerank должна быть словарём")
        rerank_value["model"] = rerank_model


def load_experiment_specs(
    configs_dir: str | Path = DEFAULT_CONFIGS_DIR,
    *,
    local_config: str | Path | None = DEFAULT_LOCAL_CONFIG,
    embedding_model: str | None = None,
    rerank_model: str | None = None,
) -> list[ExperimentSpec]:
    """Загрузить YAML-конфиги экспериментов и применить локальные пути моделей."""
    root = Path(configs_dir)
    if not root.is_dir():
        raise ConfigError(f"Каталог экспериментов не найден: {root}")
    files = sorted(path for path in root.glob("*.yaml") if path.is_file())
    if not files:
        raise ConfigError(f"В каталоге {root} нет YAML-конфигов экспериментов")

    local = load_local_model_paths(local_config)
    local_embedding = local.get("embedding_model")
    local_device = local.get("embedding_device")
    local_rerank = local.get("rerank_model")

    specs: list[ExperimentSpec] = []
    for position, path in enumerate(files):
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Некорректный YAML в {path}: {exc}") from exc
        raw = {} if loaded is None else loaded
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: корень конфигурации должен быть словарём")
        raw = copy.deepcopy(raw)
        # Приоритет: дефолты конфига < локальные пути моделей < явные флаги CLI.
        _apply_model_overrides(
            raw,
            source=path,
            embedding_model=embedding_model or local_embedding,
            embedding_device=local_device if embedding_model is None else None,
            rerank_model=rerank_model or local_rerank,
        )
        cfg = config_from_dict(raw)
        specs.append(
            ExperimentSpec(
                name=path.stem,
                path=path,
                cfg=cfg,
                uses_best_chunking=position in BEST_CHUNKING_POSITIONS,
            )
        )
    return specs


def apply_chunking_strategy(cfg: Config, strategy: str) -> Config:
    """Вернуть копию конфига с подставленной стратегией чанкинга."""
    updated = copy.deepcopy(cfg)
    updated.chunking.strategy = strategy
    validate_config(updated)
    return updated


def select_best_dense_run(runs: Sequence[EvaluationRun]) -> EvaluationRun:
    """Выбрать лучший dense-прогон для определения чанкинга/бейзлайна.

    Критерии по убыванию: Recall@5, MRR, Recall@10; при равенстве побеждает
    более ранний конфиг (стабильный порядок матрицы).
    """

    def key(pair: tuple[int, EvaluationRun]) -> tuple[float, float, float, int]:
        index, run = pair
        retrieval = run.metrics.get("retrieval", {})
        return (
            float(retrieval.get("recall@5", 0.0)),
            float(retrieval.get("mrr", 0.0)),
            float(retrieval.get("recall@10", 0.0)),
            -index,
        )

    if not runs:
        raise EvaluationError("select_best_dense_run: нет прогонов")
    candidates = list(runs[:3]) if len(runs) >= 3 else list(runs)
    best_index, best_run = max(enumerate(candidates), key=key)
    logger.info(
        "Лучший dense-чанкинг: %s (%s, Recall@5=%.3f, MRR=%.3f)",
        best_run.metrics.get("config", {}).get("chunking", {}).get("strategy", "?"),
        best_run.config_name,
        key((best_index, best_run))[0],
        key((best_index, best_run))[1],
    )
    return best_run


def select_best_run(runs: Sequence[EvaluationRun]) -> EvaluationRun:
    """Выбрать лучший конфиг по Recall@5, MRR, correctness и refusal accuracy."""

    def key(pair: tuple[int, EvaluationRun]) -> tuple[float, float, float, float, int]:
        index, run = pair
        retrieval = run.metrics.get("retrieval", {})
        answers = run.metrics.get("answers", {})
        return (
            float(retrieval.get("recall@5", 0.0)),
            float(retrieval.get("mrr", 0.0)),
            float(answers.get("correctness", 0.0)),
            float(answers.get("refusal_accuracy", 0.0)),
            -index,
        )

    if not runs:
        raise EvaluationError("select_best_run: нет прогонов")
    _, best_run = max(enumerate(runs), key=key)
    return best_run


def collect_error_examples(
    runs: Sequence[EvaluationRun],
    *,
    best_name: str | None = None,
    limit: int = 10,
) -> list[tuple[str, Any, list[str]]]:
    """Собрать до ``limit`` (по умолчанию 10) примеров ошибок.

    Сначала берутся ошибки лучшего конфига; если их меньше ``limit``, список
    дополняется ошибками остальных конфигов в порядке матрицы.
    """
    ordered = list(runs)
    if best_name is not None:
        ordered.sort(key=lambda run: 0 if run.config_name == best_name else 1)
    examples: list[tuple[str, Any, list[str]]] = []
    seen: set[tuple[str, str]] = set()
    for run in ordered:
        for prediction, reasons in error_examples(run.predictions, limit=limit):
            key = (run.config_name, prediction.question_id)
            if key in seen:
                continue
            seen.add(key)
            examples.append((run.config_name, prediction, reasons))
            if len(examples) >= limit:
                return examples
    return examples


Executor = Callable[..., tuple[EvaluationRun, dict[str, Any]]]


def execute_experiment(
    spec: ExperimentSpec,
    cfg: Config,
    *,
    results_dir: Path,
    indexes_dir: Path,
    judge_cache_path: Path,
    limit: int | None,
) -> tuple[EvaluationRun, dict[str, Any]]:
    """Построить/взять индекс и выполнить eval одного конфига."""
    index_started = time.perf_counter()
    build_result = build_index(cfg, indexes_dir=indexes_dir)
    index_seconds = time.perf_counter() - index_started
    logger.info(
        "Индекс %s: %s (%.1f с, чанков=%d)",
        spec.name,
        "из кэша" if build_result.reused else "построен",
        index_seconds,
        build_result.n_chunks,
    )
    loaded = load_index_for_config(cfg, indexes_dir=indexes_dir)
    retriever = build_retriever(loaded, cfg)
    client = OllamaClient(cfg.generation.base_url)
    with JudgeCache(judge_cache_path) as cache:
        run = run_evaluation(
            cfg,
            retriever=retriever,
            client=client,
            run_id=spec.name,
            config_name=spec.name,
            results_dir=results_dir,
            limit=limit,
            judge_cache=cache,
            index_manifest=loaded.manifest,
        )
    return run, {
        "index_seconds": round(index_seconds, 3),
        "index_reused": bool(build_result.reused),
        "index_key": build_result.key,
        "n_chunks": int(build_result.n_chunks),
    }


def _relative_gain(best: Mapping[str, Any], baseline: Mapping[str, Any]) -> float | None:
    best_value = float(best.get("retrieval", {}).get("recall@5", 0.0))
    base_value = float(baseline.get("retrieval", {}).get("recall@5", 0.0))
    if base_value <= 0:
        return None
    return (best_value - base_value) / base_value


def run_experiments(
    *,
    configs_dir: str | Path = DEFAULT_CONFIGS_DIR,
    results_dir: str | Path = DEFAULT_EXPERIMENTS_RESULTS_DIR,
    reference_dir: str | Path | None = DEFAULT_REFERENCE_DIR,
    local_config: str | Path | None = DEFAULT_LOCAL_CONFIG,
    indexes_dir: str | Path = DEFAULT_INDEXES_DIR,
    judge_cache_path: str | Path = DEFAULT_JUDGE_CACHE,
    limit: int | None = None,
    embedding_model: str | None = None,
    rerank_model: str | None = None,
    executor: Executor = execute_experiment,
) -> dict[str, Any]:
    """Выполнить матрицу из 8 экспериментов и записать сводный отчёт."""
    if isinstance(limit, bool) or (
        limit is not None and (not isinstance(limit, int) or limit <= 0)
    ):
        raise EvaluationError("limit: ожидается целое число > 0 или None")

    specs = load_experiment_specs(
        configs_dir,
        local_config=local_config,
        embedding_model=embedding_model,
        rerank_model=rerank_model,
    )
    results_root = Path(results_dir)
    indexes_root = Path(indexes_dir)
    cache_path = Path(judge_cache_path)

    runs: list[EvaluationRun] = []
    run_timings: dict[str, dict[str, Any]] = {}
    best_chunking: str | None = None

    for spec in specs:
        if spec.uses_best_chunking and best_chunking is None:
            winner = select_best_dense_run(runs)
            best_chunking = str(
                winner.metrics.get("config", {}).get("chunking", {}).get("strategy", "headings")
            )
            logger.info("Для экспериментов 4–7 выбран чанкинг: %s", best_chunking)

        cfg = spec.cfg
        if spec.uses_best_chunking:
            assert best_chunking is not None
            cfg = apply_chunking_strategy(cfg, best_chunking)

        started = time.perf_counter()
        run, timings = executor(
            spec,
            cfg,
            results_dir=results_root,
            indexes_dir=indexes_root,
            judge_cache_path=cache_path,
            limit=limit,
        )
        elapsed = time.perf_counter() - started
        timings = {**timings, "wall_seconds": round(elapsed, 3)}
        runs.append(run)
        run_timings[spec.name] = timings
        retrieval = run.metrics.get("retrieval", {})
        answers = run.metrics.get("answers", {})
        logger.info(
            "Готово %s: Recall@5=%.3f, MRR=%.3f, refusal_acc=%.3f, correctness=%.3f (%.1f с)",
            spec.name,
            float(retrieval.get("recall@5", 0.0)),
            float(retrieval.get("mrr", 0.0)),
            float(answers.get("refusal_accuracy", 0.0)),
            float(answers.get("correctness", 0.0)),
            elapsed,
        )

    if best_chunking is None:
        best_chunking = str(
            select_best_dense_run(runs)
            .metrics.get("config", {})
            .get("chunking", {})
            .get("strategy", "headings")
        )
        logger.info("Лучший чанкинг по итогам dense-прогонов: %s", best_chunking)

    baseline_run = select_best_dense_run(runs)
    best_run = select_best_run(runs)
    examples = collect_error_examples(runs, best_name=best_run.config_name, limit=10)
    report = render_comparison_report(
        [run.metrics for run in runs],
        baseline_name=baseline_run.config_name,
        examples=examples,
        title="Сравнение 8 конфигураций ProGit Assistant (spec.md §6)",
    )

    gain = _relative_gain(best_run.metrics, baseline_run.metrics)
    best_answers = best_run.metrics.get("answers", {})
    summary: dict[str, Any] = {
        "tool": "run_experiments",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_configs": len(runs),
        "best_config": best_run.config_name,
        "baseline_config": baseline_run.config_name,
        "best_chunking": best_chunking,
        "relative_recall5_gain": round(gain, 6) if gain is not None else None,
        "quality_targets": {
            "recall5_gain_ge_10pct": gain is not None and gain >= 0.10,
            "refusal_accuracy_ge_0_80": float(best_answers.get("refusal_accuracy", 0.0)) >= 0.80,
        },
        "dataset": best_run.metrics.get("dataset", {}),
        "timings": run_timings,
        "runs": [
            {
                "config_name": run.config_name,
                "run_id": run.run_id,
                "run_dir": str(run.run_dir),
                "metrics": run.metrics,
            }
            for run in runs
        ],
        "error_examples": [
            {"config_name": name, "question_id": prediction.question_id, "reasons": reasons}
            for name, prediction, reasons in examples
        ],
    }

    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "report.md").write_text(report, encoding="utf-8")
    (results_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if reference_dir is not None:
        reference_root = Path(reference_dir)
        reference_root.mkdir(parents=True, exist_ok=True)
        (reference_root / "report.md").write_text(report, encoding="utf-8")
        (reference_root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (reference_root / "metrics.json").write_text(
            json.dumps(best_run.metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Прогнать 8 экспериментов spec.md §6 и собрать сводный отчёт."
    )
    parser.add_argument(
        "--configs-dir",
        default=str(DEFAULT_CONFIGS_DIR),
        help="каталог YAML-конфигов экспериментов (по умолчанию configs/experiments)",
    )
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_EXPERIMENTS_RESULTS_DIR),
        help="каталог прогонов и сводного отчёта (по умолчанию results/experiments)",
    )
    parser.add_argument(
        "--reference-dir",
        default=str(DEFAULT_REFERENCE_DIR),
        help="каталог эталонного отчёта (по умолчанию results/reference)",
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="не копировать сводный отчёт в results/reference",
    )
    parser.add_argument(
        "--local-config",
        default=str(DEFAULT_LOCAL_CONFIG),
        help="локальные пути моделей (по умолчанию configs/local.yaml, если существует)",
    )
    parser.add_argument(
        "--no-local",
        action="store_true",
        help="не читать локальные пути моделей",
    )
    parser.add_argument(
        "--indexes-dir",
        default=str(DEFAULT_INDEXES_DIR),
        help="каталог индексов (по умолчанию artifacts/indexes)",
    )
    parser.add_argument(
        "--judge-cache",
        default=str(DEFAULT_JUDGE_CACHE),
        help="SQLite-кэш ответов judge (по умолчанию artifacts/cache/judge.sqlite3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="ограничить число вопросов на конфиг (для быстрой проверки)",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="переопределить embedding.model (например, локальный путь)",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="переопределить retrieval.rerank.model (например, локальный путь)",
    )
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
        summary = run_experiments(
            configs_dir=args.configs_dir,
            results_dir=args.results_dir,
            reference_dir=None if args.no_reference else args.reference_dir,
            local_config=None if args.no_local else args.local_config,
            indexes_dir=args.indexes_dir,
            judge_cache_path=args.judge_cache,
            limit=args.limit,
            embedding_model=args.embedding_model,
            rerank_model=args.rerank_model,
        )
    except OllamaUnavailableError as exc:
        logger.error("Ollama недоступен: %s", exc)
        return 2
    except (
        ConfigError,
        EvaluationError,
        StoreError,
        FaissError,
        BM25Error,
        EmbeddingError,
        RetrievalError,
        OllamaError,
        ChunkingError,
        LoadError,
        OSError,
    ) as exc:
        logger.error("Ошибка экспериментов: %s", exc)
        return 1

    print("Эксперименты завершены")
    print(f"  лучший конфиг: {summary['best_config']}")
    print(f"  лучший чанкинг (из 1–3): {summary['best_chunking']}")
    print(f"  dense-бейзлайн: {summary['baseline_config']}")
    gain = summary.get("relative_recall5_gain")
    print(f"  прирост Recall@5: {f'{gain * 100:+.1f}%' if gain is not None else 'н/д'}")
    if args.no_reference:
        print(f"  сводный отчёт: {Path(args.results_dir) / 'report.md'}")
    else:
        print(f"  эталонный отчёт: {Path(args.reference_dir) / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
