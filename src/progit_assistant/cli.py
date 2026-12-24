"""CLI ProGit Assistant: `rag index|ask|eval|compare`."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

from progit_assistant import __version__
from progit_assistant.chunking import ChunkingError
from progit_assistant.config import Config, ConfigError, load_config
from progit_assistant.evaluation import (
    DEFAULT_RESULTS_DIR,
    EvaluationError,
    EvaluationRun,
    JudgeCache,
    error_examples,
    metrics_summary,
    render_comparison_report,
    run_evaluation,
)
from progit_assistant.generation import (
    AnswerError,
    OllamaClient,
    OllamaError,
    OllamaUnavailableError,
    answer_question,
)
from progit_assistant.generation.answer import AnswerResult
from progit_assistant.indexing import (
    DEFAULT_INDEXES_DIR,
    BM25Error,
    EmbeddingError,
    FaissError,
    StoreError,
    build_index,
    load_index_for_config,
)
from progit_assistant.ingest.loader import LoadError
from progit_assistant.retrieval import RetrievalError, build_retriever

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_CONFIG_ERROR = 1
EXIT_OLLAMA_UNAVAILABLE = 2


def _sanitize_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-")
    return cleaned or "config"


def _new_run_id(results_dir: str | Path, base: str) -> str:
    root = Path(results_dir)
    candidate = base
    suffix = 2
    while (root / candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _judge_cache_path() -> Path:
    return Path(DEFAULT_INDEXES_DIR).parent / "cache" / "judge.sqlite3"


def build_parser() -> argparse.ArgumentParser:
    """Собрать парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="rag",
        description="ProGit Assistant: поиск ответов по русскому переводу книги Pro Git.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    index_p = sub.add_parser("index", help="построить/обновить индекс")
    index_p.add_argument("--config", required=True, help="путь к YAML-конфигу")

    ask_p = sub.add_parser("ask", help="задать один вопрос")
    ask_p.add_argument("--config", required=True, help="путь к YAML-конфигу")
    ask_p.add_argument("--question", required=True, help="текст вопроса")

    eval_p = sub.add_parser("eval", help="прогнать eval-датасет")
    eval_p.add_argument("--config", required=True, help="путь к YAML-конфигу")
    eval_p.add_argument("--limit", type=int, default=None, help="ограничить число вопросов")
    eval_p.add_argument("--run-id", default=None, help="имя каталога в results/")

    compare_p = sub.add_parser("compare", help="сравнить несколько конфигураций")
    compare_p.add_argument("--configs", nargs="+", required=True, help="пути к YAML-конфигам")
    compare_p.add_argument("--limit", type=int, default=None, help="ограничить число вопросов")

    return parser


def _run_index(cfg: Config) -> int:
    """Построить индекс по конфигу или взять готовый из кэша."""
    try:
        result = build_index(cfg, indexes_dir=DEFAULT_INDEXES_DIR)
    except (ChunkingError, EmbeddingError, FaissError, BM25Error, LoadError, StoreError) as exc:
        logger.error("Ошибка индексации: %s", exc)
        return EXIT_CONFIG_ERROR

    embedding = result.manifest.get("embedding", {})
    model = embedding.get("model", "?") if isinstance(embedding, dict) else "?"
    device = embedding.get("device", "?") if isinstance(embedding, dict) else "?"
    status = "готовый индекс из кэша" if result.reused else "индекс построен"
    print(f"Индекс: {status}")
    print(f"  каталог: {result.directory}")
    print(f"  ключ: {result.key}")
    print(
        f"  разделов: {result.n_sections}, чанков: {result.n_chunks}, "
        f"размерность: {result.dimension}"
    )
    print(f"  модель: {model} (device: {device})")
    return EXIT_OK


def _format_snippet(text: str, limit: int = 240) -> str:
    """Сжать пробелы и обрезать длинный фрагмент для вывода в CLI."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "…"


def _print_answer(result: AnswerResult) -> None:
    """Напечатать ответ и пронумерованные источники в stdout."""
    print(result.answer)
    print()
    if not result.sources:
        print("Источники: нет")
        return
    print("Источники:")
    for source in result.sources:
        print(
            f"  [{source.number}] {source.section_id} — {source.source_file} "
            f"(score={source.score:.4f})"
        )
        print(f"      {_format_snippet(source.text)}")


def _run_ask(cfg: Config, question: str) -> int:
    """Ответить на вопрос по индексу через Ollama и напечатать источники."""
    if not question.strip():
        logger.error("Ошибка генерации ответа: вопрос не может быть пустым")
        return EXIT_CONFIG_ERROR

    try:
        loaded = load_index_for_config(cfg, indexes_dir=DEFAULT_INDEXES_DIR)
        retriever = build_retriever(loaded, cfg)
    except (StoreError, FaissError, BM25Error, EmbeddingError, RetrievalError) as exc:
        logger.error("Ошибка подготовки поиска: %s", exc)
        return EXIT_CONFIG_ERROR

    client = OllamaClient(cfg.generation.base_url)
    try:
        result = answer_question(question, retriever, client, cfg)
    except OllamaUnavailableError as exc:
        logger.error("Ollama недоступен: %s", exc)
        return EXIT_OLLAMA_UNAVAILABLE
    except (OllamaError, AnswerError, RetrievalError) as exc:
        logger.error("Ошибка генерации ответа: %s", exc)
        return EXIT_CONFIG_ERROR

    _print_answer(result)
    return EXIT_OK


def _execute_eval(
    cfg: Config,
    *,
    config_path: str | Path,
    run_id: str,
    limit: int | None,
    results_dir: str | Path,
) -> EvaluationRun:
    """Подготовить индекс/ретривер/Ollama и выполнить один eval-прогон."""
    loaded = load_index_for_config(cfg, indexes_dir=DEFAULT_INDEXES_DIR)
    retriever = build_retriever(loaded, cfg)
    client = OllamaClient(cfg.generation.base_url)
    with JudgeCache(_judge_cache_path()) as cache:
        return run_evaluation(
            cfg,
            retriever=retriever,
            client=client,
            run_id=run_id,
            config_name=Path(config_path).stem,
            results_dir=results_dir,
            limit=limit,
            judge_cache=cache,
            index_manifest=loaded.manifest,
        )


def _print_eval_summary(run: EvaluationRun) -> None:
    retrieval = run.metrics.get("retrieval", {})
    answers = run.metrics.get("answers", {})
    print(f"Eval завершён: {run.config_name}")
    print(f"  каталог: {run.run_dir}")
    print(
        f"  Recall@5: {float(retrieval.get('recall@5', 0.0)):.3f}, "
        f"MRR: {float(retrieval.get('mrr', 0.0)):.3f}"
    )
    print(
        f"  refusal accuracy: {float(answers.get('refusal_accuracy', 0.0)):.3f}, "
        f"correctness: {float(answers.get('correctness', 0.0)):.3f}, "
        f"faithfulness: {float(answers.get('faithfulness', 0.0)):.3f}"
    )


def _run_eval(
    cfg: Config,
    *,
    config_path: str | Path,
    limit: int | None,
    run_id: str | None = None,
) -> int:
    """Прогнать eval-датасет для одного конфига и напечатать сводку."""
    slug = _sanitize_slug(Path(config_path).stem)
    base_run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    chosen_run_id = _new_run_id(DEFAULT_RESULTS_DIR, base_run_id)
    try:
        run = _execute_eval(
            cfg,
            config_path=config_path,
            run_id=chosen_run_id,
            limit=limit,
            results_dir=DEFAULT_RESULTS_DIR,
        )
    except OllamaUnavailableError as exc:
        logger.error("Ollama недоступен: %s", exc)
        return EXIT_OLLAMA_UNAVAILABLE
    except (
        StoreError,
        FaissError,
        BM25Error,
        EmbeddingError,
        RetrievalError,
        OllamaError,
        AnswerError,
        EvaluationError,
    ) as exc:
        logger.error("Ошибка eval: %s", exc)
        return EXIT_CONFIG_ERROR

    _print_eval_summary(run)
    return EXIT_OK


def _run_compare(config_paths: list[str], limit: int | None) -> int:
    """Прогнать eval для набора конфигов и вывести сводную таблицу."""
    loaded: list[tuple[Path, Config]] = []
    for raw_path in config_paths:
        path = Path(raw_path)
        try:
            loaded.append((path, load_config(path)))
        except ConfigError as exc:
            logger.error("Ошибка конфигурации: %s", exc)
            return EXIT_CONFIG_ERROR

    results_root = Path(DEFAULT_RESULTS_DIR)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    runs: list[EvaluationRun] = []
    for index, (path, cfg) in enumerate(loaded, start=1):
        slug = _sanitize_slug(path.stem)
        run_id = _new_run_id(results_root, f"{timestamp}-{index:02d}-{slug}")
        try:
            run = _execute_eval(
                cfg,
                config_path=path,
                run_id=run_id,
                limit=limit,
                results_dir=results_root,
            )
        except OllamaUnavailableError as exc:
            logger.error("Ollama недоступен: %s", exc)
            return EXIT_OLLAMA_UNAVAILABLE
        except (
            StoreError,
            FaissError,
            BM25Error,
            EmbeddingError,
            RetrievalError,
            OllamaError,
            AnswerError,
            EvaluationError,
        ) as exc:
            logger.error("Ошибка eval для %s: %s", path, exc)
            return EXIT_CONFIG_ERROR
        runs.append(run)
        _print_eval_summary(run)

    rows = [metrics_summary(run.metrics) for run in runs]
    print()
    print("Конфиг | Recall@5 | MRR | Refusal acc | Correctness | Faithfulness | Citation OK")
    for row in rows:
        print(
            f"{row['config_name']} | {row['recall@5']:.3f} | {row['mrr']:.3f} | "
            f"{row['refusal_accuracy']:.3f} | {row['correctness']:.3f} | "
            f"{row['faithfulness']:.3f} | {row['citation_ok']:.3f}"
        )

    best_run = max(
        runs,
        key=lambda run: (
            float(run.metrics.get("retrieval", {}).get("recall@5", 0.0)),
            float(run.metrics.get("retrieval", {}).get("mrr", 0.0)),
        ),
    )
    examples = [
        (best_run.config_name, prediction, reasons)
        for prediction, reasons in error_examples(best_run.predictions, limit=10)
    ]
    compare_dir = results_root / f"{timestamp}-compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    combined_report = render_comparison_report(
        [run.metrics for run in runs],
        examples=examples,
        title="Сравнение конфигураций ProGit Assistant",
    )
    (compare_dir / "comparison.md").write_text(combined_report, encoding="utf-8")
    (compare_dir / "comparison.json").write_text(
        json.dumps(
            {
                "comparison_run_id": compare_dir.name,
                "runs": [
                    {
                        "metrics": run.metrics,
                        "path": str(run.run_dir),
                    }
                    for run in runs
                ],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nСводный отчёт: {compare_dir / 'comparison.md'}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Точка входа консольной команды `rag`."""
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK

    if args.command == "compare":
        return _run_compare(args.configs, args.limit)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        logger.error("Ошибка конфигурации: %s", exc)
        return EXIT_CONFIG_ERROR

    if args.command == "index":
        return _run_index(cfg)
    if args.command == "ask":
        return _run_ask(cfg, args.question)
    if args.command == "eval":
        return _run_eval(
            cfg,
            config_path=args.config,
            limit=args.limit,
            run_id=args.run_id,
        )

    logger.error("Неизвестная команда: %r", args.command)
    return EXIT_CONFIG_ERROR


if __name__ == "__main__":
    sys.exit(main())
