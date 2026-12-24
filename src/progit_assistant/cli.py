"""CLI ProGit Assistant: `rag index|ask|eval|compare`."""

from __future__ import annotations

import argparse
import logging
import sys

from progit_assistant import __version__
from progit_assistant.chunking import ChunkingError
from progit_assistant.config import Config, ConfigError, load_config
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

    compare_p = sub.add_parser("compare", help="сравнить несколько конфигураций")
    compare_p.add_argument("--configs", nargs="+", required=True, help="пути к YAML-конфигам")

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
        try:
            for path in args.configs:
                load_config(path)
        except ConfigError as exc:
            logger.error("Ошибка конфигурации: %s", exc)
            return EXIT_CONFIG_ERROR
        logger.warning(
            "Команда 'compare' ещё не реализована (этапы M4–M5): доступны `rag index` и `rag ask`."
        )
        return EXIT_CONFIG_ERROR

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        logger.error("Ошибка конфигурации: %s", exc)
        return EXIT_CONFIG_ERROR

    if args.command == "index":
        return _run_index(cfg)
    if args.command == "ask":
        return _run_ask(cfg, args.question)

    logger.warning(
        "Команда %r ещё не реализована (этапы M4–M5): доступны `rag index` и `rag ask`.",
        args.command,
    )
    return EXIT_CONFIG_ERROR


if __name__ == "__main__":
    sys.exit(main())
