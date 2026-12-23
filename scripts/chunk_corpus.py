#!/usr/bin/env python3
"""Выгрузка примера чанков корпуса в JSONL (этап M1.3).

Читает конфиг, парсит корпус и режет разделы выбранной стратегией чанкинга.
По умолчанию сохраняет детерминированную равномерную выборку из 100 чанков
(``--limit 0`` — все чанки) в ``data/processed/chunks/sample.jsonl``.

Пример:
    uv run python scripts/chunk_corpus.py --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from progit_assistant.chunking import (
    ChunkingError,
    count_tokens,
    get_chunker,
    write_chunks_jsonl,
)
from progit_assistant.config import ConfigError, load_config
from progit_assistant.ingest.asciidoc import parse_corpus
from progit_assistant.ingest.loader import LoadError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "chunks" / "sample.jsonl"
DEFAULT_LIMIT = 100
STRATEGIES = ("fixed", "headings", "recursive")


def evenly_spaced[T](items: Sequence[T], limit: int) -> list[T]:
    """Вернуть до ``limit`` элементов равномерно по списку, сохраняя порядок.

    ``limit <= 0`` или ``limit >= len(items)`` — вернуть все элементы.
    """
    total = len(items)
    if limit <= 0 or limit >= total:
        return list(items)
    if limit == 1:
        return [items[total // 2]]
    step = (total - 1) / (limit - 1)
    return [items[round(i * step)] for i in range(limit)]


def resolve_corpus_path(value: str, cwd: Path | None = None) -> Path:
    """Найти каталог корпуса из конфига: относительно cwd или корня проекта."""
    path = Path(value)
    if path.is_absolute():
        return path
    base = cwd if cwd is not None else Path.cwd()
    if (base / path).exists():
        return base / path
    return PROJECT_ROOT / path


def export_chunks(
    config_path: str | Path,
    output: str | Path,
    *,
    corpus_path: str | Path | None = None,
    strategy: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Нарезать корпус чанками и записать выборку в JSONL; вернуть статистику."""
    cfg = load_config(config_path)
    chosen = strategy or cfg.chunking.strategy
    chunker = get_chunker(chosen, size=cfg.chunking.size, overlap=cfg.chunking.overlap)

    corpus = Path(corpus_path) if corpus_path is not None else resolve_corpus_path(cfg.corpus.path)
    if not corpus.is_dir():
        raise LoadError(
            f"Каталог корпуса не найден: {corpus}. "
            "Скачайте корпус: uv run python scripts/fetch_corpus.py"
        )

    sections = parse_corpus(corpus)
    chunks = chunker.chunk(sections)
    selected = evenly_spaced(chunks, limit)
    written = write_chunks_jsonl(selected, output)

    sizes = [count_tokens(chunk.text) for chunk in selected]
    return {
        "strategy": chosen,
        "size": cfg.chunking.size,
        "overlap": cfg.chunking.overlap,
        "corpus": str(corpus),
        "output": str(output),
        "n_sections": len(sections),
        "n_chunks": len(chunks),
        "n_written": written,
        "min_tokens": min(sizes) if sizes else 0,
        "avg_tokens": round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
        "max_tokens": max(sizes) if sizes else 0,
    }


def format_summary(stats: dict[str, Any]) -> str:
    """Текстовая сводка для stdout."""
    return "\n".join(
        [
            f"Чанкинг: {stats['strategy']} (size={stats['size']}, overlap={stats['overlap']})",
            f"Разделов: {stats['n_sections']}, чанков: {stats['n_chunks']}, "
            f"записано: {stats['n_written']}",
            f"Токенов в выборке: мин {stats['min_tokens']}, "
            f"среднее {stats['avg_tokens']}, макс {stats['max_tokens']}",
            f"Файл: {stats['output']}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Выгрузить пример чанков корпуса progit2-ru в JSONL."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"путь к YAML-конфигу (по умолчанию {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="каталог корпуса (по умолчанию из corpus.path конфига)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"файл JSONL (по умолчанию {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default=None,
        help="стратегия чанкинга (по умолчанию из chunking.strategy конфига)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"сколько чанков записать; 0 — все (по умолчанию {DEFAULT_LIMIT})",
    )
    args = parser.parse_args(argv)

    try:
        stats = export_chunks(
            args.config,
            args.output,
            corpus_path=args.corpus,
            strategy=args.strategy,
            limit=args.limit,
        )
    except (ConfigError, ChunkingError, LoadError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(format_summary(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
