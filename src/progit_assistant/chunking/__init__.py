"""Чанкинг корпуса: три стратегии и фабрика чанкеров (этап M1.3)."""

from __future__ import annotations

from collections.abc import Sequence

from progit_assistant.chunking.base import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    Chunker,
    ChunkingError,
    build_section_chunks,
    count_tokens,
    make_chunk_id,
    section_metadata,
    split_text_fixed,
    split_text_recursive,
    write_chunks_jsonl,
)
from progit_assistant.chunking.fixed import FixedChunker
from progit_assistant.chunking.headings import HeadingsChunker
from progit_assistant.chunking.recursive import RecursiveChunker
from progit_assistant.ingest.asciidoc import Section

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "Chunk",
    "Chunker",
    "ChunkingError",
    "FixedChunker",
    "HeadingsChunker",
    "RecursiveChunker",
    "build_section_chunks",
    "chunk_sections",
    "count_tokens",
    "get_chunker",
    "make_chunk_id",
    "section_metadata",
    "split_text_fixed",
    "split_text_recursive",
    "write_chunks_jsonl",
]


def get_chunker(
    strategy: str,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Chunker:
    """Создать чанкер по имени стратегии из конфига."""
    if strategy == "fixed":
        return FixedChunker(size=size, overlap=overlap)
    if strategy == "headings":
        return HeadingsChunker(size=size, overlap=overlap)
    if strategy == "recursive":
        return RecursiveChunker(size=size, overlap=overlap)
    raise ChunkingError(
        f"chunking.strategy: неизвестная стратегия {strategy!r} "
        "(ожидается 'fixed', 'headings' или 'recursive')"
    )


def chunk_sections(
    sections: Sequence[Section],
    strategy: str = "headings",
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Удобная обёртка: выбрать стратегию и нарезать переданные разделы."""
    return get_chunker(strategy, size=size, overlap=overlap).chunk(sections)
