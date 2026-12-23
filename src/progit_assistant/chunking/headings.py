"""Стратегия ``headings``: один чанк = один раздел, длинные режутся рекурсивно."""

from __future__ import annotations

from collections.abc import Sequence

from progit_assistant.chunking.base import (
    Chunk,
    Chunker,
    build_section_chunks,
    count_tokens,
    split_text_recursive,
)
from progit_assistant.ingest.asciidoc import Section


class HeadingsChunker(Chunker):
    """Сохранять раздел целиком, если он укладывается в лимит токенов."""

    def chunk(self, sections: Sequence[Section]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in sections:
            body = section.text.strip()
            if not body:
                continue
            if count_tokens(body) <= self.size:
                parts = [body]
            else:
                parts = split_text_recursive(body, self.size, self.overlap)
            chunks.extend(build_section_chunks(section, parts))
        return chunks
