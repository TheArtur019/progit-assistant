"""Стратегия ``recursive``: заголовки → абзацы → предложения → токены."""

from __future__ import annotations

from collections.abc import Sequence

from progit_assistant.chunking.base import (
    Chunk,
    Chunker,
    build_section_chunks,
    split_text_recursive,
)
from progit_assistant.ingest.asciidoc import Section


class RecursiveChunker(Chunker):
    """Рекурсивно резать раздел с приоритетом границ абзацев и предложений."""

    def chunk(self, sections: Sequence[Section]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in sections:
            body = section.text.strip()
            if not body:
                continue
            parts = split_text_recursive(body, self.size, self.overlap)
            chunks.extend(build_section_chunks(section, parts))
        return chunks
