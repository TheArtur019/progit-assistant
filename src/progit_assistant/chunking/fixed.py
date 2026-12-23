"""Стратегия ``fixed``: окно фиксированного размера с перекрытием."""

from __future__ import annotations

from collections.abc import Sequence

from progit_assistant.chunking.base import (
    Chunk,
    Chunker,
    build_section_chunks,
    split_text_fixed,
)
from progit_assistant.ingest.asciidoc import Section


class FixedChunker(Chunker):
    """Резать текст каждого раздела окном ``size`` токенов с ``overlap``.

    Границы окна по возможности привязываются к концам предложений/строк.
    Разделы обрабатываются независимо, чтобы чанк всегда имел один ``section_id``.
    """

    def chunk(self, sections: Sequence[Section]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in sections:
            body = section.text.strip()
            if not body:
                continue
            parts = split_text_fixed(body, self.size, self.overlap)
            chunks.extend(build_section_chunks(section, parts))
        return chunks
