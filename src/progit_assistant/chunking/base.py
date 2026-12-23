"""Базовые типы, токенизация и упаковка текста в чанки (этап M1.3).

Токены здесь — детерминированная оценка BPE-токенов без загрузки модели:
слова дробятся на куски по 4 символа, знаки пунктуации считаются по одному.
Это даёт воспроизводимый лимит размера чанка и запас относительно
``max_seq_length=512`` модели эмбеддингов (spec §5.3–5.4).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from progit_assistant.ingest.asciidoc import Section

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 80

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_BLANK_LINE_RE = re.compile(r"\n[ \t\r]*\n")
_SENTENCE_PUNCT = frozenset(".!?…")
_CLOSING_PUNCT = frozenset("»\"”')]")
_ABBREVIATIONS = frozenset(
    {
        "т",
        "е",
        "д",
        "п",
        "см",
        "напр",
        "др",
        "г",
        "гг",
        "рис",
        "табл",
        "гл",
        "стр",
        "с",
        "пп",
        "им",
        "проф",
        "акад",
        "англ",
        "рус",
        "лат",
        "нем",
        "фр",
        "etc",
        "vs",
    }
)


class ChunkingError(ValueError):
    """Ошибка настройки или входных данных чанкера."""


@dataclass(frozen=True)
class Chunk:
    """Готовый чанк с метаданными раздела (spec §5.3)."""

    chunk_id: str
    section_id: str
    text: str
    source_file: str
    chapter: str
    section: str
    subsection: str
    anchor: str | None
    chunk_index: int
    n_chunks_in_section: int

    def to_dict(self) -> dict[str, str | int | None]:
        """Сериализовать чанк в словарь с устойчивым порядком полей."""
        return {
            "chunk_id": self.chunk_id,
            "section_id": self.section_id,
            "text": self.text,
            "source_file": self.source_file,
            "chapter": self.chapter,
            "section": self.section,
            "subsection": self.subsection,
            "anchor": self.anchor,
            "chunk_index": self.chunk_index,
            "n_chunks_in_section": self.n_chunks_in_section,
        }


class Chunker(ABC):
    """Интерфейс стратегии чанкинга."""

    def __init__(
        self,
        size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        _validate_window(size, overlap)
        self.size = size
        self.overlap = overlap

    @abstractmethod
    def chunk(self, sections: Sequence[Section]) -> list[Chunk]:
        """Разрезать разделы на чанки, сохраняя их порядок."""


def _validate_window(size: int, overlap: int) -> None:
    """Проверить параметры окна: целые ``size > 0``, ``0 <= overlap < size``."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ChunkingError("chunking.size: должно быть целым числом > 0")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ChunkingError("chunking.overlap: должно быть целым числом >= 0")
    if overlap >= size:
        raise ChunkingError("chunking.overlap: должно быть меньше chunking.size")


def count_tokens(text: str) -> int:
    """Оценка числа токенов: слово — кусками по 4 символа, пунктуация — 1."""
    total = 0
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        total += _piece_weight(piece)
    return total


def _piece_weight(piece: str) -> int:
    if piece[0].isalnum() or piece[0] == "_":
        return max(1, math.ceil(len(piece) / 4))
    return 1


def make_chunk_id(section_id: str, chunk_index: int) -> str:
    """Стабильный идентификатор: хэш от ``section_id`` и индекса чанка."""
    payload = f"{section_id}:{chunk_index}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def section_metadata(section: Section) -> dict[str, str | None]:
    """Извлечь метаданные главы/раздела/подраздела из пути раздела."""
    path = section.path
    return {
        "source_file": section.source_file,
        "chapter": path[0] if len(path) >= 1 else section.title,
        "section": path[1] if len(path) >= 2 else "",
        "subsection": " / ".join(path[2:]) if len(path) >= 3 else "",
        "anchor": section.anchor,
    }


def build_section_chunks(section: Section, texts: Iterable[str]) -> list[Chunk]:
    """Собрать чанки одного раздела, отбросив пустые тексты."""
    cleaned = [text.strip() for text in texts if text and text.strip()]
    if not cleaned:
        return []

    meta = section_metadata(section)
    total = len(cleaned)
    chunks: list[Chunk] = []
    for index, text in enumerate(cleaned):
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(section.section_id, index),
                section_id=section.section_id,
                text=text,
                source_file=str(meta["source_file"] or ""),
                chapter=str(meta["chapter"] or ""),
                section=str(meta["section"] or ""),
                subsection=str(meta["subsection"] or ""),
                anchor=section.anchor,
                chunk_index=index,
                n_chunks_in_section=total,
            )
        )
    return chunks


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int
    weight: int


@dataclass(frozen=True)
class _Boundaries:
    paragraph_ends: frozenset[int]
    sentence_ends: frozenset[int]


def _tokenize(text: str, max_weight: int) -> list[_Token]:
    """Разбить текст на токены с координатами; слишком длинные слова режем."""
    tokens: list[_Token] = []
    step = max_weight * 4
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        weight = _piece_weight(piece)
        if weight <= max_weight:
            tokens.append(_Token(piece, match.start(), match.end(), weight))
            continue
        # Одно огромное слово (например, base64) не влезает в чанк — режем по символам.
        for offset in range(0, len(piece), step):
            sub = piece[offset : offset + step]
            start = match.start() + offset
            tokens.append(_Token(sub, start, start + len(sub), _piece_weight(sub)))
    return tokens


def _find_boundaries(text: str, tokens: Sequence[_Token]) -> _Boundaries:
    """Найти концы абзацев и предложений (индексы «после токена»)."""
    paragraph_ends: set[int] = set()
    sentence_ends: set[int] = set()
    for index in range(len(tokens) - 1):
        token = tokens[index]
        separator = text[token.end : tokens[index + 1].start]
        end_index = index + 1

        if "\n" in separator:
            # Перенос строки — граница строки/пункта списка/строки таблицы.
            sentence_ends.add(end_index)
            if _BLANK_LINE_RE.search(separator):
                paragraph_ends.add(end_index)

        if token.text in _SENTENCE_PUNCT and separator:
            previous = tokens[index - 1].text.lower() if index > 0 else ""
            is_abbrev = token.text == "." and previous in _ABBREVIATIONS
            if not is_abbrev:
                sentence_ends.add(end_index)
        elif (
            token.text in _CLOSING_PUNCT
            and separator
            and index > 0
            and tokens[index - 1].text in _SENTENCE_PUNCT
        ):
            sentence_ends.add(end_index)

    return _Boundaries(
        paragraph_ends=frozenset(paragraph_ends),
        sentence_ends=frozenset(sentence_ends),
    )


def _snap_fixed(end: int, min_end: int, sentence_ends: Iterable[int]) -> int:
    candidates = [boundary for boundary in sentence_ends if min_end < boundary <= end]
    return max(candidates, default=end)


def _snap_recursive(
    end: int,
    min_end: int,
    boundaries: _Boundaries,
) -> int:
    for level_ends in (boundaries.paragraph_ends, boundaries.sentence_ends):
        candidates = [boundary for boundary in level_ends if min_end < boundary <= end]
        if candidates:
            return max(candidates)
    return end


def _max_end(tokens: Sequence[_Token], start: int, size: int) -> int:
    end = start
    total = 0
    while end < len(tokens) and total + tokens[end].weight <= size:
        total += tokens[end].weight
        end += 1
    return end


def _pack_text(text: str, *, size: int, overlap: int, recursive: bool) -> list[str]:
    """Упаковать текст в окна ≤ ``size`` токенов с перекрытием ≤ ``overlap``."""
    _validate_window(size, overlap)
    source = text.strip()
    if not source:
        return []

    tokens = _tokenize(source, size)
    if not tokens:
        return []

    boundaries = _find_boundaries(source, tokens)
    total_tokens = len(tokens)

    chunks: list[str] = []
    start = 0
    previous_end = 0
    while start < total_tokens:
        end = _max_end(tokens, start, size)
        if end <= previous_end:
            # Окно перекрытия не оставило места для нового токена — начинаем после него.
            start = previous_end
            continue

        if end < total_tokens:
            if recursive:
                snapped = _snap_recursive(end, previous_end, boundaries)
            else:
                snapped = _snap_fixed(end, previous_end, boundaries.sentence_ends)
            if snapped > previous_end:
                end = snapped

        chunk_text = source[tokens[start].start : tokens[end - 1].end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        previous_end = end

        if end >= total_tokens:
            break

        if overlap <= 0:
            start = end
            continue

        suffix_start = end
        suffix_tokens = 0
        while suffix_start > start and suffix_tokens + tokens[suffix_start - 1].weight <= overlap:
            suffix_tokens += tokens[suffix_start - 1].weight
            suffix_start -= 1

        # Если весь чанк умещается в overlap, следующий начнётся с его начала:
        # короткий вводный абзац полностью войдёт в следующий чанк как контекст.
        start = suffix_start

    return chunks


def split_text_fixed(text: str, size: int, overlap: int) -> list[str]:
    """Нарезать текст фиксированным окном с границами по предложениям."""
    return _pack_text(text, size=size, overlap=overlap, recursive=False)


def split_text_recursive(text: str, size: int, overlap: int) -> list[str]:
    """Нарезать текст рекурсивно: абзацы → предложения → токены."""
    return _pack_text(text, size=size, overlap=overlap, recursive=True)


def write_chunks_jsonl(chunks: Sequence[Chunk], path: str | Path) -> int:
    """Записать чанки в JSONL (UTF-8, по одному объекту на строку)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    return len(chunks)
