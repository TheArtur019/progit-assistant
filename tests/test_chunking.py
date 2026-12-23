"""Тесты чанкинга: лимиты, перекрытие, границы, метаданные и стратегии."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import pytest

from progit_assistant.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    ChunkingError,
    FixedChunker,
    HeadingsChunker,
    RecursiveChunker,
    build_section_chunks,
    chunk_sections,
    count_tokens,
    get_chunker,
    make_chunk_id,
    section_metadata,
    split_text_fixed,
    split_text_recursive,
    write_chunks_jsonl,
)
from progit_assistant.ingest.asciidoc import Section, parse_corpus

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "raw" / "progit2-ru"
SAMPLE = ROOT / "data" / "processed" / "chunks" / "sample.jsonl"
SCRIPT = ROOT / "scripts" / "chunk_corpus.py"
STRATEGIES = ("fixed", "headings", "recursive")
REQUIRED_CHUNK_FIELDS = [
    "chunk_id",
    "section_id",
    "text",
    "source_file",
    "chapter",
    "section",
    "subsection",
    "anchor",
    "chunk_index",
    "n_chunks_in_section",
]
corpus_required = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="корпус не скачан: uv run python scripts/fetch_corpus.py",
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("chunk_corpus", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chunk_script = _load_script()


def _section(
    text: str,
    *,
    section_id: str = "ch01-test#section",
    title: str = "Раздел",
    path: tuple[str, ...] | None = None,
    anchor: str | None = "sec",
    source_file: str = "ch01-test.asc",
) -> Section:
    if path is None:
        path = ("Глава", "Раздел")
    return Section(
        section_id=section_id,
        doc_id=section_id.split("#", 1)[0],
        title=title,
        level=len(path) + 1,
        anchor=anchor,
        path=path,
        source_file=source_file,
        text=text,
    )


def _sentence(index: int, *, words: int = 9) -> str:
    """Уникальное предложение из ``words`` слов весом 1 токен + точка.

    Все слова уникальны (``t<номер><позиция>``), поэтому случайное совпадение
    суффикса одного чанка с префиксом другого невозможно.
    """
    assert 0 <= index < 16 and words <= 16
    tokens = [f"t{index:x}{position:x}" for position in range(words)]
    return " ".join(tokens) + "."


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _shared_overlap(previous: str, following: str) -> str:
    """Самый длинный суффикс ``previous``, совпадающий с префиксом ``following``."""
    for size in range(min(len(previous), len(following)), 0, -1):
        if previous.endswith(following[:size]):
            return following[:size]
    return ""


def _stitched_tokens(chunks: list[Chunk]) -> list[str]:
    """Склеить токены чанков раздела, убрав перекрытие соседних чанков."""
    tokens = _tokens(chunks[0].text)
    previous = chunks[0].text
    for chunk in chunks[1:]:
        shared = _shared_overlap(previous, chunk.text)
        tokens.extend(_tokens(chunk.text[len(shared) :]))
        previous = chunk.text
    return tokens


def _overlap_tokens(previous: str, following: str) -> int:
    return len(_tokens(_shared_overlap(previous, following)))


# --- Токены, идентификаторы и метаданные ------------------------------------


def test_count_tokens_estimates_bpe_like_weight() -> None:
    assert count_tokens("") == 0
    assert count_tokens("  \n\t ") == 0
    assert count_tokens("кот") == 1
    assert count_tokens("котик") == 2
    assert count_tokens("кот котик") == 3
    assert count_tokens("Привет, мир!") == 5  # 2 + 1 + 1 + 1
    assert count_tokens("a" * 400) == 100
    assert count_tokens("x" * 5) == 2


def test_make_chunk_id_is_stable_and_depends_on_section_and_index() -> None:
    expected = hashlib.sha256(b"ch02#sec:0").hexdigest()[:16]
    assert make_chunk_id("ch02#sec", 0) == expected
    assert make_chunk_id("ch02#sec", 0) == make_chunk_id("ch02#sec", 0)
    assert make_chunk_id("ch02#sec", 1) != make_chunk_id("ch02#sec", 0)
    assert make_chunk_id("ch02#other", 0) != make_chunk_id("ch02#sec", 0)
    ids = {make_chunk_id(f"ch#{i}", j) for i in range(50) for j in range(20)}
    assert len(ids) == 1000
    assert all(re.fullmatch(r"[0-9a-f]{16}", value) for value in ids)


@pytest.mark.parametrize(
    ("path", "chapter", "section", "subsection"),
    [
        ((), "Заголовок", "", ""),
        (("Основы Git",), "Основы Git", "", ""),
        (("Основы Git", "Операции отмены"), "Основы Git", "Операции отмены", ""),
        (
            ("Основы Git", "Отмена действий", "Отмена индексации"),
            "Основы Git",
            "Отмена действий",
            "Отмена индексации",
        ),
        (
            ("Основы Git", "Отмена действий", "Отмена индексации", "Файл"),
            "Основы Git",
            "Отмена действий",
            "Отмена индексации / Файл",
        ),
    ],
)
def test_section_metadata_from_path(
    path: tuple[str, ...],
    chapter: str,
    section: str,
    subsection: str,
) -> None:
    item = _section("Текст.", title="Заголовок", path=path, anchor=None)
    assert section_metadata(item) == {
        "source_file": "ch01-test.asc",
        "chapter": chapter,
        "section": section,
        "subsection": subsection,
        "anchor": None,
    }
    assert section_metadata(item)["anchor"] is None


# --- Валидация параметров и фабрика -----------------------------------------


@pytest.mark.parametrize("chunker_cls", [FixedChunker, HeadingsChunker, RecursiveChunker])
@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (True, 0),
        (10.5, 0),
        (10, -1),
        (10, 10),
        (10, 11),
        (10, True),
    ],
)
def test_chunkers_reject_invalid_window(
    chunker_cls: Callable[..., object],
    size: object,
    overlap: object,
) -> None:
    with pytest.raises(ChunkingError):
        chunker_cls(size=size, overlap=overlap)


@pytest.mark.parametrize("splitter", [split_text_fixed, split_text_recursive])
def test_direct_split_validates_window(splitter: Callable[[str, int, int], list[str]]) -> None:
    with pytest.raises(ChunkingError):
        splitter("Текст.", 0, 0)
    with pytest.raises(ChunkingError):
        splitter("Текст.", 10, -1)
    with pytest.raises(ChunkingError):
        splitter("Текст.", 10, 10)


def test_get_chunker_factory_and_defaults() -> None:
    expected = {
        "fixed": FixedChunker,
        "headings": HeadingsChunker,
        "recursive": RecursiveChunker,
    }
    assert (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP) == (400, 80)
    for strategy, chunker_cls in expected.items():
        chunker = get_chunker(strategy)
        assert isinstance(chunker, chunker_cls)
        assert (chunker.size, chunker.overlap) == (400, 80)

    with pytest.raises(ChunkingError, match="неизвестная стратегия"):
        get_chunker("semantic")

    sections = [_section("Короткий текст.")]
    assert chunk_sections(sections, "headings", 400, 80) == get_chunker("headings", 400, 80).chunk(
        sections
    )


# --- Общие свойства чанков ---------------------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_short_section_is_single_chunk_with_metadata(strategy: str) -> None:
    section = _section(
        "\n  Небольшой текст раздела.\n",
        section_id="ch02-git-basics-chapter#r_undoing",
        title="Операции отмены",
        path=("Основы Git", "Операции отмены"),
        anchor="r_undoing",
        source_file="book/02-git-basics/sections/undoing.asc",
    )
    chunks = get_chunker(strategy, 400, 80).chunk([section])
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk == Chunk(
        chunk_id=make_chunk_id(section.section_id, 0),
        section_id="ch02-git-basics-chapter#r_undoing",
        text="Небольшой текст раздела.",
        source_file="book/02-git-basics/sections/undoing.asc",
        chapter="Основы Git",
        section="Операции отмены",
        subsection="",
        anchor="r_undoing",
        chunk_index=0,
        n_chunks_in_section=1,
    )
    payload = chunk.to_dict()
    assert list(payload) == REQUIRED_CHUNK_FIELDS
    assert payload["anchor"] == "r_undoing"
    assert payload["chunk_index"] == 0
    assert payload["n_chunks_in_section"] == 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_and_whitespace_sections_are_skipped(strategy: str) -> None:
    valid = _section("Единственный непустой текст.")
    sections = [
        _section("", section_id="ch01-test#empty"),
        _section("  \n\t\n ", section_id="ch01-test#blank"),
        valid,
    ]
    chunker = get_chunker(strategy)
    chunks = chunker.chunk(sections)
    assert [c.section_id for c in chunks] == ["ch01-test#section"]
    assert chunks[0].text == "Единственный непустой текст."
    assert chunks[0].chunk_index == 0
    assert chunks[0].n_chunks_in_section == 1
    assert chunker.chunk([]) == []
    assert chunker.chunk([_section("   \n")]) == []


def test_build_section_chunks_drops_empty_texts_and_numbers_chunks() -> None:
    section = _section(
        "неважно",
        section_id="ch01-test#sec",
        path=("Глава", "Раздел", "Подраздел"),
        anchor=None,
    )
    chunks = build_section_chunks(section, ["", "  первый  ", "\n", "второй", "   "])
    assert [c.text for c in chunks] == ["первый", "второй"]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert [c.n_chunks_in_section for c in chunks] == [2, 2]
    assert [c.chunk_id for c in chunks] == [
        make_chunk_id("ch01-test#sec", 0),
        make_chunk_id("ch01-test#sec", 1),
    ]
    assert all(c.anchor is None for c in chunks)
    assert all(
        (c.chapter, c.section, c.subsection) == ("Глава", "Раздел", "Подраздел") for c in chunks
    )
    assert build_section_chunks(section, ["", "  "]) == []


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunkers_are_deterministic_and_preserve_section_order(strategy: str) -> None:
    sections = [
        _section(
            " ".join(_sentence(i) for i in range(12)),
            section_id="ch01-test#a",
            path=("Глава", "A"),
        ),
        _section("Короткий.", section_id="ch01-test#b", path=("Глава", "B")),
        _section(
            "\n\n".join(_sentence(i) for i in range(6)),
            section_id="ch01-test#c",
            path=("Глава", "C"),
        ),
    ]
    chunker = get_chunker(strategy, size=35, overlap=7)
    first = [c.to_dict() for c in chunker.chunk(sections)]
    second = [c.to_dict() for c in chunker.chunk(sections)]
    assert first == second

    order: list[str] = []
    for item in first:
        if not order or order[-1] != item["section_id"]:
            order.append(item["section_id"])
    assert order == ["ch01-test#a", "ch01-test#b", "ch01-test#c"]

    ids = [item["chunk_id"] for item in first]
    assert len(ids) == len(set(ids))
    assert all(item["text"] and count_tokens(item["text"]) <= 35 for item in first)
    assert len([item for item in first if item["section_id"] == "ch01-test#a"]) > 1


# --- Стратегия fixed ---------------------------------------------------------


def test_fixed_respects_limit_overlap_and_sentence_boundaries() -> None:
    text = " ".join(_sentence(i) for i in range(12))
    chunks = FixedChunker(size=40, overlap=10).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [40, 40, 40, 30]
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [10, 10, 10]
    assert all(c.text.endswith(".") for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert {c.n_chunks_in_section for c in chunks} == {4}
    assert [c.chunk_id for c in chunks] == [
        make_chunk_id("ch01-test#section", index) for index in range(4)
    ]
    assert all(c.section_id == "ch01-test#section" for c in chunks)
    assert _stitched_tokens(chunks) == _tokens(text)


def test_fixed_snaps_to_latest_sentence_boundary() -> None:
    text = " ".join(_sentence(i) for i in range(6))
    chunks = FixedChunker(size=33, overlap=5).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [30, 25, 15]
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [5, 5]
    assert all(c.text.endswith(".") for c in chunks)
    assert _stitched_tokens(chunks) == _tokens(text)


def test_fixed_zero_overlap_does_not_duplicate_text() -> None:
    text = " ".join(_sentence(i) for i in range(12))
    chunks = FixedChunker(size=40, overlap=0).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [40, 40, 40]
    assert all(_shared_overlap(a.text, b.text) == "" for a, b in pairwise(chunks))
    assert _stitched_tokens(chunks) == _tokens(text)


def test_fixed_falls_back_to_token_window_without_sentence_boundaries() -> None:
    words = [f"w{i:02d}" for i in range(100)]
    text = " ".join(words)
    chunks = FixedChunker(size=30, overlap=6).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [30, 30, 30, 28]
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [6, 6, 6]
    assert _stitched_tokens(chunks) == words
    assert chunks[0].text.split()[:3] == words[:3]
    assert chunks[1].text.split()[:6] == words[24:30]


def test_fixed_handles_unbreakable_long_token() -> None:
    text = "x" * 500
    chunks = FixedChunker(size=20, overlap=5).chunk([_section(text)])

    assert len(chunks) == 7
    assert all(0 < count_tokens(c.text) <= 20 for c in chunks)
    assert "".join(c.text for c in chunks) == text
    assert all(c.section_id == "ch01-test#section" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(7))
    assert {c.n_chunks_in_section for c in chunks} == {7}


# --- Стратегия recursive -----------------------------------------------------


def test_recursive_prefers_paragraph_boundary_over_sentence() -> None:
    p1, p2 = _sentence(0), _sentence(1)
    p3 = f"{_sentence(2)} {_sentence(3)}"
    text = f"{p1}\n\n{p2}\n\n{p3}"
    sections = [_section(text)]

    recursive_chunks = RecursiveChunker(size=35, overlap=0).chunk(sections)
    fixed_chunks = FixedChunker(size=35, overlap=0).chunk(sections)

    assert [c.text for c in recursive_chunks] == [f"{p1}\n\n{p2}", p3]
    assert [count_tokens(c.text) for c in recursive_chunks] == [20, 20]
    # fixed не учитывает абзацы и заканчивает первый чанк на границе предложения
    assert [c.text for c in fixed_chunks] == [f"{p1}\n\n{p2}\n\n{_sentence(2)}", _sentence(3)]
    assert [count_tokens(c.text) for c in fixed_chunks] == [30, 10]
    assert all(c.section_id == "ch01-test#section" for c in recursive_chunks + fixed_chunks)


def test_recursive_prefers_sentence_boundary_within_paragraph() -> None:
    text = " ".join(_sentence(i) for i in range(5))
    chunks = RecursiveChunker(size=33, overlap=0).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [30, 20]
    assert all(c.text.endswith(".") for c in chunks)
    assert _stitched_tokens(chunks) == _tokens(text)


def test_recursive_falls_back_to_token_window_without_boundaries() -> None:
    words = [f"w{i:02d}" for i in range(100)]
    text = " ".join(words)
    chunks = RecursiveChunker(size=30, overlap=6).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [30, 30, 30, 28]
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [6, 6, 6]
    assert _stitched_tokens(chunks) == words


def test_recursive_keeps_overlap_on_paragraph_splits() -> None:
    text = "\n\n".join(_sentence(i) for i in range(6))
    chunks = RecursiveChunker(size=35, overlap=7).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [30, 27, 17]
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [7, 7]
    assert all(c.text.endswith(".") for c in chunks)
    assert all(c.section_id == "ch01-test#section" for c in chunks)
    assert [c.chunk_id for c in chunks] == [
        make_chunk_id("ch01-test#section", index) for index in range(3)
    ]
    assert _stitched_tokens(chunks) == _tokens(text)


def test_recursive_keeps_whole_short_chunk_as_overlap() -> None:
    # Первый абзац (10 токенов) короче overlap (12): он целиком входит в следующий чанк.
    text = f"{_sentence(0)}\n\n{' '.join(_sentence(i) for i in range(1, 6))}"
    chunks = RecursiveChunker(size=35, overlap=12).chunk([_section(text)])

    assert [count_tokens(c.text) for c in chunks] == [10, 30, 32, 22]
    assert chunks[0].text == _sentence(0)
    assert chunks[1].text.startswith(_sentence(0))
    assert [_overlap_tokens(a.text, b.text) for a, b in pairwise(chunks)] == [10, 12, 12]
    assert all(count_tokens(c.text) <= 35 for c in chunks)
    assert _stitched_tokens(chunks) == _tokens(text)


# --- Стратегия headings ------------------------------------------------------


def test_headings_keeps_short_sections_and_splits_long_ones_with_same_section_id() -> None:
    short_one = _section(
        "Короткий первый раздел.",
        section_id="ch01-test#first",
        anchor="first",
        path=("Глава", "Первый"),
    )
    long_text = "\n\n".join(_sentence(i) for i in range(10))
    long_section = _section(
        long_text,
        section_id="ch01-test#long",
        anchor="long",
        path=("Глава", "Длинный"),
    )
    short_two = _section(
        "Короткий второй раздел.",
        section_id="ch01-test#second",
        anchor=None,
        path=("Глава", "Второй"),
    )
    chunks = HeadingsChunker(size=35, overlap=7).chunk([short_one, long_section, short_two])

    order: list[str] = []
    groups: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        groups[chunk.section_id].append(chunk)
        if not order or order[-1] != chunk.section_id:
            order.append(chunk.section_id)
    assert order == ["ch01-test#first", "ch01-test#long", "ch01-test#second"]

    assert [c.text for c in groups["ch01-test#first"]] == ["Короткий первый раздел."]
    assert groups["ch01-test#first"][0].anchor == "first"
    assert groups["ch01-test#first"][0].chapter == "Глава"
    assert groups["ch01-test#first"][0].section == "Первый"
    assert groups["ch01-test#first"][0].subsection == ""

    long_chunks = groups["ch01-test#long"]
    assert len(long_chunks) > 1
    assert [c.chunk_index for c in long_chunks] == list(range(len(long_chunks)))
    assert {c.n_chunks_in_section for c in long_chunks} == {len(long_chunks)}
    assert {c.section_id for c in long_chunks} == {"ch01-test#long"}
    assert {c.anchor for c in long_chunks} == {"long"}
    assert {(c.chapter, c.section, c.subsection) for c in long_chunks} == {("Глава", "Длинный", "")}
    assert [c.chunk_id for c in long_chunks] == [
        make_chunk_id("ch01-test#long", index) for index in range(len(long_chunks))
    ]
    assert all(0 < count_tokens(c.text) <= 35 for c in long_chunks)
    assert all(c.text.endswith(".") for c in long_chunks)
    for previous, following in pairwise(long_chunks):
        overlap = _overlap_tokens(previous.text, following.text)
        assert 0 < overlap <= 7
    assert _stitched_tokens(long_chunks) == _tokens(long_text)

    assert [c.text for c in groups["ch01-test#second"]] == ["Короткий второй раздел."]
    assert groups["ch01-test#second"][0].anchor is None
    assert groups["ch01-test#second"][0].section == "Второй"

    all_ids = [c.chunk_id for c in chunks]
    assert len(all_ids) == len(set(all_ids))


def test_headings_rejects_overlap_not_less_than_size() -> None:
    with pytest.raises(ChunkingError):
        HeadingsChunker(size=80, overlap=80)


# --- Запись JSONL ------------------------------------------------------------


def test_write_chunks_jsonl_roundtrip_utf8(tmp_path: Path) -> None:
    section = _section("Привет, мир!\n\nВторая строка с кириллицей.")
    chunks = FixedChunker().chunk([section])
    target = tmp_path / "nested" / "dir" / "chunks.jsonl"

    written = write_chunks_jsonl(chunks, target)

    assert written == len(chunks) == 1
    raw = target.read_bytes().decode("utf-8")
    assert raw.endswith("\n")
    assert "Привет" in raw
    assert "\\u04" not in raw
    parsed = [json.loads(line) for line in raw.splitlines()]
    assert parsed == [chunk.to_dict() for chunk in chunks]
    assert list(parsed[0]) == REQUIRED_CHUNK_FIELDS

    empty_target = tmp_path / "empty.jsonl"
    assert write_chunks_jsonl([], empty_target) == 0
    assert empty_target.read_text(encoding="utf-8") == ""


# --- Smoke-тесты на реальном корпусе ----------------------------------------


@pytest.fixture(scope="module")
def corpus_sections() -> list[Section]:
    if not CORPUS.is_dir():
        pytest.skip("корпус не скачан: uv run python scripts/fetch_corpus.py")
    return parse_corpus(CORPUS)


@corpus_required
def test_smoke_all_strategies_produce_valid_chunks(corpus_sections: list[Section]) -> None:
    nonempty = [section for section in corpus_sections if section.text.strip()]
    assert len(corpus_sections) >= 500
    assert len(nonempty) >= 500
    section_by_id = {section.section_id: section for section in nonempty}
    expected_order = [section.section_id for section in nonempty]

    for strategy in STRATEGIES:
        chunks = get_chunker(strategy, size=400, overlap=80).chunk(corpus_sections)
        assert chunks
        assert {chunk.section_id for chunk in chunks} == set(section_by_id)
        assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)

        # чанки идут в порядке разделов и не перемешивают разделы между собой
        collapsed: list[str] = []
        for chunk in chunks:
            if not collapsed or collapsed[-1] != chunk.section_id:
                collapsed.append(chunk.section_id)
        assert collapsed == expected_order

        groups: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            groups[chunk.section_id].append(chunk)

        overlap_pairs = 0
        nonzero_overlap_pairs = 0
        for section_id, group in groups.items():
            section = section_by_id[section_id]
            meta = section_metadata(section)
            assert [chunk.chunk_index for chunk in group] == list(range(len(group)))
            assert all(chunk.n_chunks_in_section == len(group) for chunk in group)
            for chunk in group:
                assert chunk.text and chunk.text == chunk.text.strip()
                assert count_tokens(chunk.text) <= 400
                assert chunk.chunk_id == make_chunk_id(chunk.section_id, chunk.chunk_index)
                assert chunk.source_file == section.source_file == meta["source_file"]
                assert chunk.chapter == meta["chapter"] and chunk.chapter
                assert chunk.section == meta["section"]
                assert chunk.subsection == meta["subsection"]
                assert chunk.anchor == section.anchor == meta["anchor"]
            for previous, following in pairwise(group):
                overlap_pairs += 1
                shared = _shared_overlap(previous.text, following.text)
                if shared:
                    nonzero_overlap_pairs += 1
                assert count_tokens(shared) <= 80

            if strategy == "headings":
                if count_tokens(section.text.strip()) <= 400:
                    assert len(group) == 1
                    assert group[0].text == section.text.strip()
                else:
                    assert len(group) > 1

        assert overlap_pairs > 0
        assert nonzero_overlap_pairs >= 0.95 * overlap_pairs


@corpus_required
def test_smoke_long_section_split_preserves_section_id(corpus_sections: list[Section]) -> None:
    long_section = max(corpus_sections, key=lambda section: count_tokens(section.text))
    assert count_tokens(long_section.text) > 400
    meta = section_metadata(long_section)

    for strategy in STRATEGIES:
        chunks = get_chunker(strategy, size=400, overlap=80).chunk([long_section])
        assert len(chunks) > 1
        assert {chunk.section_id for chunk in chunks} == {long_section.section_id}
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
        assert all(chunk.n_chunks_in_section == len(chunks) for chunk in chunks)
        assert all(chunk.text.strip() and count_tokens(chunk.text) <= 400 for chunk in chunks)
        assert [chunk.chunk_id for chunk in chunks] == [
            make_chunk_id(long_section.section_id, index) for index in range(len(chunks))
        ]
        assert all(chunk.source_file == meta["source_file"] for chunk in chunks)
        assert all(chunk.chapter == meta["chapter"] for chunk in chunks)
        assert all(chunk.section == meta["section"] for chunk in chunks)
        assert all(chunk.subsection == meta["subsection"] for chunk in chunks)
        assert all(chunk.anchor == meta["anchor"] for chunk in chunks)
        for previous, following in pairwise(chunks):
            assert count_tokens(_shared_overlap(previous.text, following.text)) <= 80


@corpus_required
def test_smoke_representative_section_chunks(corpus_sections: list[Section]) -> None:
    by_id = {section.section_id: section for section in corpus_sections}
    section = by_id["ch02-git-basics-chapter#r_undoing"]
    assert count_tokens(section.text) > 400

    for strategy in STRATEGIES:
        chunks = get_chunker(strategy, size=400, overlap=80).chunk([section])
        assert chunks
        for chunk in chunks:
            assert chunk.section_id == "ch02-git-basics-chapter#r_undoing"
            assert chunk.chapter == "Основы Git"
            assert chunk.section == "Операции отмены"
            assert chunk.subsection == ""
            assert chunk.anchor == "r_undoing"
            assert chunk.source_file == "book/02-git-basics/sections/undoing.asc"
            assert chunk.text.strip() and count_tokens(chunk.text) <= 400
            assert chunk.chunk_id == make_chunk_id(chunk.section_id, chunk.chunk_index)
            assert chunk.n_chunks_in_section == len(chunks)
        assert any("$ git commit --amend" in chunk.text for chunk in chunks)


# --- Пример чанков и скрипт выгрузки ----------------------------------------


def test_sample_chunks_jsonl_is_valid() -> None:
    assert SAMPLE.is_file(), (
        "нет data/processed/chunks/sample.jsonl: uv run python scripts/chunk_corpus.py"
    )
    raw = SAMPLE.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) >= 20
    assert "\\u04" not in raw

    seen_ids: set[str] = set()
    chapters: set[str] = set()
    multi_chunk_rows = 0
    for line in lines:
        item = json.loads(line)
        assert list(item) == REQUIRED_CHUNK_FIELDS
        assert re.fullmatch(r"[0-9a-f]{16}", item["chunk_id"])
        assert item["chunk_id"] not in seen_ids
        seen_ids.add(item["chunk_id"])
        assert isinstance(item["section_id"], str) and item["section_id"]
        assert isinstance(item["text"], str) and item["text"]
        assert item["text"] == item["text"].strip()
        assert count_tokens(item["text"]) <= 400
        assert item["chunk_id"] == make_chunk_id(item["section_id"], item["chunk_index"])
        assert isinstance(item["chunk_index"], int) and item["chunk_index"] >= 0
        assert isinstance(item["n_chunks_in_section"], int)
        assert item["n_chunks_in_section"] > item["chunk_index"]
        assert isinstance(item["source_file"], str) and item["source_file"]
        assert isinstance(item["chapter"], str) and item["chapter"]
        assert isinstance(item["section"], str)
        assert isinstance(item["subsection"], str)
        assert item["anchor"] is None or (isinstance(item["anchor"], str) and item["anchor"])
        chapters.add(item["chapter"])
        if item["n_chunks_in_section"] > 1:
            multi_chunk_rows += 1

    assert len(chapters) >= 3
    assert multi_chunk_rows > 0


def test_evenly_spaced_keeps_order_and_extremes() -> None:
    items = list("abcdefghij")
    assert chunk_script.evenly_spaced(items, 4) == ["a", "d", "g", "j"]
    assert chunk_script.evenly_spaced(items, 1) == ["f"]
    assert chunk_script.evenly_spaced(items, 2) == ["a", "j"]
    assert chunk_script.evenly_spaced(items, 0) == items
    assert chunk_script.evenly_spaced(items, len(items)) == items
    assert chunk_script.evenly_spaced(items, 99) == items
    assert chunk_script.evenly_spaced([], 5) == []


def test_chunk_corpus_script_exports_sample_and_validates_corpus(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    long_text = " ".join(
        f"Предложение номер {i} содержит достаточно много разных слов для проверки лимита."
        for i in range(40)
    )
    (corpus / "ch01-test.asc").write_text(
        "= Первая глава\n\n"
        "Введение в главу.\n\n"
        "== Короткий раздел\n\n"
        "Короткий текст раздела.\n\n"
        "== Длинный раздел\n\n"
        f"{long_text}\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        "chunking:\n  strategy: headings\n  size: 400\n  overlap: 80\n",
        encoding="utf-8",
    )

    # resolve_corpus_path: относительный путь от cwd, иначе от корня проекта
    assert chunk_script.resolve_corpus_path("corpus", cwd=tmp_path) == corpus
    assert (
        chunk_script.resolve_corpus_path("no-such-corpus-dir", cwd=tmp_path)
        == chunk_script.PROJECT_ROOT / "no-such-corpus-dir"
    )

    output = tmp_path / "out" / "sample.jsonl"
    stats = chunk_script.export_chunks(
        config,
        output,
        corpus_path=corpus,
        strategy="fixed",
        limit=3,
    )
    assert stats["strategy"] == "fixed"
    assert stats["n_sections"] == 3
    assert stats["n_chunks"] >= 5
    assert stats["n_written"] == 3
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert len({row["chunk_id"] for row in rows}) == 3
    assert all(row["text"].strip() and count_tokens(row["text"]) <= 400 for row in rows)
    assert rows[0]["section_id"] == "ch01-test"

    output_all = tmp_path / "out" / "all.jsonl"
    code = chunk_script.main(
        [
            "--config",
            str(config),
            "--corpus",
            str(corpus),
            "--output",
            str(output_all),
            "--strategy",
            "recursive",
            "--limit",
            "0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "recursive" in captured.out
    assert "записано" in captured.out
    all_rows = [json.loads(line) for line in output_all.read_text(encoding="utf-8").splitlines()]
    assert len(all_rows) >= 5
    assert all(row["text"].strip() and count_tokens(row["text"]) <= 400 for row in all_rows)
    assert len(all_rows) == len({row["chunk_id"] for row in all_rows})
    assert any(row["n_chunks_in_section"] > 1 for row in all_rows)

    missing_output = tmp_path / "out" / "missing.jsonl"
    code = chunk_script.main(
        [
            "--config",
            str(config),
            "--corpus",
            str(tmp_path / "no-such-corpus"),
            "--output",
            str(missing_output),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Ошибка" in captured.err
    assert "не найден" in captured.err
    assert not missing_output.exists()
