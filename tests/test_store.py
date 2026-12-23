"""Тесты хранилища индексов: ключ кэша, manifest, метаданные и сборка."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from progit_assistant.chunking import Chunk, chunk_sections
from progit_assistant.config import ChunkingConfig, Config, config_from_dict, config_to_dict
from progit_assistant.indexing import (
    BM25Error,
    Embedder,
    FaissError,
    StoreError,
    build_index,
    compute_corpus_hash,
    compute_index_key,
    index_directory,
    iter_corpus_files,
    load_index,
    read_manifest,
    read_metadata,
    resolve_corpus_path,
    write_manifest,
    write_metadata,
)
from progit_assistant.ingest.asciidoc import parse_corpus

ROOT = Path(__file__).resolve().parents[1]

CHAPTER = """= Первая глава: основы

[[intro]]
== Введение

Git хранит снимки файлов и историю изменений. Каждый коммит ссылается на предыдущий.

[[revert]]
== Отмена коммитов

Команда git revert создаёт новый коммит, который отменяет изменения выбранного коммита.
Это безопасный способ отменить уже отправленные изменения.

[[branch]]
== Ветки

Ветка в Git — это указатель на коммит. Слияние объединяет истории двух ветвей.
"""

APPENDIX = """= Приложение A: команды

== Шпаргалка

git status показывает состояние рабочей директории.
git log печатает историю коммитов.
git diff сравнивает изменения.
"""

ROOTS = ("revert", "отмен", "ветк", "указател", "коммит", "git", "снимк", "слиян")


def _features(text: str) -> np.ndarray:
    lower = text.lower()
    vector = np.array([lower.count(root) for root in ROOTS], dtype=np.float32)
    if not np.any(vector):
        vector[-1] = 1.0
    return vector


class FakeEmbedder:
    """Детерминированные признаки по ключевым словам; считает вызовы encode_documents."""

    def __init__(self, *, fail: bool = False) -> None:
        self.dimension = len(ROOTS)
        self.source = "fake/model"
        self.device = "cpu"
        self.batch_size = 4
        self.max_seq_length = 512
        self.fail = fail
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        if self.fail:
            raise AssertionError("encode_documents не должен вызываться при готовом индексе")
        return np.stack([_features(text) for text in texts])


class ShapeEmbedder:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float32)


def _write_corpus(root: Path, *, chapter: str = CHAPTER, appendix: str = APPENDIX) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "ch01-basics.asc").write_text(chapter, encoding="utf-8")
    (root / "A-commands.asc").write_text(appendix, encoding="utf-8")
    return root


def _make_cfg(
    corpus: Path,
    *,
    strategy: str = "headings",
    size: int = 100,
    overlap: int = 20,
    model: str = "fake/model",
) -> Config:
    return config_from_dict(
        {
            "corpus": {"path": str(corpus), "include": ["*.asc"]},
            "chunking": {"strategy": strategy, "size": size, "overlap": overlap},
            "embedding": {"model": model, "device": "cpu", "batch_size": 4},
        }
    )


def _write_bad_line(path: Path, obj: Any) -> None:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


# --- Корпус и ключ кэша -----------------------------------------------------


def test_iter_corpus_files_patterns_and_order(tmp_path: Path) -> None:
    (tmp_path / "b.asc").write_text("B", encoding="utf-8")
    (tmp_path / "a.asc").write_text("A", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.asc").write_text("C", encoding="utf-8")
    (tmp_path / "notes.md").write_text("M", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"PNG")

    rels = [p.relative_to(tmp_path).as_posix() for p in iter_corpus_files(tmp_path)]
    assert rels == ["a.asc", "b.asc", "sub/c.asc"]
    assert [p.name for p in iter_corpus_files(tmp_path, ["*.md"])] == ["notes.md"]
    assert [p.name for p in iter_corpus_files(tmp_path, ("*.asc", "*.md"))] == [
        "a.asc",
        "b.asc",
        "notes.md",
        "c.asc",
    ]


@pytest.mark.parametrize("bad_include", [[], [""], "*.asc", [1]])
def test_iter_corpus_files_rejects_bad_include(tmp_path: Path, bad_include: Any) -> None:
    (tmp_path / "a.asc").write_text("A", encoding="utf-8")
    with pytest.raises(StoreError, match="corpus.include"):
        iter_corpus_files(tmp_path, bad_include)


def test_iter_corpus_files_errors(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="не найден") as info:
        iter_corpus_files(tmp_path / "missing")
    assert "fetch_corpus" in str(info.value)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StoreError, match="нет файлов"):
        iter_corpus_files(empty)


def test_compute_corpus_hash_deterministic_and_sensitive(tmp_path: Path) -> None:
    first = _write_corpus(tmp_path / "one")
    second = _write_corpus(tmp_path / "two")
    digest = compute_corpus_hash(first)
    assert len(digest) == 64
    assert digest == compute_corpus_hash(first)
    assert digest == compute_corpus_hash(second)  # путь корпуса не влияет, только relpath+байты

    (first / "notes.txt").write_text("не .asc", encoding="utf-8")
    assert compute_corpus_hash(first) == digest
    assert compute_corpus_hash(first, ["*.asc", "*.txt"]) != digest

    (first / "A-commands.asc").write_text(APPENDIX + "\nДополнение.\n", encoding="utf-8")
    assert compute_corpus_hash(first) != digest

    renamed = _write_corpus(tmp_path / "renamed")
    (renamed / "A-commands.asc").rename(renamed / "B-commands.asc")
    assert compute_corpus_hash(renamed) != digest


def test_compute_corpus_hash_errors(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="не найден"):
        compute_corpus_hash(tmp_path / "missing")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StoreError, match="нет файлов"):
        compute_corpus_hash(empty)

    outside = tmp_path / "outside.asc"
    outside.write_text("x", encoding="utf-8")
    inside = tmp_path / "inside"
    inside.mkdir()
    with pytest.raises(StoreError, match="вне каталога"):
        compute_corpus_hash(inside, files=[outside])


def test_compute_index_key_dependencies() -> None:
    chunking = ChunkingConfig(strategy="headings", size=400, overlap=80)
    key = compute_index_key("f" * 64, chunking, "Qwen/Qwen3-Embedding-0.6B")
    assert len(key) == 16
    assert all(ch in "0123456789abcdef" for ch in key)
    assert key == compute_index_key("f" * 64, chunking, " Qwen/Qwen3-Embedding-0.6B ")

    assert key != compute_index_key("0" * 64, chunking, "Qwen/Qwen3-Embedding-0.6B")
    assert key != compute_index_key("f" * 64, chunking, "other/model")
    assert key != compute_index_key(
        "f" * 64,
        ChunkingConfig(strategy="fixed", size=400, overlap=80),
        "Qwen/Qwen3-Embedding-0.6B",
    )
    assert key != compute_index_key(
        "f" * 64,
        ChunkingConfig(strategy="headings", size=300, overlap=80),
        "Qwen/Qwen3-Embedding-0.6B",
    )
    assert key != compute_index_key(
        "f" * 64,
        ChunkingConfig(strategy="headings", size=400, overlap=40),
        "Qwen/Qwen3-Embedding-0.6B",
    )

    with pytest.raises(StoreError, match="пустой хэш"):
        compute_index_key("", chunking, "model")
    with pytest.raises(StoreError, match="пустая модель"):
        compute_index_key("abc", chunking, "   ")
    with pytest.raises(StoreError, match="ChunkingConfig"):
        compute_index_key("abc", {"strategy": "headings"}, "model")  # type: ignore[arg-type]


def test_index_directory(tmp_path: Path) -> None:
    assert index_directory(tmp_path, "abc123") == tmp_path / "abc123"
    with pytest.raises(StoreError, match="пустой ключ"):
        index_directory(tmp_path, "  ")


def test_resolve_corpus_path(tmp_path: Path) -> None:
    absolute = tmp_path / "abs"
    absolute.mkdir()
    assert resolve_corpus_path(absolute) == absolute.resolve()

    relative = tmp_path / "rel"
    relative.mkdir()
    assert resolve_corpus_path("rel", cwd=tmp_path) == relative.resolve()

    missing = resolve_corpus_path("no/such/corpus", cwd=tmp_path)
    assert missing == (ROOT / "no" / "such" / "corpus").resolve()

    with pytest.raises(StoreError, match="corpus.path"):
        resolve_corpus_path("   ")


# --- Сборка, кэш и загрузка -------------------------------------------------


def test_build_index_end_to_end_and_manifest(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    fake = FakeEmbedder()

    result = build_index(cfg, indexes_dir=indexes, embedder=fake)  # type: ignore[arg-type]

    assert result.reused is False
    assert result.key == compute_index_key(
        compute_corpus_hash(corpus), cfg.chunking, cfg.embedding.model
    )
    assert result.directory == indexes / result.key
    for name in ("faiss.index", "bm25.pkl", "metadata.jsonl", "manifest.json"):
        assert (result.directory / name).is_file()

    manifest = read_manifest(result.directory / "manifest.json")
    assert manifest["schema_version"] == 1
    assert manifest["key"] == result.key
    assert manifest["config"] == config_to_dict(cfg)
    assert manifest["corpus"]["sha256"] == compute_corpus_hash(corpus)
    assert manifest["corpus"]["files"] == 2
    assert manifest["corpus"]["sections"] == len(parse_corpus(corpus))
    assert manifest["corpus"]["chunks"] == result.n_chunks
    assert manifest["counts"] == {
        "files": 2,
        "sections": result.n_sections,
        "chunks": result.n_chunks,
        "dimension": len(ROOTS),
    }
    assert manifest["embedding"]["model"] == "fake/model"
    assert manifest["embedding"]["source"] == "fake/model"
    assert manifest["embedding"]["device"] == "cpu"
    assert manifest["embedding"]["batch_size"] == 4
    assert manifest["embedding"]["max_seq_length"] == 512
    assert manifest["embedding"]["dimension"] == len(ROOTS)
    assert manifest["artifacts"] == {
        "faiss": "faiss.index",
        "bm25": "bm25.pkl",
        "metadata": "metadata.jsonl",
    }
    assert len(fake.calls) == 1
    assert len(fake.calls[0]) == result.n_chunks

    loaded = load_index(result.directory, expected_key=result.key)
    assert loaded.key == result.key
    assert loaded.manifest == manifest
    assert loaded.faiss.count == len(loaded.chunks) == result.n_chunks
    assert loaded.bm25.count == len(loaded.chunks)
    expected_chunks = chunk_sections(parse_corpus(corpus), "headings", size=100, overlap=20)
    assert loaded.chunks == expected_chunks
    assert loaded.chunks == read_metadata(result.directory / "metadata.jsonl")

    query = _features("git revert отменяет изменения")
    scores, ids = loaded.faiss.search(query, k=3)
    assert scores.shape == (3,)
    top_dense = loaded.chunks[int(ids[0])].text.lower()
    assert "revert" in top_dense and "отмен" in top_dense

    sparse_hits = loaded.bm25.search("revert отменить коммит", k=3)
    assert sparse_hits
    top_sparse = loaded.chunks[sparse_hits[0][0]].text.lower()
    assert "revert" in top_sparse or "отмен" in top_sparse


def test_build_index_reuses_ready_index_without_encoding(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    first = build_index(cfg, indexes_dir=indexes, embedder=FakeEmbedder())  # type: ignore[arg-type]

    fake = FakeEmbedder(fail=True)
    second = build_index(cfg, indexes_dir=indexes, embedder=fake)  # type: ignore[arg-type]

    assert second.reused is True
    assert fake.calls == []
    assert second.key == first.key
    assert second.directory == first.directory
    assert second.manifest == first.manifest
    assert (second.n_chunks, second.n_sections, second.dimension) == (
        first.n_chunks,
        first.n_sections,
        first.dimension,
    )


def test_build_index_force_rebuilds(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    first = build_index(cfg, indexes_dir=indexes, embedder=FakeEmbedder())  # type: ignore[arg-type]

    fake = FakeEmbedder()
    second = build_index(
        cfg,
        indexes_dir=indexes,
        embedder=fake,  # type: ignore[arg-type]
        force=True,
    )

    assert second.reused is False
    assert second.key == first.key
    assert second.manifest == first.manifest
    assert len(fake.calls) == 1
    assert load_index(second.directory).faiss.count == second.n_chunks


def test_build_index_rebuilds_corrupt_or_incomplete_index(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    first = build_index(cfg, indexes_dir=indexes, embedder=FakeEmbedder())  # type: ignore[arg-type]

    corrupt_cases = [
        (first.directory / "faiss.index", lambda p: p.write_bytes(b"broken faiss")),
        (first.directory / "bm25.pkl", lambda p: p.write_bytes(b"broken pickle")),
        (first.directory / "manifest.json", lambda p: p.write_text("not json", encoding="utf-8")),
        (first.directory / "manifest.json", lambda p: p.unlink()),
    ]
    for target, break_it in corrupt_cases:
        break_it(target)
        caplog.clear()
        repaired = FakeEmbedder()
        fixed = build_index(cfg, indexes_dir=indexes, embedder=repaired)  # type: ignore[arg-type]
        assert fixed.reused is False
        assert len(repaired.calls) == 1
        assert load_index(fixed.directory).faiss.count == fixed.n_chunks
        if target.name != "manifest.json":
            assert any("пересобираю" in record.message for record in caplog.records)


def test_build_index_new_directory_for_chunking_model_or_corpus(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"

    cfg_headings = _make_cfg(corpus)
    first = build_index(
        cfg_headings,
        indexes_dir=indexes,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )

    cfg_fixed = _make_cfg(corpus, strategy="fixed", size=80, overlap=20)
    second = build_index(
        cfg_fixed,
        indexes_dir=indexes,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )
    assert second.key != first.key
    assert second.directory != first.directory
    assert second.reused is False

    cfg_other_model = _make_cfg(corpus, model="fake/other-model")
    third = build_index(
        cfg_other_model,
        indexes_dir=indexes,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )
    assert third.key not in {first.key, second.key}
    assert third.manifest["embedding"]["model"] == "fake/other-model"

    with (corpus / "ch01-basics.asc").open("a", encoding="utf-8") as handle:
        handle.write("\n[[extra]]\n== Новая секция\n\nТекст про удалённые репозитории.\n")
    fourth = build_index(
        cfg_headings,
        indexes_dir=indexes,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )
    assert fourth.key not in {first.key, second.key, third.key}
    assert fourth.n_chunks > first.n_chunks

    directories = sorted(p.name for p in indexes.iterdir() if p.is_dir())
    assert directories == sorted({first.key, second.key, third.key, fourth.key})


def test_build_index_uses_cwd_for_relative_corpus(tmp_path: Path) -> None:
    _write_corpus(tmp_path / "book")
    cfg = _make_cfg(Path("book"))
    result = build_index(
        cfg,
        indexes_dir=tmp_path / "indexes",
        cwd=tmp_path,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
    )
    assert result.reused is False
    assert result.manifest["corpus"]["path"] == str((tmp_path / "book").resolve())


def test_build_index_corpus_errors(tmp_path: Path) -> None:
    missing = _make_cfg(tmp_path / "missing")
    with pytest.raises(StoreError, match="Каталог корпуса не найден") as info:
        build_index(missing, indexes_dir=tmp_path / "idx", embedder=FakeEmbedder())  # type: ignore[arg-type]
    assert "fetch_corpus" in str(info.value)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StoreError, match="нет файлов"):
        build_index(_make_cfg(empty), indexes_dir=tmp_path / "idx", embedder=FakeEmbedder())  # type: ignore[arg-type]


def test_build_index_empty_chunks_rejected(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "ch01-empty.asc").write_text("= Пустая глава\n", encoding="utf-8")
    with pytest.raises(StoreError, match="не дал ни одного чанка"):
        build_index(
            _make_cfg(corpus),
            indexes_dir=tmp_path / "indexes",
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("shape", [(2, len(ROOTS)), (len(ROOTS),), (5, 0)])
def test_build_index_rejects_bad_embedder_shape(tmp_path: Path, shape: tuple[int, ...]) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    with pytest.raises((StoreError, FaissError)):
        build_index(
            _make_cfg(corpus),
            indexes_dir=tmp_path / "indexes",
            embedder=ShapeEmbedder(shape),  # type: ignore[arg-type]
        )


def test_build_index_invalid_vectors_from_embedder_rejected(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    texts = [chunk.text for chunk in chunk_sections(parse_corpus(corpus), "headings", 100, 20)]

    class ZeroEmbedder:
        source = "fake"
        device = "cpu"
        batch_size = 1
        max_seq_length = 512

        def encode_documents(self, docs: list[str]) -> np.ndarray:
            assert len(docs) == len(texts)
            return np.zeros((len(docs), len(ROOTS)), dtype=np.float32)

    with pytest.raises(FaissError, match="нулевой"):
        build_index(
            _make_cfg(corpus),
            indexes_dir=tmp_path / "indexes",
            embedder=ZeroEmbedder(),  # type: ignore[arg-type]
        )


def test_load_index_validation_errors(tmp_path: Path) -> None:
    corpus = _write_corpus(tmp_path / "corpus")
    base_indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    built = build_index(cfg, indexes_dir=base_indexes, embedder=FakeEmbedder())  # type: ignore[arg-type]
    base_dir = built.directory
    manifest = read_manifest(base_dir / "manifest.json")

    with pytest.raises(StoreError, match="не найден"):
        load_index(tmp_path / "does-not-exist")

    def copy_case(name: str) -> Path:
        destination = tmp_path / "cases" / name
        shutil.copytree(base_dir, destination)
        return destination

    def edit_manifest(case_dir: Path, mutate: Any) -> None:
        data = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
        mutate(data)
        (case_dir / "manifest.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )

    case = copy_case("schema")
    edit_manifest(case, lambda data: data.__setitem__("schema_version", 99))
    with pytest.raises(StoreError, match="версию схемы"):
        load_index(case)

    case = copy_case("key")
    with pytest.raises(StoreError, match="ключ"):
        load_index(case, expected_key="0" * 16)

    case = copy_case("artifacts")
    edit_manifest(case, lambda data: data["artifacts"].__setitem__("faiss", "other.index"))
    with pytest.raises(StoreError, match="artifacts"):
        load_index(case)

    case = copy_case("counts")
    edit_manifest(case, lambda data: data["counts"].__setitem__("chunks", 999))
    with pytest.raises(StoreError, match="metadata"):
        load_index(case)

    case = copy_case("dimension")
    edit_manifest(case, lambda data: data["counts"].__setitem__("dimension", 99))
    with pytest.raises(StoreError, match="размерность"):
        load_index(case)

    case = copy_case("metadata_missing")
    (case / "metadata.jsonl").unlink()
    with pytest.raises(StoreError, match="метаданных"):
        load_index(case)

    case = copy_case("metadata_short")
    lines = (case / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    (case / "metadata.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(StoreError, match="metadata"):
        load_index(case)

    case = copy_case("faiss_broken")
    (case / "faiss.index").write_bytes(b"broken")
    with pytest.raises(FaissError):
        load_index(case)

    case = copy_case("bm25_broken")
    (case / "bm25.pkl").write_bytes(b"broken")
    with pytest.raises(BM25Error):
        load_index(case)

    case = copy_case("manifest_missing")
    (case / "manifest.json").unlink()
    with pytest.raises(StoreError, match="Индекс не найден"):
        load_index(case)
    assert manifest["key"] == built.key


# --- Manifest и метаданные ---------------------------------------------------


def test_manifest_roundtrip_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "manifest.json"
    data = {"key": "abc", "название": "тест", "вложенное": {"число": 1}}
    write_manifest(path, data)
    assert read_manifest(path) == data
    assert "название" in path.read_text(encoding="utf-8")

    with pytest.raises(StoreError, match="не найден"):
        read_manifest(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(StoreError, match="Некорректный JSON"):
        read_manifest(bad)

    array = tmp_path / "array.json"
    array.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(StoreError, match="JSON-объект"):
        read_manifest(array)

    with pytest.raises(StoreError, match="словарь"):
        write_manifest(tmp_path / "x.json", ["not", "mapping"])  # type: ignore[arg-type]


def test_metadata_roundtrip(tmp_path: Path) -> None:
    chunks = [
        Chunk(
            chunk_id="a" * 16,
            section_id="ch01#intro",
            text="Первый текст",
            source_file="ch01.asc",
            chapter="Глава",
            section="Введение",
            subsection="",
            anchor="intro",
            chunk_index=0,
            n_chunks_in_section=1,
        ),
        Chunk(
            chunk_id="b" * 16,
            section_id="ch01#intro",
            text="Второй текст",
            source_file="ch01.asc",
            chapter="Глава",
            section="Введение",
            subsection="Подраздел",
            anchor=None,
            chunk_index=1,
            n_chunks_in_section=2,
        ),
    ]
    path = tmp_path / "nested" / "metadata.jsonl"
    write_metadata(path, chunks)
    assert read_metadata(path) == chunks
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["anchor"] == "intro"

    with pytest.raises(StoreError, match="не найден"):
        read_metadata(tmp_path / "missing.jsonl")

    with pytest.raises(StoreError, match="Chunk"):
        write_metadata(tmp_path / "bad.jsonl", [{"text": "не Chunk"}])  # type: ignore[list-item]

    empty_text = Chunk(**{**chunks[0].to_dict(), "text": "   "})
    with pytest.raises(StoreError, match="пустой text"):
        write_metadata(tmp_path / "empty.jsonl", [empty_text])


def _valid_metadata_dict() -> dict[str, Any]:
    return {
        "chunk_id": "a" * 16,
        "section_id": "ch01#intro",
        "text": "Текст чанка",
        "source_file": "ch01.asc",
        "chapter": "Глава",
        "section": "Введение",
        "subsection": "",
        "anchor": "intro",
        "chunk_index": 0,
        "n_chunks_in_section": 1,
    }


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.pop("text"), "нет полей"),
        (lambda d: d.__setitem__("extra", 1), "лишние поля"),
        (lambda d: d.__setitem__("chunk_id", 123), "chunk_id"),
        (lambda d: d.__setitem__("anchor", 5), "anchor"),
        (lambda d: d.__setitem__("chunk_index", True), "chunk_index"),
        (lambda d: d.__setitem__("n_chunks_in_section", "1"), "n_chunks_in_section"),
        (lambda d: d.__setitem__("text", "   "), "пустой text"),
        (lambda d: d.__setitem__("chunk_id", "  "), "пустой chunk_id"),
        (lambda d: d.__setitem__("chunk_index", -1), "chunk_index"),
        (lambda d: d.__setitem__("chunk_index", 1), "chunk_index"),
        (lambda d: d.__setitem__("n_chunks_in_section", 0), "chunk_index"),
    ],
)
def test_read_metadata_rejects_invalid_chunk(tmp_path: Path, mutate: Any, match: str) -> None:
    obj = _valid_metadata_dict()
    mutate(obj)
    path = tmp_path / "metadata.jsonl"
    _write_bad_line(path, obj)
    with pytest.raises(StoreError, match=match):
        read_metadata(path)


def test_read_metadata_rejects_invalid_json_and_non_object(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    _write_bad_line(path, "{oops")
    with pytest.raises(StoreError, match=r"metadata\.jsonl:1"):
        read_metadata(path)

    _write_bad_line(path, ["not", "object"])
    with pytest.raises(StoreError, match="JSON-объект"):
        read_metadata(path)


def test_build_index_does_not_use_real_embedder_on_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверка, что при готовом индексе не вызывается Embedder.from_config."""
    corpus = _write_corpus(tmp_path / "corpus")
    indexes = tmp_path / "indexes"
    cfg = _make_cfg(corpus)
    first = build_index(cfg, indexes_dir=indexes, embedder=FakeEmbedder())  # type: ignore[arg-type]

    def forbidden(cls: type[Embedder], cfg: Any) -> Embedder:
        raise AssertionError("Embedder.from_config не должен вызываться при готовом индексе")

    monkeypatch.setattr(Embedder, "from_config", classmethod(forbidden))
    second = build_index(cfg, indexes_dir=indexes)
    assert second.reused is True
    assert second.key == first.key
    assert second.manifest == first.manifest
