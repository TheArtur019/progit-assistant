"""Хранилище индексов: ключ кэша, manifest, метаданные и сборка (этап M2.2).

Артефакт одного индекса лежит в ``artifacts/indexes/<hash>/``:

* ``faiss.index`` — точный FAISS ``IndexFlatIP`` по нормализованным векторам;
* ``bm25.pkl`` — сериализованный BM25-индекс;
* ``metadata.jsonl`` — чанки в порядке векторов/документов;
* ``manifest.json`` — параметры конфига, хэш корпуса, модель и счётчики.

Ключ кэша зависит только от содержимого корпуса, настроек чанкинга и имени модели
эмбеддингов. Повторный ``rag index`` с готовым индексом не загружает модель и не
считает эмбеддинги; при изменении чанкинга или корпуса создаётся новый каталог, а
SQLite-кэш эмбеддингов переиспользует совпавшие тексты.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from progit_assistant.chunking import Chunk, chunk_sections
from progit_assistant.config import ChunkingConfig, Config, config_to_dict
from progit_assistant.indexing.bm25_index import BM25Error, BM25Index
from progit_assistant.indexing.embeddings import MAX_SEQ_LENGTH, Embedder
from progit_assistant.indexing.faiss_index import FaissError, FaissIndex
from progit_assistant.ingest.asciidoc import parse_corpus

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_INDEXES_DIR",
    "FAISS_FILENAME",
    "MANIFEST_FILENAME",
    "METADATA_FILENAME",
    "BM25_FILENAME",
    "SCHEMA_VERSION",
    "IndexBuildResult",
    "LoadedIndex",
    "StoreError",
    "build_index",
    "compute_corpus_hash",
    "compute_index_key",
    "compute_index_key_for_config",
    "index_directory",
    "iter_corpus_files",
    "load_index",
    "load_index_for_config",
    "read_manifest",
    "read_metadata",
    "resolve_corpus_path",
    "write_manifest",
    "write_metadata",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDEXES_DIR = PROJECT_ROOT / "artifacts" / "indexes"

SCHEMA_VERSION = 1
FAISS_FILENAME = "faiss.index"
BM25_FILENAME = "bm25.pkl"
METADATA_FILENAME = "metadata.jsonl"
MANIFEST_FILENAME = "manifest.json"

_ARTIFACTS = {
    "faiss": FAISS_FILENAME,
    "bm25": BM25_FILENAME,
    "metadata": METADATA_FILENAME,
}
_METADATA_FIELDS = (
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
)
_METADATA_STR_FIELDS = (
    "chunk_id",
    "section_id",
    "text",
    "source_file",
    "chapter",
    "section",
    "subsection",
)
_METADATA_INT_FIELDS = ("chunk_index", "n_chunks_in_section")


class StoreError(RuntimeError):
    """Ошибка корпуса, ключа индекса, manifest или метаданных."""


def resolve_corpus_path(value: str | Path, cwd: Path | None = None) -> Path:
    """Найти каталог корпуса из конфига: абсолютный, от cwd или от корня проекта."""
    raw = str(value).strip()
    if not raw:
        raise StoreError("corpus.path: пустой путь к корпусу")
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    base = Path(cwd) if cwd is not None else Path.cwd()
    candidate = base / path
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / path).resolve()


def iter_corpus_files(
    corpus_root: str | Path,
    include: Sequence[str] = ("*.asc",),
) -> list[Path]:
    """Найти файлы корпуса по маскам ``include`` в стабильном порядке."""
    root = Path(corpus_root)
    if not root.is_dir():
        raise StoreError(
            f"Каталог корпуса не найден: {root}. "
            "Скачайте корпус: `uv run python scripts/fetch_corpus.py`."
        )
    if isinstance(include, (str, bytes)) or not isinstance(include, Sequence):
        raise StoreError("corpus.include: ожидается список масок файлов")
    patterns = [pattern for pattern in include if isinstance(pattern, str) and pattern.strip()]
    if not patterns or len(patterns) != len(include):
        raise StoreError("corpus.include: нужен непустой список непустых масок файлов")

    root_resolved = root.resolve()
    matches: dict[str, Path] = {}
    try:
        for pattern in patterns:
            for path in root_resolved.rglob(pattern):
                if not path.is_file():
                    continue
                rel = path.resolve().relative_to(root_resolved).as_posix()
                matches[rel] = path.resolve()
    except (OSError, ValueError) as exc:
        raise StoreError(f"Ошибка обхода каталога корпуса {root}: {exc}") from exc

    if not matches:
        raise StoreError(f"В каталоге корпуса {root} нет файлов по маскам {patterns}")
    return [matches[rel] for rel in sorted(matches)]


def compute_corpus_hash(
    corpus_root: str | Path,
    include: Sequence[str] = ("*.asc",),
    *,
    files: Sequence[Path] | None = None,
) -> str:
    """SHA-256 содержимого файлов корпуса (с относительными путями).

    Учитывается и путь файла в корпусе, и его байты: переименование или правка
    любого включённого файла меняет хэш и, следовательно, ключ индекса.
    """
    root = Path(corpus_root).resolve()
    selected = list(files) if files is not None else iter_corpus_files(root, include)
    if not selected:
        raise StoreError(f"В каталоге корпуса {root} нет файлов для индексации")

    root_resolved = root.resolve()
    try:
        resolved_files = sorted(
            (Path(path).resolve() for path in selected),
            key=lambda path: path.relative_to(root_resolved).as_posix(),
        )
    except (OSError, ValueError) as exc:
        raise StoreError(f"Файл корпуса вне каталога {root}: {exc}") from exc

    digest = hashlib.sha256()
    for path in resolved_files:
        rel = path.relative_to(root_resolved).as_posix().encode("utf-8")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise StoreError(f"Не удалось прочитать файл корпуса {path}: {exc}") from exc
        digest.update(len(rel).to_bytes(8, "big"))
        digest.update(rel)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def compute_index_key(
    corpus_hash: str,
    chunking: ChunkingConfig,
    embedding_model: str,
) -> str:
    """Ключ кэша индекса: SHA-256(корпус + чанкинг + модель), первые 16 hex."""
    if not isinstance(corpus_hash, str) or not corpus_hash.strip():
        raise StoreError("compute_index_key: пустой хэш корпуса")
    model = str(embedding_model).strip()
    if not model:
        raise StoreError("compute_index_key: пустая модель эмбеддингов")
    if not isinstance(chunking, ChunkingConfig):
        raise StoreError("compute_index_key: ожидается ChunkingConfig")
    payload = {
        "corpus": corpus_hash.strip(),
        "chunking": {
            "strategy": chunking.strategy,
            "size": chunking.size,
            "overlap": chunking.overlap,
        },
        "embedding_model": model,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def index_directory(indexes_dir: str | Path, key: str) -> Path:
    """Каталог индекса для ключа ``key`` внутри ``indexes_dir``."""
    if not isinstance(key, str) or not key.strip():
        raise StoreError("index_directory: пустой ключ индекса")
    return Path(indexes_dir) / key


def _chunk_from_dict(obj: Any, source: Path, line_no: int) -> Chunk:
    where = f"{source}:{line_no}"
    if not isinstance(obj, dict):
        raise StoreError(f"{where}: ожидается JSON-объект чанка")
    expected = set(_METADATA_FIELDS)
    actual = set(obj)
    if actual != expected:
        missing = ", ".join(sorted(expected - actual))
        extra = ", ".join(sorted(actual - expected))
        details: list[str] = []
        if missing:
            details.append(f"нет полей: {missing}")
        if extra:
            details.append(f"лишние поля: {extra}")
        raise StoreError(f"{where}: неверный набор полей чанка ({'; '.join(details)})")

    for name in _METADATA_STR_FIELDS:
        if not isinstance(obj[name], str):
            raise StoreError(
                f"{where}: поле {name} должно быть строкой, получено {type(obj[name]).__name__}"
            )
    for name in _METADATA_INT_FIELDS:
        value = obj[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise StoreError(f"{where}: поле {name} должно быть целым числом")
    anchor = obj["anchor"]
    if anchor is not None and not isinstance(anchor, str):
        raise StoreError(f"{where}: поле anchor должно быть строкой или null")

    if not obj["chunk_id"].strip() or not obj["section_id"].strip():
        raise StoreError(f"{where}: пустой chunk_id или section_id")
    if not obj["text"].strip():
        raise StoreError(f"{where}: пустой text чанка")
    chunk_index = obj["chunk_index"]
    n_chunks = obj["n_chunks_in_section"]
    if chunk_index < 0 or n_chunks <= 0 or chunk_index >= n_chunks:
        raise StoreError(f"{where}: некорректные chunk_index/n_chunks_in_section")

    return Chunk(
        chunk_id=obj["chunk_id"],
        section_id=obj["section_id"],
        text=obj["text"],
        source_file=obj["source_file"],
        chapter=obj["chapter"],
        section=obj["section"],
        subsection=obj["subsection"],
        anchor=anchor,
        chunk_index=chunk_index,
        n_chunks_in_section=n_chunks,
    )


def write_metadata(path: str | Path, chunks: Sequence[Chunk]) -> None:
    """Записать метаданные чанков в JSONL (по одному объекту на строку)."""
    target = Path(path)
    lines: list[str] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, Chunk):
            raise StoreError(f"metadata[{index}]: ожидается Chunk")
        if not chunk.text.strip():
            raise StoreError(f"metadata[{index}]: пустой text чанка")
        lines.append(json.dumps(chunk.to_dict(), ensure_ascii=False, separators=(",", ":")))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    except OSError as exc:
        raise StoreError(f"Не удалось записать метаданные {target}: {exc}") from exc


def read_metadata(path: str | Path) -> list[Chunk]:
    """Прочитать и провалидировать ``metadata.jsonl``."""
    source = Path(path)
    if not source.is_file():
        raise StoreError(f"Файл метаданных не найден: {source}")
    chunks: list[Chunk] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise StoreError(
                        f"{source}:{line_no}: некорректный JSON метаданных: {exc}"
                    ) from exc
                chunks.append(_chunk_from_dict(obj, source, line_no))
    except (OSError, UnicodeDecodeError) as exc:
        raise StoreError(f"Не удалось прочитать метаданные {source}: {exc}") from exc
    return chunks


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Записать ``manifest.json`` в детерминированном виде."""
    if not isinstance(manifest, Mapping):
        raise StoreError("manifest: ожидается словарь")
    target = Path(path)
    try:
        text = json.dumps(dict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        raise StoreError(f"Не удалось записать manifest {target}: {exc}") from exc


def read_manifest(path: str | Path) -> dict[str, Any]:
    """Прочитать ``manifest.json`` как JSON-объект."""
    source = Path(path)
    if not source.is_file():
        raise StoreError(f"Файл manifest не найден: {source}")
    try:
        raw = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise StoreError(f"Не удалось прочитать manifest {source}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StoreError(f"Некорректный JSON в manifest {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise StoreError(f"manifest {source}: ожидается JSON-объект")
    return data


@dataclass(frozen=True)
class LoadedIndex:
    """Загруженные артефакты индекса и его манифест."""

    key: str
    directory: Path
    manifest: dict[str, Any]
    chunks: list[Chunk]
    faiss: FaissIndex
    bm25: BM25Index


@dataclass(frozen=True)
class IndexBuildResult:
    """Результат ``build_index``: путь, манифест и признак переиспользования."""

    key: str
    directory: Path
    manifest: dict[str, Any]
    n_chunks: int
    n_sections: int
    dimension: int
    reused: bool


def _manifest_counts(manifest: dict[str, Any], directory: Path) -> dict[str, int]:
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise StoreError(f"manifest индекса {directory}: отсутствует секция counts")
    result: dict[str, int] = {}
    for name, minimum in (("files", 1), ("sections", 0), ("chunks", 1), ("dimension", 1)):
        value = counts.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise StoreError(f"manifest индекса {directory}: некорректное counts.{name}")
        result[name] = value
    return result


def load_index(
    directory: str | Path,
    *,
    expected_key: str | None = None,
) -> LoadedIndex:
    """Загрузить и согласованно проверить все артефакты индекса."""
    index_dir = Path(directory)
    manifest_path = index_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise StoreError(
            f"Индекс не найден: {index_dir} (нет {MANIFEST_FILENAME}). "
            "Соберите его: `uv run rag index --config <конфиг>`."
        )
    manifest = read_manifest(manifest_path)

    schema = manifest.get("schema_version")
    if schema != SCHEMA_VERSION:
        raise StoreError(
            f"Индекс {index_dir} имеет версию схемы {schema!r}, ожидается {SCHEMA_VERSION}; "
            "пересоберите индекс."
        )
    key = manifest.get("key")
    if not isinstance(key, str) or not key.strip():
        raise StoreError(f"manifest индекса {index_dir}: отсутствует key")
    if expected_key is not None and key != expected_key:
        raise StoreError(
            f"Индекс {index_dir} имеет ключ {key!r}, ожидался {expected_key!r}; "
            "пересоберите индекс."
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or any(
        artifacts.get(name) != filename for name, filename in _ARTIFACTS.items()
    ):
        raise StoreError(f"manifest индекса {index_dir}: некорректная секция artifacts")
    counts = _manifest_counts(manifest, index_dir)

    chunks = read_metadata(index_dir / METADATA_FILENAME)
    if len(chunks) != counts["chunks"]:
        raise StoreError(
            f"Индекс {index_dir}: в metadata {len(chunks)} чанков, "
            f"а в manifest указано {counts['chunks']}"
        )
    faiss_index = FaissIndex.load(index_dir / FAISS_FILENAME)
    bm25_index = BM25Index.load(index_dir / BM25_FILENAME)
    if faiss_index.count != len(chunks):
        raise StoreError(
            f"Индекс {index_dir}: в FAISS {faiss_index.count} векторов, "
            f"а в metadata {len(chunks)} чанков"
        )
    if bm25_index.count != len(chunks):
        raise StoreError(
            f"Индекс {index_dir}: в BM25 {bm25_index.count} документов, "
            f"а в metadata {len(chunks)} чанков"
        )
    if faiss_index.dimension != counts["dimension"]:
        raise StoreError(
            f"Индекс {index_dir}: размерность FAISS {faiss_index.dimension} "
            f"не совпадает с manifest ({counts['dimension']})"
        )
    return LoadedIndex(
        key=key,
        directory=index_dir,
        manifest=manifest,
        chunks=chunks,
        faiss=faiss_index,
        bm25=bm25_index,
    )


def compute_index_key_for_config(cfg: Config, *, cwd: Path | None = None) -> str:
    """Вычислить ключ индекса по конфигу без загрузки модели эмбеддингов."""
    corpus_root = resolve_corpus_path(cfg.corpus.path, cwd)
    if not corpus_root.is_dir():
        raise StoreError(
            f"Каталог корпуса не найден: {corpus_root}. "
            "Скачайте корпус: `uv run python scripts/fetch_corpus.py`."
        )
    files = iter_corpus_files(corpus_root, cfg.corpus.include)
    corpus_hash = compute_corpus_hash(corpus_root, cfg.corpus.include, files=files)
    return compute_index_key(corpus_hash, cfg.chunking, cfg.embedding.model)


def load_index_for_config(
    cfg: Config,
    *,
    indexes_dir: str | Path = DEFAULT_INDEXES_DIR,
    cwd: Path | None = None,
) -> LoadedIndex:
    """Загрузить готовый индекс, соответствующий конфигу (без сборки)."""
    key = compute_index_key_for_config(cfg, cwd=cwd)
    directory = index_directory(indexes_dir, key)
    if not (directory / MANIFEST_FILENAME).is_file():
        raise StoreError(
            f"Индекс для конфига не найден: {directory} (ключ {key}). "
            "Постройте его: `uv run rag index --config <путь_к_конфигу>`."
        )
    return load_index(directory, expected_key=key)


def build_index(
    cfg: Config,
    *,
    indexes_dir: str | Path = DEFAULT_INDEXES_DIR,
    cwd: Path | None = None,
    embedder: Embedder | None = None,
    force: bool = False,
) -> IndexBuildResult:
    """Построить индекс по конфигу или переиспользовать готовый из кэша."""
    corpus_root = resolve_corpus_path(cfg.corpus.path, cwd)
    if not corpus_root.is_dir():
        raise StoreError(
            f"Каталог корпуса не найден: {corpus_root}. "
            "Скачайте корпус: `uv run python scripts/fetch_corpus.py`."
        )
    files = iter_corpus_files(corpus_root, cfg.corpus.include)
    corpus_hash = compute_corpus_hash(corpus_root, cfg.corpus.include, files=files)
    key = compute_index_key(corpus_hash, cfg.chunking, cfg.embedding.model)
    directory = index_directory(indexes_dir, key)

    if not force:
        manifest_exists = (directory / MANIFEST_FILENAME).exists()
        try:
            existing = load_index(directory, expected_key=key)
        except (StoreError, FaissError, BM25Error) as exc:
            if manifest_exists:
                logger.warning(
                    "Существующий индекс %s не прошёл проверку (%s) — пересобираю",
                    directory,
                    exc,
                )
        else:
            counts = _manifest_counts(existing.manifest, directory)
            return IndexBuildResult(
                key=key,
                directory=directory,
                manifest=existing.manifest,
                n_chunks=len(existing.chunks),
                n_sections=counts["sections"],
                dimension=existing.faiss.dimension,
                reused=True,
            )

    sections = parse_corpus(corpus_root)
    chunks = chunk_sections(
        sections,
        cfg.chunking.strategy,
        size=cfg.chunking.size,
        overlap=cfg.chunking.overlap,
    )
    if not chunks:
        raise StoreError("Чанкинг не дал ни одного чанка — проверьте корпус и настройки чанкинга")

    encoder = embedder if embedder is not None else Embedder.from_config(cfg.embedding)
    texts = [chunk.text for chunk in chunks]
    vectors = encoder.encode_documents(texts)
    if not hasattr(vectors, "shape") or len(vectors.shape) != 2 or vectors.shape[0] != len(chunks):
        raise StoreError(
            "Эмбеддер вернул массив неверной формы: "
            f"ожидалось ({len(chunks)}, dim), получено {getattr(vectors, 'shape', None)!r}"
        )

    faiss_index = FaissIndex.build(vectors)
    bm25_index = BM25Index.build(texts)
    dimension = faiss_index.dimension

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "key": key,
        "config": config_to_dict(cfg),
        "corpus": {
            "path": str(corpus_root),
            "include": list(cfg.corpus.include),
            "sha256": corpus_hash,
            "files": len(files),
            "sections": len(sections),
            "chunks": len(chunks),
        },
        "embedding": {
            "model": cfg.embedding.model,
            "source": str(getattr(encoder, "source", cfg.embedding.model)),
            "device": str(getattr(encoder, "device", cfg.embedding.device)),
            "batch_size": int(getattr(encoder, "batch_size", cfg.embedding.batch_size)),
            "max_seq_length": int(getattr(encoder, "max_seq_length", MAX_SEQ_LENGTH)),
            "dimension": dimension,
        },
        "counts": {
            "files": len(files),
            "sections": len(sections),
            "chunks": len(chunks),
            "dimension": dimension,
        },
        "artifacts": dict(_ARTIFACTS),
    }

    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / MANIFEST_FILENAME
    # Пока артефакты перезаписываются, манифеста быть не должно: неполный индекс
    # не должен выглядеть готовым для следующего запуска.
    manifest_path.unlink(missing_ok=True)
    faiss_index.save(directory / FAISS_FILENAME)
    bm25_index.save(directory / BM25_FILENAME)
    write_metadata(directory / METADATA_FILENAME, chunks)
    write_manifest(manifest_path, manifest)

    return IndexBuildResult(
        key=key,
        directory=directory,
        manifest=manifest,
        n_chunks=len(chunks),
        n_sections=len(sections),
        dimension=dimension,
        reused=False,
    )
