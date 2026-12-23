"""Эмбеддинги Qwen3-Embedding (этап M2.1).

Модель по умолчанию — ``Qwen/Qwen3-Embedding-0.6B`` через ``sentence-transformers``
(``max_seq_length=512``). Документы кодируются без префикса, запросы — с
instruct-префиксом Qwen3. Векторы приводятся к единичной L2-норме (float32),
чтобы косинус считался скалярным произведением через FAISS ``IndexFlatIP``.

Готовые векторы кэшируются в SQLite по SHA-256 текста (с учётом модели и
``max_seq_length``): при смене чанкинга совпавшие тексты не пересчитываются.
Для запросов хэшируется уже текст с instruct-префиксом, поэтому смена инструкции
не даёт устаревших векторов.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from progit_assistant.config import EmbeddingConfig

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_DEVICE = "auto"
DEFAULT_BATCH_SIZE = 32
MAX_SEQ_LENGTH = 512
DEVICES = ("auto", "cpu", "cuda", "mps")

# Instruct-префикс Qwen3 для запросов; документы кодируются без него.
# Пробел после «Query:» — часть формата Qwen3: префикс склеивается с вопросом.
QUERY_INSTRUCTION = (
    "Instruct: Given a question, retrieve passages from the Pro Git book "
    "that answer the question\nQuery: "
)

DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts" / "cache" / "embeddings.sqlite3"
)

_SQLITE_BATCH = 500
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, text_hash)
)
"""


class EmbeddingError(RuntimeError):
    """Ошибка загрузки модели, кодирования или кэша эмбеддингов."""


class Encoder(Protocol):
    """Минимальный интерфейс кодировщика (SentenceTransformer или дублёр в тестах)."""

    max_seq_length: int

    def get_embedding_dimension(self) -> int | None: ...

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> Any: ...


def resolve_device(device: str = DEFAULT_DEVICE) -> str:
    """Проверить устройство и раскрыть ``auto``: cuda → mps → cpu."""
    if device not in DEVICES:
        raise EmbeddingError(f"embedding.device: {device!r} не из {DEVICES}")
    if device != "auto":
        return device

    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_model_source(model: str | Path) -> str:
    """Разрешить ``embedding.model``: локальная папка или имя модели Hugging Face.

    Существующий каталог возвращается как абсолютный путь. Похожая на путь,
    но отсутствующая локальная папка даёт понятную ошибку с командой скачивания.
    Имя вида ``Qwen/Qwen3-Embedding-0.6B`` передаётся в sentence-transformers как есть.
    """
    raw = str(model).strip()
    if not raw:
        raise EmbeddingError("embedding.model: пустое имя или путь модели")

    path = Path(raw).expanduser()
    if path.is_dir():
        return str(path.resolve())

    looks_like_path = (
        path.is_absolute()
        or raw.startswith((".", "~"))
        or "\\" in raw
        or bool(re.match(r"^[A-Za-z]:[/\\]", raw))
    )
    if looks_like_path:
        raise EmbeddingError(
            f"Локальная модель не найдена: {path}. Скачайте её командой "
            f"`uv run hf download {DEFAULT_MODEL} --local-dir {path}` "
            "или укажите в embedding.model имя модели с Hugging Face."
        )
    return raw


def text_hash(text: str) -> str:
    """SHA-256 текста в UTF-8 — ключ кэша эмбеддингов."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _device_unavailable_hint(device: str) -> str:
    """Подсказка, если выбранное устройство недоступно в текущей сборке PyTorch."""
    if device not in ("cuda", "mps"):
        return ""
    try:
        import torch
    except ImportError:
        return " Не установлен PyTorch: выполните `uv sync` или укажите device: cpu."
    if device == "cuda":
        if torch.cuda.is_available():
            return ""
        return (
            " PyTorch не видит CUDA (установлена CPU-сборка или недоступен драйвер). "
            "Для NVIDIA установите CUDA-сборку: "
            '`uv pip install --reinstall --torch-backend=auto "torch==2.16.0"` '
            "и запускайте с `uv run --no-sync` "
            "(на macOS не нужно — там MPS через `uv sync`), либо укажите device: auto/cpu."
        )
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return ""
    return (
        " Устройство 'mps' доступно только на macOS с Apple Silicon; "
        "укажите device: auto (выберет cuda/mps/cpu) или device: cpu."
    )


def load_sentence_transformer(
    source: str,
    device: str,
    max_seq_length: int = MAX_SEQ_LENGTH,
) -> Encoder:
    """Загрузить SentenceTransformer из локальной папки или Hugging Face."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - зависимость есть в pyproject
        raise EmbeddingError("Не установлен sentence-transformers: выполните `uv sync`") from exc

    local_only = Path(source).is_dir()
    load_kwargs: dict[str, Any] = {"device": device, "local_files_only": local_only}
    if device == "cpu":
        # Qwen3-Embedding в конфиге размечен как bfloat16; на CPU без аппаратной
        # поддержки bf16 он считается заметно медленнее float32.
        try:
            import torch
        except ImportError:
            pass
        else:
            load_kwargs["model_kwargs"] = {"dtype": torch.float32}
    try:
        model = SentenceTransformer(source, **load_kwargs)
    except Exception as exc:
        device_hint = _device_unavailable_hint(device)
        if device_hint:
            hint = device_hint
        elif local_only:
            hint = f" Проверьте файлы локальной модели в {source}."
        else:
            hint = (
                f" Скачайте модель: `uv run hf download {source} --local-dir <папка>` "
                "и укажите путь в embedding.model."
            )
        raise EmbeddingError(
            f"Не удалось загрузить модель эмбеддингов {source!r}: {exc}.{hint}"
        ) from exc

    model.max_seq_length = max_seq_length
    return model


def _normalize_rows(vectors: Any) -> np.ndarray:
    """Привести матрицу векторов к float32 и единичной L2-норме строк."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise EmbeddingError(
            f"Ожидалась матрица эмбеддингов (n, dim), получено измерение {array.ndim}"
        )
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise EmbeddingError("Модель вернула нулевой или нечисловой эмбеддинг")
    return (array / norms).astype(np.float32, copy=False)


def _validate_texts(texts: Sequence[str], what: str) -> list[str]:
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise EmbeddingError(f"{what}: ожидается последовательность строк")
    result: list[str] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise EmbeddingError(
                f"{what}[{index}]: ожидается строка, получено {type(text).__name__}"
            )
        if not text.strip():
            raise EmbeddingError(f"{what}[{index}]: пустой текст")
        result.append(text)
    return result


class EmbeddingCache:
    """SQLite-кэш: ``(модель, sha256 текста) -> нормализованный float32-вектор``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.execute(_CREATE_TABLE_SQL)
        return conn

    def get_many(self, model: str, hashes: Sequence[str]) -> dict[str, np.ndarray]:
        """Вернуть найденные в кэше векторы по хэшам текстов."""
        unique = list(dict.fromkeys(hashes))
        if not unique:
            return {}
        result: dict[str, np.ndarray] = {}
        try:
            conn = self._connect()
            try:
                for start in range(0, len(unique), _SQLITE_BATCH):
                    batch = unique[start : start + _SQLITE_BATCH]
                    placeholders = ",".join("?" * len(batch))
                    rows = conn.execute(
                        "SELECT text_hash, dim, vector FROM embeddings "
                        f"WHERE model = ? AND text_hash IN ({placeholders})",
                        (model, *batch),
                    ).fetchall()
                    for digest, dim, blob in rows:
                        vector = np.frombuffer(blob, dtype="<f4")
                        if vector.shape == (dim,):
                            result[digest] = vector.astype(np.float32, copy=True)
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise EmbeddingError(f"Ошибка чтения кэша эмбеддингов {self.path}: {exc}") from exc
        return result

    def put_many(self, model: str, vectors: Mapping[str, np.ndarray]) -> None:
        """Сохранить/обновить эмбеддинги в кэше."""
        if not vectors:
            return
        rows: list[tuple[str, str, int, bytes]] = []
        for digest, vector in vectors.items():
            array = np.asarray(vector, dtype="<f4").reshape(-1)
            if array.size == 0:
                continue
            rows.append((model, digest, int(array.size), array.tobytes()))
        if not rows:
            return
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO embeddings (model, text_hash, dim, vector) "
                        "VALUES (?, ?, ?, ?)",
                        rows,
                    )
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise EmbeddingError(f"Ошибка записи кэша эмбеддингов {self.path}: {exc}") from exc


class Embedder:
    """Кодировщик запросов и документов Qwen3-Embedding с кэшем по хэшу текста."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        device: str = DEFAULT_DEVICE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_seq_length: int = MAX_SEQ_LENGTH,
        cache_path: str | Path | None = DEFAULT_CACHE_PATH,
        encoder: Encoder | None = None,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise EmbeddingError("embedding.batch_size: должно быть целым числом > 0")
        if (
            not isinstance(max_seq_length, int)
            or isinstance(max_seq_length, bool)
            or max_seq_length <= 0
        ):
            raise EmbeddingError("embedding.max_seq_length: должно быть целым числом > 0")

        self.model = str(model)
        self.source = resolve_model_source(model)
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.cache_key = f"{self.source}|max_seq_length={self.max_seq_length}"
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._encoder = encoder
        self._dimension: int | None = None

    @classmethod
    def from_config(cls, cfg: EmbeddingConfig, **kwargs: Any) -> Embedder:
        """Создать Embedder по секции ``embedding`` конфига."""
        return cls(
            cfg.model,
            device=cfg.device,
            batch_size=cfg.batch_size,
            **kwargs,
        )

    @property
    def dimension(self) -> int:
        """Размерность эмбеддингов (для Qwen3-Embedding-0.6B — 1024)."""
        return self._ensure_dimension(self._get_encoder())

    def _get_encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = load_sentence_transformer(
                self.source,
                self.device,
                self.max_seq_length,
            )
        return self._encoder

    def _ensure_dimension(self, encoder: Encoder) -> int:
        if self._dimension is not None:
            return self._dimension
        for method_name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            method = getattr(encoder, method_name, None)
            if callable(method):
                dim = method()
                if isinstance(dim, int) and dim > 0:
                    self._dimension = dim
                    return dim
        raise EmbeddingError("Не удалось определить размерность модели эмбеддингов")

    def _encode_with(self, encoder: Encoder, texts: list[str]) -> np.ndarray:
        try:
            raw = encoder.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Ошибка кодирования текстов моделью {self.source!r}: {exc}"
            ) from exc
        vectors = _normalize_rows(raw)
        if vectors.shape[0] != len(texts):
            raise EmbeddingError(f"Модель вернула {vectors.shape[0]} векторов вместо {len(texts)}")
        return vectors

    def _encode_prepared(self, inputs: list[str]) -> np.ndarray:
        encoder = self._get_encoder()
        dim = self._ensure_dimension(encoder)
        if not inputs:
            return np.empty((0, dim), dtype=np.float32)

        hashes = [text_hash(text) for text in inputs]
        unique_hashes = list(dict.fromkeys(hashes))
        cache = EmbeddingCache(self.cache_path) if self.cache_path is not None else None

        cached: dict[str, np.ndarray] = {}
        if cache is not None:
            cached = {
                digest: vector
                for digest, vector in cache.get_many(self.cache_key, unique_hashes).items()
                if vector.shape == (dim,)
            }
        missing_hashes = [digest for digest in unique_hashes if digest not in cached]

        if missing_hashes:
            text_by_hash: dict[str, str] = {}
            for digest, text in zip(hashes, inputs, strict=True):
                text_by_hash.setdefault(digest, text)
            computed = self._encode_with(
                encoder,
                [text_by_hash[digest] for digest in missing_hashes],
            )
            if computed.shape[1] != dim:
                raise EmbeddingError(f"Модель вернула размерность {computed.shape[1]} вместо {dim}")
            fresh = {digest: computed[i] for i, digest in enumerate(missing_hashes)}
            if cache is not None:
                cache.put_many(self.cache_key, fresh)
            cached.update(fresh)

        result = np.stack([cached[digest] for digest in hashes]).astype(np.float32, copy=False)
        return result

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Закодировать документы (без instruct-префикса): массив ``(n, dim)``."""
        prepared = _validate_texts(texts, "encode_documents")
        return self._encode_prepared(prepared)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Закодировать вопросы с instruct-префиксом: массив ``(n, dim)``."""
        prepared = _validate_texts(queries, "encode_queries")
        prefixed = [QUERY_INSTRUCTION + query.strip() for query in prepared]
        return self._encode_prepared(prefixed)

    def encode_query(self, query: str) -> np.ndarray:
        """Закодировать один вопрос с instruct-префиксом: вектор ``(dim,)``."""
        if not isinstance(query, str):
            raise EmbeddingError(f"encode_query: ожидается строка, получено {type(query).__name__}")
        return self.encode_queries([query])[0]
