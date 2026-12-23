"""Тесты эмбеддингов: устройство, префикс запроса, норма, детерминизм и кэш."""

from __future__ import annotations

import hashlib
import os
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from progit_assistant.config import EmbeddingConfig, load_config
from progit_assistant.indexing import (
    DEFAULT_CACHE_PATH,
    MAX_SEQ_LENGTH,
    QUERY_INSTRUCTION,
    Embedder,
    EmbeddingError,
)
from progit_assistant.indexing import embeddings as embeddings_module
from progit_assistant.indexing.embeddings import (
    load_sentence_transformer,
    resolve_device,
    resolve_model_source,
    text_hash,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "base.yaml"
LOCAL_CONFIG = ROOT / "configs" / "local.yaml"


def _configured_real_model() -> str | None:
    override = os.environ.get("PROGIT_TEST_EMBEDDING_MODEL")
    if override:
        return override
    config_path = LOCAL_CONFIG if LOCAL_CONFIG.is_file() else BASE_CONFIG
    model = load_config(config_path).embedding.model
    if Path(model).expanduser().is_dir():
        return model
    return None


REAL_MODEL = _configured_real_model()


class FakeEncoder:
    """Детерминированный дублёр SentenceTransformer без загрузки модели."""

    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension
        self.max_seq_length = 32768
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.normalize_flags: list[bool] = []
        self.show_progress_flags: list[bool] = []

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        assert not isinstance(sentences, (str, bytes))
        assert convert_to_numpy is True
        texts = list(sentences)
        self.calls.append(texts)
        self.batch_sizes.append(batch_size)
        self.normalize_flags.append(normalize_embeddings)
        self.show_progress_flags.append(show_progress_bar)

        vectors: list[np.ndarray] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            # Намеренно не единичная длина: Embedder обязан нормализовать сам.
            vectors.append(rng.standard_normal(self.dimension).astype(np.float32) * 3.0)
        if not vectors:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack(vectors)


# --- Устройство и путь к модели ----------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_resolve_device_explicit(device: str) -> None:
    assert resolve_device(device) == device


def test_resolve_device_rejects_unknown() -> None:
    with pytest.raises(EmbeddingError, match="embedding.device"):
        resolve_device("tpu")


def _install_fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda: bool = False,
    mps: bool | None = False,
) -> None:
    backends = SimpleNamespace()
    if mps is not None:
        backends.mps = SimpleNamespace(is_available=lambda: mps)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=backends,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, False, "cuda"),
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
        (False, None, "cpu"),
    ],
)
def test_resolve_device_auto(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    mps: bool | None,
    expected: str,
) -> None:
    _install_fake_torch(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device("auto") == expected


def test_resolve_model_source_local_dir_vs_hf_id(tmp_path: Path) -> None:
    local = tmp_path / "Qwen3-Embedding-0.6B"
    local.mkdir()
    assert resolve_model_source(local) == str(local.resolve())
    assert resolve_model_source(str(local)) == str(local.resolve())
    assert resolve_model_source("Qwen/Qwen3-Embedding-0.6B") == "Qwen/Qwen3-Embedding-0.6B"
    assert resolve_model_source("org/model-v1") == "org/model-v1"


def test_resolve_model_source_missing_local_path_has_hint(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingError, match="не найдена") as info:
        resolve_model_source(tmp_path / "missing-model")
    message = str(info.value)
    assert "hf download" in message
    assert "Qwen/Qwen3-Embedding-0.6B" in message

    with pytest.raises(EmbeddingError, match="не найдена"):
        resolve_model_source("E:/definitely-missing-model")


@pytest.mark.parametrize("model", ["", "   "])
def test_resolve_model_source_rejects_empty(model: str) -> None:
    with pytest.raises(EmbeddingError, match="embedding.model"):
        resolve_model_source(model)


def test_load_sentence_transformer_configures_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    created: list[Any] = []

    class StubModel:
        def __init__(
            self,
            source: str,
            *,
            device: str | None = None,
            local_files_only: bool = False,
            model_kwargs: dict[str, Any] | None = None,
        ) -> None:
            self.source = source
            self.device = device
            self.local_files_only = local_files_only
            self.model_kwargs = model_kwargs or {}
            self.max_seq_length = 32768
            created.append(self)

    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = StubModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)

    hf_model = load_sentence_transformer("Qwen/Qwen3-Embedding-0.6B", "cpu")
    assert hf_model.source == "Qwen/Qwen3-Embedding-0.6B"
    assert hf_model.device == "cpu"
    assert hf_model.local_files_only is False
    assert hf_model.max_seq_length == MAX_SEQ_LENGTH
    assert hf_model.model_kwargs["dtype"] is not None

    local_dir = tmp_path / "local-model"
    local_dir.mkdir()
    local_model = load_sentence_transformer(str(local_dir), "cuda", max_seq_length=384)
    assert local_model.source == str(local_dir)
    assert local_model.device == "cuda"
    assert local_model.local_files_only is True
    assert local_model.max_seq_length == 384
    assert local_model.model_kwargs == {}
    assert len(created) == 2


def test_load_sentence_transformer_error_has_download_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise OSError("not found")

    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = FailingModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)

    with pytest.raises(EmbeddingError, match="Не удалось загрузить модель") as info:
        load_sentence_transformer("Qwen/Qwen3-Embedding-0.6B", "cpu")
    assert "hf download" in str(info.value)
    assert isinstance(info.value.__cause__, OSError)


def test_load_sentence_transformer_cuda_unavailable_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("Torch not compiled with CUDA enabled")

    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = FailingModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    _install_fake_torch(monkeypatch, cuda=False, mps=False)

    with pytest.raises(EmbeddingError) as info:
        load_sentence_transformer("Qwen/Qwen3-Embedding-0.6B", "cuda")
    message = str(info.value)
    assert "--torch-backend" in message
    assert "device: auto/cpu" in message
    assert "hf download" not in message


def test_load_sentence_transformer_mps_unavailable_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("MPS backend is unavailable")

    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = FailingModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    _install_fake_torch(monkeypatch, cuda=False, mps=False)

    with pytest.raises(EmbeddingError, match="Apple Silicon"):
        load_sentence_transformer("Qwen/Qwen3-Embedding-0.6B", "mps")


# --- Конфигурация Embedder ---------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"max_seq_length": 0},
        {"max_seq_length": -5},
        {"max_seq_length": True},
        {"device": "gpu"},
        {"model": ""},
        {"model": "   "},
    ],
)
def test_embedder_rejects_invalid_parameters(
    tmp_path: Path,
    kwargs: dict[str, object],
) -> None:
    params: dict[str, object] = {
        "model": "fake/model",
        "device": "cpu",
        "cache_path": tmp_path / "cache.sqlite3",
        "encoder": FakeEncoder(),
        **kwargs,
    }
    with pytest.raises(EmbeddingError):
        Embedder(**params)  # type: ignore[arg-type]


def test_from_config_uses_embedding_section(tmp_path: Path) -> None:
    cfg = EmbeddingConfig(model="fake/model", device="cpu", batch_size=4)
    fake = FakeEncoder()
    embedder = Embedder.from_config(
        cfg,
        cache_path=tmp_path / "cache.sqlite3",
        encoder=fake,
    )
    assert embedder.model == "fake/model"
    assert embedder.source == "fake/model"
    assert embedder.device == "cpu"
    assert embedder.batch_size == 4
    assert embedder.max_seq_length == MAX_SEQ_LENGTH
    assert embedder.cache_path == tmp_path / "cache.sqlite3"

    embedder.encode_documents(["Текст."])
    assert fake.batch_sizes == [4]
    assert fake.normalize_flags == [True]
    assert fake.show_progress_flags == [False]


def test_default_cache_path_and_disabled_cache(tmp_path: Path) -> None:
    default_embedder = Embedder("fake/model", device="cpu", encoder=FakeEncoder())
    assert default_embedder.cache_path == DEFAULT_CACHE_PATH
    assert DEFAULT_CACHE_PATH.parts[-3:] == ("artifacts", "cache", "embeddings.sqlite3")

    disabled = Embedder(
        "fake/model",
        device="cpu",
        cache_path=None,
        encoder=FakeEncoder(),
    )
    assert disabled.cache_path is None
    disabled.encode_documents(["Текст."])
    assert not (tmp_path / "cache.sqlite3").exists()


def test_model_is_loaded_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, int]] = []

    def fake_loader(source: str, device: str, max_seq_length: int) -> FakeEncoder:
        calls.append((source, device, max_seq_length))
        return FakeEncoder(dimension=10)

    monkeypatch.setattr(embeddings_module, "load_sentence_transformer", fake_loader)
    embedder = Embedder("fake/model", device="cpu", cache_path=None)
    assert calls == []

    vectors = embedder.encode_documents(["Текст."])
    assert vectors.shape == (1, 10)
    assert calls == [("fake/model", "cpu", 512)]
    assert embedder.dimension == 10
    assert len(calls) == 1


# --- Документы, запросы, норма и детерминизм ---------------------------------


def test_encode_documents_dimension_norm_determinism(tmp_path: Path) -> None:
    texts = [
        "Git хранит снимки файлов и историю изменений.",
        "Ветка в Git — это легковесный указатель на коммит.",
        "Git хранит снимки файлов и историю изменений.",
    ]
    fake = FakeEncoder(dimension=12)
    cache_path = tmp_path / "cache.sqlite3"
    embedder = Embedder(
        "fake/model",
        device="cpu",
        batch_size=2,
        cache_path=cache_path,
        encoder=fake,
    )

    first = embedder.encode_documents(texts)
    assert first.shape == (3, 12)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)
    assert np.array_equal(first[0], first[2])  # дубликат текста
    assert fake.calls == [texts[:2]]  # каждый уникальный текст закодирован один раз
    assert fake.batch_sizes == [2]
    assert fake.normalize_flags == [True]

    second = embedder.encode_documents(texts)
    assert np.array_equal(first, second)
    assert len(fake.calls) == 1  # повторный вызов взят из кэша
    assert embedder.dimension == 12

    fresh = Embedder(
        "fake/model",
        device="cpu",
        batch_size=2,
        cache_path=None,
        encoder=FakeEncoder(dimension=12),
    )
    third = fresh.encode_documents(texts)
    assert np.array_equal(first, third)

    single = embedder.encode_documents(["Один документ."])
    assert single.shape == (1, 12)
    assert np.isclose(np.linalg.norm(single[0]), 1.0, atol=1e-6)


def test_encode_queries_applies_instruct_prefix() -> None:
    fake = FakeEncoder()
    embedder = Embedder("fake/model", device="cpu", cache_path=None, encoder=fake)
    question = "Как отменить уже отправленный коммит?"

    query_vector = embedder.encode_query(f"  {question}  ")
    assert query_vector.shape == (8,)
    assert query_vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(query_vector), 1.0, atol=1e-6)
    assert fake.calls == [[QUERY_INSTRUCTION + question]]
    assert QUERY_INSTRUCTION.endswith("Query: ")

    document_vector = embedder.encode_documents([question])[0]
    assert fake.calls[-1] == [question]  # документы без instruct-префикса
    assert not np.allclose(document_vector, query_vector)

    batch = embedder.encode_queries(["Первый вопрос?", question])
    assert batch.shape == (2, 8)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-6)
    assert fake.calls[-1] == [
        QUERY_INSTRUCTION + "Первый вопрос?",
        QUERY_INSTRUCTION + question,
    ]
    assert np.array_equal(batch[1], query_vector)

    repeated = embedder.encode_query(question)
    assert np.array_equal(repeated, query_vector)
    assert len(fake.calls) == 4


def test_empty_sequences_return_empty_matrix(tmp_path: Path) -> None:
    fake = FakeEncoder(dimension=6)
    cache_path = tmp_path / "cache.sqlite3"
    embedder = Embedder(
        "fake/model",
        device="cpu",
        cache_path=cache_path,
        encoder=fake,
    )

    documents = embedder.encode_documents([])
    queries = embedder.encode_queries([])
    assert documents.shape == (0, 6)
    assert queries.shape == (0, 6)
    assert documents.dtype == queries.dtype == np.float32
    assert fake.calls == []
    assert not cache_path.exists()


@pytest.mark.parametrize(
    "texts",
    [[""], ["   \n\t"], ["нормальный", " "], "одна строка", [123], None],
)
def test_encode_documents_rejects_bad_inputs(texts: object) -> None:
    fake = FakeEncoder()
    embedder = Embedder("fake/model", device="cpu", cache_path=None, encoder=fake)
    with pytest.raises(EmbeddingError):
        embedder.encode_documents(texts)  # type: ignore[arg-type]
    assert fake.calls == []


@pytest.mark.parametrize("query", ["", "   ", 123, None])
def test_encode_query_rejects_bad_input(query: object) -> None:
    fake = FakeEncoder()
    embedder = Embedder("fake/model", device="cpu", cache_path=None, encoder=fake)
    with pytest.raises(EmbeddingError):
        embedder.encode_query(query)  # type: ignore[arg-type]
    with pytest.raises(EmbeddingError):
        embedder.encode_queries([query])  # type: ignore[list-item]
    assert fake.calls == []


# --- Кэш по хэшу текста ------------------------------------------------------


def test_text_hash_is_sha256_utf8() -> None:
    text = "Отмена коммита"
    assert text_hash(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert text_hash(text) != text_hash(text + " ")
    assert len(text_hash(text)) == 64


def test_cache_reuses_vectors_between_instances_and_for_partial_texts(tmp_path: Path) -> None:
    cache_path = tmp_path / "artifacts" / "emb.sqlite3"
    texts = ["Первый текст.", "Второй текст.", "Третий текст."]

    fake1 = FakeEncoder()
    first_embedder = Embedder(
        "fake/model",
        device="cpu",
        batch_size=2,
        cache_path=cache_path,
        encoder=fake1,
    )
    first = first_embedder.encode_documents(texts[:2])
    assert fake1.calls == [texts[:2]]
    assert cache_path.is_file()
    assert np.array_equal(first_embedder.encode_documents(texts[:2]), first)
    assert len(fake1.calls) == 1

    fake2 = FakeEncoder()
    second_embedder = Embedder(
        "fake/model",
        device="cpu",
        batch_size=2,
        cache_path=cache_path,
        encoder=fake2,
    )
    partial = second_embedder.encode_documents([texts[1], texts[2]])
    assert fake2.calls == [[texts[2]]]  # второй текст взят из кэша
    assert np.array_equal(partial[0], first[1])
    assert np.allclose(np.linalg.norm(partial, axis=1), 1.0, atol=1e-6)

    full = second_embedder.encode_documents(texts)
    assert fake2.calls == [[texts[2]]]  # остальные уже в кэше
    assert np.allclose(full[:2], first)
    assert np.array_equal(full[2], partial[1])

    # Кэш разделён по модели: другой source не читает чужие векторы.
    fake3 = FakeEncoder(dimension=4)
    other = Embedder(
        "fake/other",
        device="cpu",
        cache_path=cache_path,
        encoder=fake3,
    )
    other_first = other.encode_documents([texts[0]])
    assert other_first.shape == (1, 4)
    assert fake3.calls == [[texts[0]]]
    assert np.array_equal(other.encode_documents([texts[0]]), other_first)
    assert len(fake3.calls) == 1

    # Запись с другой размерностью под тем же source пересчитывается, а не падает.
    fake4 = FakeEncoder(dimension=5)
    resized = Embedder(
        "fake/model",
        device="cpu",
        cache_path=cache_path,
        encoder=fake4,
    )
    resized_vectors = resized.encode_documents([texts[0]])
    assert resized_vectors.shape == (1, 5)
    assert fake4.calls == [[texts[0]]]


def test_cached_query_is_separate_from_document(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.sqlite3"
    fake = FakeEncoder()
    embedder = Embedder(
        "fake/model",
        device="cpu",
        cache_path=cache_path,
        encoder=fake,
    )
    question = "Что такое индекс?"

    document = embedder.encode_documents([question])[0]
    query = embedder.encode_query(question)
    assert len(fake.calls) == 2
    assert not np.allclose(document, query)

    assert np.array_equal(embedder.encode_query(question), query)
    assert np.array_equal(embedder.encode_documents([question])[0], document)
    assert len(fake.calls) == 2


def test_corrupted_cache_raises_clear_error(tmp_path: Path) -> None:
    cache_path = tmp_path / "bad.sqlite3"
    cache_path.write_text("это не база sqlite", encoding="utf-8")
    embedder = Embedder(
        "fake/model",
        device="cpu",
        cache_path=cache_path,
        encoder=FakeEncoder(),
    )
    with pytest.raises(EmbeddingError, match="кэша эмбеддингов"):
        embedder.encode_documents(["Текст."])


# --- Smoke на реальной модели Qwen3-Embedding-0.6B ---------------------------


@pytest.mark.skipif(
    REAL_MODEL is None,
    reason=(
        "модель эмбеддингов не найдена локально: укажите путь в configs/base.yaml "
        "или переменную PROGIT_TEST_EMBEDDING_MODEL"
    ),
)
def test_real_qwen_embedding_dimension_norm_determinism() -> None:
    assert REAL_MODEL is not None
    embedder = Embedder(REAL_MODEL, device="cpu", batch_size=2, cache_path=None)
    documents = [
        "Чтобы отменить уже отправленный коммит, используйте git revert <commit>.",
        "Слияние веток выполняет команда git merge <branch>.",
        "Файл конфигурации Git находится в каталоге .git/config.",
    ]

    first = embedder.encode_documents(documents)
    assert embedder.dimension == 1024
    assert first.shape == (3, 1024)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)

    second = embedder.encode_documents(documents)
    assert np.allclose(first, second, atol=1e-5)

    query = embedder.encode_query("Как отменить уже отправленный коммит?")
    assert query.shape == (1024,)
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-5)
    scores = first @ query
    assert scores[0] > scores[1] + 0.05
    assert scores[0] > scores[2] + 0.05
