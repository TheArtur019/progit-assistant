"""Тесты Streamlit-демо (M3): подсветка, выбор конфига/индекса, запуск без Ollama."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from progit_assistant.config import config_from_dict, config_to_dict
from progit_assistant.generation import OllamaError
from progit_assistant.indexing import build_index

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "streamlit_app.py"
CLOSED_OLLAMA_URL = "http://127.0.0.1:9"

CHAPTER = """= Глава

[[intro]]
== Введение

Git хранит историю изменений. Коммит ссылается на предыдущий коммит.

[[revert]]
== Отмена

Команда git revert отменяет изменения, создавая новый коммит.
"""


def _load_app_module() -> Any:
    spec = importlib.util.spec_from_file_location("progit_streamlit_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


app_module = _load_app_module()


class FakeEmbedder:
    def __init__(self) -> None:
        self.source = "fake/model"
        self.device = "cpu"
        self.batch_size = 4
        self.max_seq_length = 512

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.ones((len(texts), 4), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, index % 4] += 1.0
        return vectors


# --- Чистые функции ----------------------------------------------------------


def test_highlight_fragment_marks_inflected_words_and_escapes_html() -> None:
    highlighted = app_module.highlight_fragment(
        "Команда git revert отменяет изменения, создавая новый коммит.",
        "Как отменить изменения?",
    )

    assert "<mark>отменяет</mark>" in highlighted
    assert "<mark>изменения</mark>" in highlighted
    assert "<mark>git</mark>" not in highlighted
    assert "<mark>коммит</mark>" not in highlighted

    escaped = app_module.highlight_fragment("<script>alert('x')</script> git restore", "git")
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "<mark>git</mark>" in escaped


def test_highlight_fragment_handles_yo_empty_and_stopword_queries() -> None:
    assert app_module.highlight_fragment("<b>Ёжик</b> идёт", "ежик") == (
        "&lt;b&gt;<mark>Ёжик</mark>&lt;/b&gt; идёт"
    )
    assert app_module.highlight_fragment("Обычный текст", "") == "Обычный текст"
    assert app_module.highlight_fragment("Обычный текст", "как это?") == "Обычный текст"
    assert app_module.highlight_fragment("Обычный текст", "для") == "Обычный текст"

    with pytest.raises(TypeError, match="строкой"):
        app_module.highlight_fragment(None, "вопрос")


def test_find_config_files_and_select_default(tmp_path: Path) -> None:
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "base.yaml").write_text("seed: 42\n", encoding="utf-8")
    (configs_dir / "local.yaml").write_text("seed: 42\n", encoding="utf-8")
    (configs_dir / "extra.yml").write_text("seed: 7\n", encoding="utf-8")
    (configs_dir / "notes.txt").write_text("ignore\n", encoding="utf-8")

    configs = app_module.find_config_files(configs_dir)

    assert [path.name for path in configs] == ["base.yaml", "extra.yml", "local.yaml"]
    assert app_module.select_default_config(configs).name == "local.yaml"

    configs_without_local = [path for path in configs if path.name != "local.yaml"]
    assert app_module.select_default_config(configs_without_local).name == "base.yaml"

    only_extra = [path for path in configs if path.name == "extra.yml"]
    assert app_module.select_default_config(only_extra).name == "extra.yml"
    assert app_module.select_default_config([]) is None
    assert app_module.find_config_files(tmp_path / "missing") == []


def test_index_helpers_find_label_and_match_config(tmp_path: Path) -> None:
    indexes_dir = tmp_path / "indexes"
    good = indexes_dir / "abcdef0123456789"
    good.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "key": "abcdef0123456789",
        "counts": {"files": 3, "sections": 6, "chunks": 3, "dimension": 4},
        "embedding": {
            "model": "E:/models/Qwen3-Embedding-0.6B",
            "device": "cuda",
            "dimension": 4,
        },
        "config": {
            "chunking": {"strategy": "headings", "size": 400, "overlap": 80},
            "embedding": {"model": "fake/model"},
        },
    }
    (good / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (indexes_dir / "empty-dir").mkdir()
    (indexes_dir / "not-a-dir.txt").write_text("x", encoding="utf-8")

    found = app_module.find_index_directories(indexes_dir)
    assert found == [good]
    assert app_module.find_index_directories(tmp_path / "missing") == []
    assert app_module.read_index_manifest(good)["key"] == "abcdef0123456789"
    assert app_module.read_index_manifest(indexes_dir / "empty-dir") == {}

    broken = indexes_dir / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    assert app_module.read_index_manifest(broken) == {}

    label = app_module.index_label(good)
    assert "abcdef0123456789" in label
    assert "чанков: 3" in label
    assert "Qwen3-Embedding-0.6B" in label
    assert "E:/models" not in label

    cfg = config_from_dict(
        {
            "chunking": {"strategy": "headings", "size": 400, "overlap": 80},
            "embedding": {"model": "fake/model"},
        }
    )
    assert app_module.manifest_matches_config(manifest, cfg) is True
    assert app_module.embedding_matches_config(manifest, cfg) is True

    wrong_chunking = config_from_dict(
        {
            "chunking": {"strategy": "fixed", "size": 400, "overlap": 80},
            "embedding": {"model": "fake/model"},
        }
    )
    assert app_module.manifest_matches_config(manifest, wrong_chunking) is False
    assert app_module.embedding_matches_config(manifest, wrong_chunking) is True

    wrong_model = config_from_dict({"embedding": {"model": "other/model"}})
    assert app_module.embedding_matches_config(manifest, wrong_model) is False
    assert app_module.manifest_matches_config({}, cfg) is False

    fallback_manifest = {
        "embedding": {"model": "fake/model"},
        "config": {"chunking": {"strategy": "headings", "size": 400, "overlap": 80}},
    }
    assert app_module.manifest_matches_config(fallback_manifest, cfg) is False
    assert app_module.embedding_matches_config(fallback_manifest, cfg) is True

    other = indexes_dir / "aaa-first-sorted"
    other.mkdir()
    (other / "manifest.json").write_text("{}", encoding="utf-8")
    directories = app_module.find_index_directories(indexes_dir)
    assert directories[0] == other
    assert app_module.choose_default_index(directories, cfg) == good
    assert app_module.choose_default_index(directories, None) == other
    assert app_module.choose_default_index([], cfg) is None


def test_find_latest_eval_returns_newest_valid_metrics(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    run1 = results_dir / "run1"
    run2 = results_dir / "run2"
    broken = results_dir / "run3"
    for run_dir in (run1, run2, broken):
        run_dir.mkdir(parents=True)
    metrics1 = run1 / "metrics.json"
    metrics2 = run2 / "metrics.json"
    metrics_broken = broken / "metrics.json"
    metrics1.write_text(json.dumps({"recall@5": 0.5}), encoding="utf-8")
    metrics2.write_text(json.dumps({"recall@5": 0.6}), encoding="utf-8")
    metrics_broken.write_text("{broken", encoding="utf-8")
    os.utime(metrics1, (1_000, 1_000))
    os.utime(metrics2, (2_000, 2_000))
    os.utime(metrics_broken, (3_000, 3_000))

    latest = app_module.find_latest_eval(results_dir)

    assert latest is not None
    run_dir, metrics = latest
    assert run_dir == run2
    assert metrics == {"recall@5": 0.6}
    assert app_module.find_latest_eval(tmp_path / "missing") is None
    assert app_module.find_latest_eval(tmp_path) is None


def test_retrieval_signature_ignores_generation_only_changes() -> None:
    base = config_from_dict({})
    generation_changed = config_from_dict(
        {"seed": 7, "generation": {"prompt": "concise", "temperature": 0.5, "model": "other"}}
    )
    retrieval_changed = config_from_dict({"retrieval": {"top_k": 7}})
    rerank_changed = config_from_dict({"retrieval": {"rerank": {"enabled": True}}})
    embedding_changed = config_from_dict({"embedding": {"batch_size": 8}})

    assert app_module.retrieval_signature(base) == app_module.retrieval_signature(
        generation_changed
    )
    assert app_module.retrieval_signature(base) != app_module.retrieval_signature(retrieval_changed)
    assert app_module.retrieval_signature(base) != app_module.retrieval_signature(rerank_changed)
    assert app_module.retrieval_signature(base) != app_module.retrieval_signature(embedding_changed)


def test_check_ollama_health_success_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, base_url: str, *, health_timeout: float) -> None:
            calls.append({"base_url": base_url, "health_timeout": health_timeout})

        def check_health(self, model: str | None = None) -> list[str]:
            if model == "missing:1b":
                raise OllamaError("Модель не найдена: `ollama pull missing:1b`")
            return [model or ""]

    monkeypatch.setattr(app_module, "OllamaClient", FakeClient)

    ok, message = app_module.check_ollama_health("http://localhost:11434", "qwen3.5:4b")
    assert ok is True
    assert "qwen3.5:4b" in message
    assert calls[-1] == {
        "base_url": "http://localhost:11434",
        "health_timeout": app_module.HEALTH_TIMEOUT,
    }

    ok, message = app_module.check_ollama_health("http://localhost:11434", "missing:1b")
    assert ok is False
    assert "ollama pull missing:1b" in message


# --- Streamlit AppTest -------------------------------------------------------


def _write_app_config(tmp_path: Path, *, model: str = "qwen3.5:4b") -> tuple[Path, Any]:
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    cfg = config_from_dict(
        {
            "corpus": {"path": str(tmp_path / "corpus"), "include": ["*.asc"]},
            "chunking": {"strategy": "headings", "size": 400, "overlap": 80},
            "embedding": {"model": "fake/model", "device": "cpu", "batch_size": 4},
            "retrieval": {
                "mode": "sparse",
                "top_k": 5,
                "candidate_k": 20,
                "rrf_k": 60,
                "rerank": {"enabled": False},
            },
            "generation": {
                "provider": "ollama",
                "model": model,
                "base_url": CLOSED_OLLAMA_URL,
                "temperature": 0.1,
                "prompt": "strict",
            },
        }
    )
    (configs_dir / "base.yaml").write_text(
        yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return configs_dir, cfg


def _set_app_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    configs_dir: Path,
    indexes_dir: Path,
    results_dir: Path,
) -> None:
    monkeypatch.setenv("PROGIT_CONFIGS_DIR", str(configs_dir))
    monkeypatch.setenv("PROGIT_INDEXES_DIR", str(indexes_dir))
    monkeypatch.setenv("PROGIT_RESULTS_DIR", str(results_dir))


def test_streamlit_app_starts_without_ollama_and_without_indexes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configs_dir, _ = _write_app_config(tmp_path)
    _set_app_env(
        monkeypatch,
        configs_dir=configs_dir,
        indexes_dir=tmp_path / "no-indexes",
        results_dir=tmp_path / "no-results",
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert [title.value for title in at.title] == ["ProGit Assistant"]
    assert at.error == []
    warning_texts = [warning.value for warning in at.warning]
    assert any("Ollama" in text for text in warning_texts)
    assert any("ollama serve" in text for text in warning_texts)
    info_texts = [info.value for info in at.info]
    assert any("индекс" in text.lower() for text in info_texts)
    assert len(at.text_area) == 0


def test_streamlit_app_shows_index_and_enables_question_form(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configs_dir, cfg = _write_app_config(tmp_path)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "ch01-basics.asc").write_text(CHAPTER, encoding="utf-8")
    indexes_dir = tmp_path / "indexes"
    build_index(cfg, indexes_dir=indexes_dir, embedder=FakeEmbedder())
    _set_app_env(
        monkeypatch,
        configs_dir=configs_dir,
        indexes_dir=indexes_dir,
        results_dir=tmp_path / "no-results",
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert at.error == []
    assert len(at.selectbox) == 2
    assert at.selectbox[0].label == "Конфигурация"
    assert at.selectbox[1].label == "Индекс"
    assert "чанков: 2" in at.selectbox[1].value
    assert len(at.text_area) == 1
    assert at.text_area[0].label == "Вопрос по книге"
    assert len(at.button) == 1
    assert at.button[0].label == "Найти ответ"
    assert any("Ollama" in warning.value for warning in at.warning)

    at.button[0].click().run()

    assert not at.exception
    assert any("Введите вопрос" in warning.value for warning in at.warning)
