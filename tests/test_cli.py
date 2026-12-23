"""Тесты CLI: `rag index` end-to-end с подставным эмбеддером и ошибки."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from progit_assistant import cli
from progit_assistant.config import config_from_dict, config_to_dict
from progit_assistant.indexing import Embedder, load_index

CHAPTER = """= Глава

[[intro]]
== Введение

Git хранит историю изменений. Коммит ссылается на предыдущий коммит.

[[revert]]
== Отмена

Команда git revert отменяет изменения, создавая новый коммит.
"""


class FakeEmbedder:
    def __init__(self) -> None:
        self.source = "fake/model"
        self.device = "cpu"
        self.batch_size = 4
        self.max_seq_length = 512
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = np.ones((len(texts), 4), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, index % 4] += 1.0
        return vectors


def _write_fixture(tmp_path: Path, *, corpus_exists: bool = True) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    if corpus_exists:
        corpus.mkdir()
        (corpus / "ch01-basics.asc").write_text(CHAPTER, encoding="utf-8")
    cfg = config_from_dict(
        {
            "corpus": {"path": str(corpus), "include": ["*.asc"]},
            "chunking": {"strategy": "headings", "size": 100, "overlap": 20},
            "embedding": {"model": "fake/model", "device": "cpu", "batch_size": 4},
        }
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path, tmp_path / "indexes"


def test_cli_index_end_to_end_and_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, indexes_dir = _write_fixture(tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_INDEXES_DIR", indexes_dir)
    fake = FakeEmbedder()
    monkeypatch.setattr(Embedder, "from_config", classmethod(lambda cls, cfg: fake))

    code = cli.main(["index", "--config", str(config_path)])
    output = capsys.readouterr().out

    assert code == 0
    assert "индекс построен" in output
    assert f"каталог: {indexes_dir}" in output
    assert "ключ:" in output
    assert "разделов:" in output and "чанков:" in output
    assert "модель: fake/model (device: cpu)" in output
    assert len(fake.calls) == 1
    built = [p for p in indexes_dir.iterdir() if p.is_dir()]
    assert len(built) == 1
    loaded = load_index(built[0])
    assert loaded.faiss.count == len(loaded.chunks) == len(fake.calls[0])
    assert loaded.bm25.count == len(loaded.chunks)

    def forbidden(cls: type[Embedder], cfg: Any) -> Embedder:
        raise AssertionError("модель не должна загружаться на кэш-хите")

    monkeypatch.setattr(Embedder, "from_config", classmethod(forbidden))
    code = cli.main(["index", "--config", str(config_path)])
    output = capsys.readouterr().out

    assert code == 0
    assert "готовый индекс из кэша" in output
    assert len(fake.calls) == 1


def test_cli_index_missing_corpus_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_fixture(tmp_path, corpus_exists=False)
    monkeypatch.setattr(cli, "DEFAULT_INDEXES_DIR", indexes_dir)

    with caplog.at_level(logging.ERROR):
        code = cli.main(["index", "--config", str(config_path)])

    assert code == 1
    assert any("Ошибка индексации" in record.getMessage() for record in caplog.records)
    assert any("fetch_corpus" in record.getMessage() for record in caplog.records)
    assert not indexes_dir.exists()


def test_cli_index_missing_config_returns_config_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        code = cli.main(["index", "--config", str(tmp_path / "missing.yaml")])

    assert code == 1
    assert any("Ошибка конфигурации" in record.getMessage() for record in caplog.records)


def test_cli_without_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main([])
    output = capsys.readouterr().out

    assert code == 0
    assert "usage: rag" in output
    assert "index" in output and "ask" in output and "compare" in output


def test_cli_unimplemented_commands_explain_and_fail(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, _ = _write_fixture(tmp_path)

    with caplog.at_level(logging.WARNING):
        code = cli.main(["ask", "--config", str(config_path), "--question", "Как отменить коммит?"])

    assert code == 1
    assert any("не реализована" in record.getMessage() for record in caplog.records)
    assert any("rag index" in record.getMessage() for record in caplog.records)
