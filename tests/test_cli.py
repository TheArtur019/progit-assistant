"""Тесты CLI: `rag index`, `rag ask` end-to-end с подставными моделями и ошибки."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from progit_assistant import cli
from progit_assistant.config import config_from_dict, config_to_dict
from progit_assistant.generation import (
    REFUSAL_TEXT,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaUnavailableError,
)
from progit_assistant.indexing import Embedder, load_index

CHAPTER = """= Глава

[[intro]]
== Введение

Git хранит историю изменений. Коммит ссылается на предыдущий коммит.

[[revert]]
== Отмена

Команда git revert отменяет изменения, создавая новый коммит.
"""

SMOKE_DOCUMENTS = {
    "ch01-basics.asc": """= Глава 1: Основы

[[undo]]
== Отмена изменений

Команда git revert отменяет изменения, создавая новый коммит.
""",
    "ch02-branching.asc": """= Глава 2: Ветвление

[[branch-create]]
== Создание ветки

Команда git branch создаёт новую ветку репозитория.
""",
    "ch03-rebase.asc": """= Глава 3: Перебазирование

[[rebase]]
== Перебазирование

Команда git rebase переносит коммиты на новую базу.
""",
}

_EMBEDDING_KEYWORDS = ("отмен", "ветк", "rebas", "коммит")
_EMBEDDING_DIM = len(_EMBEDDING_KEYWORDS)


def _fake_vector(text: str) -> np.ndarray:
    """Детерминированный вектор по ключевым словам для тестового поиска."""
    lowered = text.casefold()
    vector = np.full(_EMBEDDING_DIM, 0.01, dtype=np.float32)
    for index, keyword in enumerate(_EMBEDDING_KEYWORDS):
        if keyword in lowered:
            vector[index] += 1.0
    return vector


class FakeEmbedder:
    def __init__(self) -> None:
        self.source = "fake/model"
        self.device = "cpu"
        self.batch_size = 4
        self.max_seq_length = 512
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.vstack([_fake_vector(text) for text in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return _fake_vector(query)


class FakeOllamaClient:
    def __init__(
        self,
        base_url: str,
        *,
        response: str = "",
        error: Exception | None = None,
    ) -> None:
        self.base_url = base_url
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def _write_fixture(
    tmp_path: Path,
    *,
    corpus_exists: bool = True,
    generation: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
    documents: dict[str, str] | None = None,
    directory: str = "corpus",
) -> tuple[Path, Path]:
    corpus = tmp_path / directory
    if corpus_exists:
        corpus.mkdir()
        if documents is None:
            (corpus / "ch01-basics.asc").write_text(CHAPTER, encoding="utf-8")
        else:
            for name, content in documents.items():
                (corpus / name).write_text(content, encoding="utf-8")
    cfg_dict: dict[str, Any] = {
        "corpus": {"path": str(corpus), "include": ["*.asc"]},
        "chunking": {"strategy": "headings", "size": 100, "overlap": 20},
        "embedding": {"model": "fake/model", "device": "cpu", "batch_size": 4},
    }
    if generation is not None:
        cfg_dict["generation"] = generation
    if evaluation is not None:
        cfg_dict["eval"] = evaluation
    cfg = config_from_dict(cfg_dict)
    config_path = tmp_path / f"{directory}.yaml"
    config_path.write_text(
        yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path, tmp_path / "indexes"


def _write_smoke_fixture(
    tmp_path: Path,
    *,
    generation: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    return _write_fixture(
        tmp_path,
        generation=generation,
        evaluation=evaluation,
        documents=SMOKE_DOCUMENTS,
        directory="smoke-corpus",
    )


def _install_fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    fake = FakeEmbedder()
    monkeypatch.setattr(Embedder, "from_config", classmethod(lambda cls, cfg: fake))
    return fake


def _build_test_index(
    config_path: Path,
    indexes_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fake: FakeEmbedder | None = None,
) -> FakeEmbedder:
    monkeypatch.setattr(cli, "DEFAULT_INDEXES_DIR", indexes_dir)
    embedder = fake if fake is not None else _install_fake_embedder(monkeypatch)
    assert cli.main(["index", "--config", str(config_path)]) == 0
    return embedder


def _install_fake_ollama(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response: str = "",
    error: Exception | None = None,
) -> list[FakeOllamaClient]:
    created: list[FakeOllamaClient] = []

    def factory(base_url: str) -> FakeOllamaClient:
        client = FakeOllamaClient(base_url, response=response, error=error)
        created.append(client)
        return client

    monkeypatch.setattr(cli, "OllamaClient", factory)
    return created


# --- `rag index` -------------------------------------------------------------


def test_cli_index_end_to_end_and_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, indexes_dir = _write_fixture(tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_INDEXES_DIR", indexes_dir)
    fake = _install_fake_embedder(monkeypatch)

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


class RoutingOllamaClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][-1]["content"]
        if "судья" in system.casefold():
            return json.dumps(
                {
                    "correctness": 2,
                    "faithfulness": 1,
                    "citation_ok": 1,
                    "refusal_ok": 1,
                    "reason": "ok",
                },
                ensure_ascii=False,
            )
        if "шарлотк" in user.casefold():
            return json.dumps(
                {"found": False, "answer": REFUSAL_TEXT, "sources": []},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "found": True,
                "answer": "Команда git revert отменяет изменения [1].",
                "sources": [1],
            },
            ensure_ascii=False,
        )


def _eval_dataset(tmp_path: Path) -> Path:
    from progit_assistant.evaluation.dataset import EvalQuestion, write_questions

    dataset_path = tmp_path / "questions.jsonl"
    write_questions(
        dataset_path,
        [
            EvalQuestion(
                id="q001",
                question="Как отменить изменения?",
                type="answerable",
                gold_sections=("ch01-getting-started#undo",),
                gold_answer="git revert отменяет изменения",
                gold_quote="git revert отменяет изменения",
                notes="",
            ),
            EvalQuestion(
                id="q002",
                question="Как создать ветку?",
                type="answerable",
                gold_sections=("ch03-git-branching#branch-create",),
                gold_answer="git branch создаёт ветку",
                gold_quote="git branch создаёт ветку",
                notes="",
            ),
            EvalQuestion(
                id="q003",
                question="Как испечь шарлотку?",
                type="unanswerable",
                gold_sections=(),
                gold_answer="",
                gold_quote="",
                notes="вне книги",
            ),
        ],
    )
    return dataset_path


def _write_eval_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dataset_path = _eval_dataset(tmp_path)
    documents = {
        "ch01-getting-started.asc": (
            "= Глава 1\n\n[[undo]]\n== Отмена изменений\n\n"
            "Команда git revert отменяет изменения, создавая новый коммит.\n"
        ),
        "ch03-git-branching.asc": (
            "= Глава 3\n\n[[branch-create]]\n== Создание ветки\n\n"
            "Команда git branch создаёт новую ветку репозитория.\n"
        ),
    }
    return _write_fixture(
        tmp_path,
        documents=documents,
        directory="eval-corpus",
        evaluation={
            "dataset": str(dataset_path),
            "k_values": [1, 3, 5, 10],
            "judge_model": "qwen3.5:4b",
        },
    )


def test_cli_eval_end_to_end_writes_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, indexes_dir = _write_eval_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    monkeypatch.setattr(cli, "DEFAULT_RESULTS_DIR", tmp_path / "results")
    created: list[RoutingOllamaClient] = []

    def factory(base_url: str) -> RoutingOllamaClient:
        client = RoutingOllamaClient(base_url)
        created.append(client)
        return client

    monkeypatch.setattr(cli, "OllamaClient", factory)
    capsys.readouterr()

    code = cli.main(
        [
            "eval",
            "--config",
            str(config_path),
            "--limit",
            "2",
            "--run-id",
            "cli-eval",
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "Eval завершён" in output
    assert "Recall@5" in output
    run_dir = tmp_path / "results" / "cli-eval"
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "predictions.jsonl").is_file()
    assert (run_dir / "report.md").is_file()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset"]["evaluated"] == 2
    assert metrics["answers"]["correctness"] == 2.0
    assert len(created) == 1
    # 2 вопроса × (генерация + judge)
    assert len(created[0].calls) == 4
    assert "Recall@5" in (run_dir / "report.md").read_text(encoding="utf-8")


def test_cli_eval_ollama_unavailable_returns_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_eval_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    monkeypatch.setattr(cli, "DEFAULT_RESULTS_DIR", tmp_path / "results")
    _install_fake_ollama(
        monkeypatch,
        error=OllamaUnavailableError("Не удалось подключиться к Ollama: проверьте `ollama serve`."),
    )

    with caplog.at_level(logging.ERROR):
        code = cli.main(["eval", "--config", str(config_path), "--limit", "1"])

    assert code == 2
    assert any("Ollama недоступен" in record.getMessage() for record in caplog.records)


def test_cli_compare_runs_configs_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, indexes_dir = _write_eval_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    monkeypatch.setattr(cli, "DEFAULT_RESULTS_DIR", tmp_path / "results")
    created: list[RoutingOllamaClient] = []

    def factory(base_url: str) -> RoutingOllamaClient:
        client = RoutingOllamaClient(base_url)
        created.append(client)
        return client

    monkeypatch.setattr(cli, "OllamaClient", factory)
    capsys.readouterr()

    code = cli.main(
        [
            "compare",
            "--configs",
            str(config_path),
            str(config_path),
            "--limit",
            "1",
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "Recall@5" in output
    assert "Сводный отчёт" in output
    assert len(created) == 2
    compare_dirs = [p for p in (tmp_path / "results").iterdir() if p.name.endswith("-compare")]
    assert len(compare_dirs) == 1
    comparison = (compare_dirs[0] / "comparison.md").read_text(encoding="utf-8")
    assert "Сводная таблица" in comparison
    assert (compare_dirs[0] / "comparison.json").is_file()


# --- `rag ask` ---------------------------------------------------------------


def test_cli_ask_smoke_with_three_documents_and_mocked_ollama(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    fake_embedder = _build_test_index(config_path, indexes_dir, monkeypatch)
    built = [p for p in indexes_dir.iterdir() if p.is_dir()]
    assert len(built) == 1
    loaded = load_index(built[0])
    assert loaded.manifest["counts"]["files"] == 3
    assert len(loaded.chunks) == 3
    assert len(fake_embedder.calls) == 1

    response = json.dumps(
        {
            "found": True,
            "answer": "Используйте git revert, чтобы отменить изменения [1].",
            "sources": [1],
        },
        ensure_ascii=False,
    )
    created = _install_fake_ollama(monkeypatch, response=response)
    capsys.readouterr()

    code = cli.main(
        [
            "ask",
            "--config",
            str(config_path),
            "--question",
            "Как отменить изменения?",
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "Используйте git revert, чтобы отменить изменения [1]." in output
    assert "Источники:" in output
    assert "[1] ch01-basics#undo — ch01-basics.asc" in output
    assert "score=" in output
    assert "git revert" in output

    assert len(created) == 1
    client = created[0]
    assert client.base_url == "http://localhost:11434"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "qwen3.5:4b"
    assert call["json_mode"] is True
    assert call["options"] == {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_ctx": 8192,
        "seed": 42,
    }
    assert [message["role"] for message in call["messages"]] == ["system", "user"]
    assert "[1]" in call["messages"][1]["content"]
    assert "ch01-basics#undo" in call["messages"][1]["content"]
    assert "ch01-basics.asc" in call["messages"][1]["content"]
    assert "Как отменить изменения?" in call["messages"][1]["content"]


def test_cli_ask_invalid_json_falls_back_and_logs_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    _install_fake_ollama(
        monkeypatch,
        response="Команда git revert отменяет изменения [1].",
    )
    capsys.readouterr()

    with caplog.at_level(logging.WARNING):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )
    output = capsys.readouterr().out

    assert code == 0
    assert "Команда git revert отменяет изменения [1]." in output
    assert "[1] ch01-basics#undo — ch01-basics.asc" in output
    assert any("fallback" in record.getMessage() for record in caplog.records)


def test_cli_ask_unavailable_ollama_returns_exit_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    created = _install_fake_ollama(
        monkeypatch,
        error=OllamaUnavailableError("Не удалось подключиться к Ollama: проверьте `ollama serve`."),
    )
    capsys.readouterr()

    with caplog.at_level(logging.ERROR):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )

    assert code == 2
    assert capsys.readouterr().out == ""
    assert len(created) == 1
    assert len(created[0].calls) == 1
    assert any("Ollama недоступен" in record.getMessage() for record in caplog.records)
    assert any("ollama serve" in record.getMessage() for record in caplog.records)


def test_cli_ask_missing_model_returns_error_with_pull_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    _install_fake_ollama(
        monkeypatch,
        error=OllamaModelNotFoundError(
            "Модель qwen3.5:4b не найдена. Скачайте её: `ollama pull qwen3.5:4b`."
        ),
    )
    capsys.readouterr()

    with caplog.at_level(logging.ERROR):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )

    assert code == 1
    assert capsys.readouterr().out == ""
    assert any("ollama pull qwen3.5:4b" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    "error",
    [
        OllamaResponseError("Ollama вернул HTTP 400: invalid options"),
    ],
)
def test_cli_ask_other_ollama_errors_return_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    _build_test_index(config_path, indexes_dir, monkeypatch)
    _install_fake_ollama(monkeypatch, error=error)
    capsys.readouterr()

    with caplog.at_level(logging.ERROR):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )

    assert code == 1
    assert capsys.readouterr().out == ""
    assert any("Ошибка генерации ответа" in record.getMessage() for record in caplog.records)


def test_cli_ask_early_refusal_below_min_score_skips_llm_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(
        tmp_path,
        generation={"min_score": 2.0},
    )
    _build_test_index(config_path, indexes_dir, monkeypatch)
    created = _install_fake_ollama(
        monkeypatch,
        error=AssertionError("LLM не должна вызываться при отказе по порогу"),
    )
    capsys.readouterr()

    with caplog.at_level(logging.INFO):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )
    output = capsys.readouterr().out

    assert code == 0
    assert REFUSAL_TEXT in output
    assert "Источники: нет" in output
    assert all(client.calls == [] for client in created)
    assert any("min_score" in record.getMessage() for record in caplog.records)


def test_cli_ask_missing_index_returns_error_with_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, indexes_dir = _write_smoke_fixture(tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_INDEXES_DIR", indexes_dir)
    _install_fake_embedder(monkeypatch)

    def forbidden(base_url: str) -> Any:
        raise AssertionError("Ollama не должна вызываться без индекса")

    monkeypatch.setattr(cli, "OllamaClient", forbidden)

    with caplog.at_level(logging.ERROR):
        code = cli.main(
            [
                "ask",
                "--config",
                str(config_path),
                "--question",
                "Как отменить изменения?",
            ]
        )

    assert code == 1
    assert capsys.readouterr().out == ""
    assert any("Индекс для конфига не найден" in record.getMessage() for record in caplog.records)
    assert any("rag index" in record.getMessage() for record in caplog.records)


def test_cli_ask_empty_question_returns_error_before_index_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path, _ = _write_smoke_fixture(tmp_path)

    def forbidden_load(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Индекс не должен загружаться для пустого вопроса")

    def forbidden_client(base_url: str) -> Any:
        raise AssertionError("Ollama не должна вызываться для пустого вопроса")

    monkeypatch.setattr(cli, "load_index_for_config", forbidden_load)
    monkeypatch.setattr(cli, "OllamaClient", forbidden_client)

    with caplog.at_level(logging.ERROR):
        code = cli.main(["ask", "--config", str(config_path), "--question", "   "])

    assert code == 1
    assert capsys.readouterr().out == ""
    assert any("вопрос не может быть пустым" in record.getMessage() for record in caplog.records)
