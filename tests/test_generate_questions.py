"""Тесты скрипта генерации кандидатов для eval-датасета (M4)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from progit_assistant.chunking import Chunk
from progit_assistant.config import ConfigError
from progit_assistant.evaluation.dataset import (
    APPENDIX_ROOTS,
    CHAPTER_ROOTS,
    KNOWN_ROOTS,
    load_questions,
)
from progit_assistant.generation import OllamaUnavailableError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_questions.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_questions", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


generate = _load_script()

QUOTE = "Git хранит снимки файлов и создаёт коммиты при каждом сохранении."
CHUNK_TEXT = (
    "В этом разделе описано, как устроена работа с данными. "
    + QUOTE
    + " Дополнительные сведения помогают понять устройство хранилища объектов и ссылок."
)


def _chunk(section_id: str, *, chunk_index: int = 0, text: str | None = None) -> Chunk:
    root = section_id.split("#", 1)[0]
    return Chunk(
        chunk_id=f"{section_id}:{chunk_index}",
        section_id=section_id,
        text=CHUNK_TEXT if text is None else text,
        source_file="source.asc",
        chapter=root,
        section="Раздел",
        subsection="",
        anchor="anchor",
        chunk_index=chunk_index,
        n_chunks_in_section=1,
    )


def _corpus() -> list[Chunk]:
    chunks: list[Chunk] = []
    for root in KNOWN_ROOTS:
        for index in range(8):
            chunks.append(_chunk(f"{root}#section-{index}"))
    return chunks


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _valid_json(question: str = "Как Git хранит данные при коммите?") -> str:
    return json.dumps(
        {"question": question, "answer": "Git сохраняет снимки файлов.", "quote": QUOTE},
        ensure_ascii=False,
    )


# --- Сэмплирование и квоты ---------------------------------------------------


def test_allocate_quotas_balances_chapters_and_appendices() -> None:
    quotas = generate.allocate_quotas(64)
    assert sum(quotas.values()) == 64
    assert all(quotas[root] == 2 for root in APPENDIX_ROOTS)
    assert all(quotas[root] in (5, 6) for root in CHAPTER_ROOTS)
    assert sum(quotas[root] for root in CHAPTER_ROOTS) == 58

    assert generate.allocate_quotas(0) == {root: 0 for root in KNOWN_ROOTS}
    small = generate.allocate_quotas(5)
    assert sum(small.values()) == 5
    assert list(root for root in KNOWN_ROOTS if small[root]) == [
        "ch01-getting-started",
        "ch02-git-basics-chapter",
        "ch03-git-branching",
        "ch04-git-on-the-server",
        "ch05-distributed-git",
    ]


def test_allocate_quotas_respects_available_and_errors() -> None:
    available = {root: 1 for root in KNOWN_ROOTS}
    quotas = generate.allocate_quotas(12, available)
    assert sum(quotas.values()) == 12
    assert sorted(quotas.values()) == [0] + [1] * 12
    assert all(quotas[root] == 1 for root in CHAPTER_ROOTS)
    assert quotas[APPENDIX_ROOTS[0]] == 1
    assert quotas[APPENDIX_ROOTS[2]] == 0

    available[APPENDIX_ROOTS[0]] = 0
    available[CHAPTER_ROOTS[0]] = 3
    quotas = generate.allocate_quotas(13, available)
    assert quotas[APPENDIX_ROOTS[0]] == 0
    assert sum(quotas.values()) == 13

    with pytest.raises(generate.GenerationError, match="Недостаточно"):
        generate.allocate_quotas(15, available)
    with pytest.raises(generate.GenerationError, match="n"):
        generate.allocate_quotas(-1)
    with pytest.raises(generate.GenerationError, match="n"):
        generate.allocate_quotas(True)  # type: ignore[arg-type]


def test_eligible_section_chunks_filters_and_picks_longest() -> None:
    chunks = [
        _chunk("ch01-getting-started#a", chunk_index=0, text="короткий"),
        _chunk("ch01-getting-started#a", chunk_index=1, text=CHUNK_TEXT + " длиннее"),
        _chunk("ch01-getting-started#b", text="12345 " * 50),
        _chunk("ch01-getting-started#c", text=CHUNK_TEXT),
        _chunk("unknown#d", text=CHUNK_TEXT),
    ]
    grouped = generate.eligible_section_chunks(
        chunks,
        exclude_sections=("ch01-getting-started#c",),
    )
    selected = grouped["ch01-getting-started"]
    assert [chunk.section_id for chunk in selected] == ["ch01-getting-started#a"]
    assert selected[0].chunk_index == 1


def test_sample_chunks_is_deterministic_and_covers_roots() -> None:
    chunks = _corpus()
    first = generate.sample_chunks(chunks, 64, seed=42)
    second = generate.sample_chunks(chunks, 64, seed=42)
    third = generate.sample_chunks(chunks, 64, seed=43)

    assert [c.section_id for c in first] == [c.section_id for c in second]
    assert [c.section_id for c in first] != [c.section_id for c in third]
    assert len({c.section_id for c in first}) == 64
    for root in CHAPTER_ROOTS:
        assert any(c.section_id.startswith(root + "#") for c in first)
    for root in APPENDIX_ROOTS:
        assert sum(c.section_id.startswith(root + "#") for c in first) == 2

    without = generate.sample_chunks(chunks, 1, seed=42, exclude_sections={first[0].section_id})
    assert without[0].section_id != first[0].section_id

    with pytest.raises(generate.GenerationError, match="n"):
        generate.sample_chunks(chunks, -1)


# --- Проверка ответа LLM -----------------------------------------------------


def test_validate_candidate_accepts_valid_payload() -> None:
    chunk = _chunk("ch02-git-basics-chapter#a")
    payload = {
        "question": "Как Git хранит данные при коммите?",
        "answer": "Git сохраняет снимки файлов и создаёт коммиты.",
        "quote": QUOTE,
    }
    draft, reason = generate.validate_candidate(payload, chunk)
    assert reason == ""
    assert draft is not None
    assert draft.question == payload["question"]
    assert draft.answer == payload["answer"]
    assert draft.quote == QUOTE

    skipped, reason = generate.validate_candidate({"skip": True}, chunk)
    assert skipped is None
    assert reason == "skip"


def test_validate_candidate_rejects_invalid_payloads() -> None:
    chunk = _chunk("ch02-git-basics-chapter#a")
    base = {
        "question": "Как Git хранит данные при коммите?",
        "answer": "Git сохраняет снимки файлов и создаёт коммиты.",
        "quote": QUOTE,
    }
    assert generate.validate_candidate(None, chunk) == (None, "некорректный JSON")
    assert generate.validate_candidate({"question": 1}, chunk)[1] == (
        "в JSON нет строковых полей question, answer и quote"
    )

    cases = [
        ({"question": "Почему?"}, "длина вопроса"),
        ({"question": "Как Git хранит данные при коммите"}, "знаком"),
        ({"question": "В этом фрагменте как Git хранит данные?"}, "ссылается на"),
        ({"question": "Можно ли хранить снимки в Git без коммитов?"}, "да/нет"),
        ({"question": "Gitхранитданныесейчас?"}, "слишком короткий"),
        ({"answer": "Да."}, "длина ответа"),
        ({"answer": "В документации нет ответа на этот вопрос."}, "отказ"),
        ({"quote": QUOTE[:10]}, "длина цитаты"),
        ({"quote": QUOTE + " ..."}, "многоточие"),
        ({"quote": "Этой цитаты нет в тексте фрагмента вовсе."}, "не является точной подстрокой"),
    ]
    for overrides, match in cases:
        payload = dict(base)
        payload.update(overrides)
        draft, reason = generate.validate_candidate(payload, chunk)
        assert draft is None
        assert match in reason

    duplicate, reason = generate.validate_candidate(
        base,
        chunk,
        existing_questions=[generate.normalize_question(base["question"] + "!")],
    )
    assert duplicate is None
    assert reason == "дубликат вопроса"


def test_extract_json_object_handles_fences_and_wrapped_text() -> None:
    expected = {"question": "q?", "answer": "a", "quote": QUOTE}
    raw = json.dumps(expected, ensure_ascii=False)
    assert generate._extract_json_object(raw) == expected
    assert generate._extract_json_object(f"```json\n{raw}\n```") == expected
    assert generate._extract_json_object(f"Вот ответ: {raw} Готово.") == expected
    assert generate._extract_json_object("[]") is None
    assert generate._extract_json_object("без json") is None
    assert generate._extract_json_object(None) is None


# --- Генерация и CLI ---------------------------------------------------------


def _config() -> Any:
    return SimpleNamespace(
        generation=SimpleNamespace(model="qwen3.5:4b", base_url="http://localhost:11434"),
        corpus=SimpleNamespace(path="unused"),
        chunking=SimpleNamespace(strategy="headings", size=400, overlap=80),
    )


def test_generate_candidates_retries_and_counts() -> None:
    responses = [
        "не json",
        _valid_json("Как Git хранит данные при коммите?"),
        json.dumps({"skip": True}),
    ]
    client = FakeClient(responses)
    progress: list[str] = []
    result = generate.generate_candidates(
        _config(),
        n=2,
        seed=42,
        client=client,
        chunks=_corpus(),
        max_attempts=2,
        progress=progress.append,
    )

    assert result.requested == 2
    assert result.attempts == 3
    assert result.accepted == 1
    assert result.failed == 0
    assert result.skipped == 1
    assert result.failures == []
    assert [item.id for item in result.questions] == ["q001"]
    assert result.questions[0].type == "answerable"
    assert result.questions[0].gold_sections
    assert result.questions[0].gold_quote == QUOTE
    assert any("ok" in line for line in progress)
    assert any("skip" in line for line in progress)
    assert any("отклонена" in call["messages"][1]["content"] for call in client.calls[1:2])
    assert all(call["think"] is False for call in client.calls)
    assert all(call["json_mode"] is True for call in client.calls)


def test_generate_candidates_continues_after_id_and_excludes_sections() -> None:
    existing = load_questions_from_payload(
        [
            {
                "id": "q007",
                "question": "Уже существующий вопрос о Git?",
                "type": "answerable",
                "gold_sections": ["ch01-getting-started#section-0"],
                "gold_answer": "Эталонный ответ про Git.",
                "gold_quote": QUOTE,
                "notes": "",
            }
        ]
    )
    client = FakeClient([_valid_json("Новый вопрос о данных в Git?")])
    result = generate.generate_candidates(
        _config(),
        n=1,
        seed=42,
        client=client,
        chunks=_corpus(),
        existing=existing,
    )
    assert [item.id for item in result.questions] == ["q008"]
    assert result.questions[0].gold_sections != ("ch01-getting-started#section-0",)


def load_questions_from_payload(items: list[dict[str, Any]]) -> list[Any]:
    from progit_assistant.evaluation.dataset import parse_question

    return [parse_question(item) for item in items]


def test_generate_candidates_validation_errors() -> None:
    with pytest.raises(generate.GenerationError, match="n"):
        generate.generate_candidates(_config(), n=-1, chunks=_corpus())
    with pytest.raises(generate.GenerationError, match="max_attempts"):
        generate.generate_candidates(_config(), n=1, max_attempts=0, chunks=_corpus())
    with pytest.raises(generate.GenerationError, match="seed"):
        generate.generate_candidates(_config(), n=1, seed=True, chunks=_corpus())  # type: ignore[arg-type]
    with pytest.raises(generate.GenerationError, match="model"):
        generate.generate_candidates(
            SimpleNamespace(
                generation=SimpleNamespace(model=" ", base_url="http://localhost:11434")
            ),
            n=1,
            chunks=_corpus(),
        )
    with pytest.raises(generate.GenerationError, match="base_url"):
        generate.generate_candidates(
            SimpleNamespace(generation=SimpleNamespace(model="m", base_url=" ")),
            n=1,
            chunks=_corpus(),
        )


def test_load_corpus_chunks_missing_corpus(tmp_path: Path) -> None:
    with pytest.raises(generate.GenerationError, match="не найден"):
        generate.load_corpus_chunks(_config(), corpus_path=tmp_path / "missing")


def test_main_writes_candidates_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    output = tmp_path / "candidates.jsonl"
    question = generate._make_question(
        "q001",
        generate.CandidateDraft(
            question="Как Git хранит данные при коммите?",
            answer="Git сохраняет снимки файлов.",
            quote=QUOTE,
        ),
        _chunk("ch02-git-basics-chapter#a"),
    )
    result = generate.GenerationResult(questions=[question], requested=1, attempts=1)

    monkeypatch.setattr(generate, "load_config", lambda path: _config())
    monkeypatch.setattr(generate, "generate_candidates", lambda *args, **kwargs: result)
    assert generate.main(["--n", "1", "--output", str(output)]) == 0
    stdout = capsys.readouterr().out
    assert "принято: 1" in stdout
    assert load_questions(output) == [question]

    monkeypatch.setattr(
        generate,
        "generate_candidates",
        lambda *args, **kwargs: (_ for _ in ()).throw(OllamaUnavailableError("нет связи")),
    )
    assert generate.main(["--n", "1", "--output", str(output)]) == 2
    assert "Ollama недоступен" in caplog.text

    monkeypatch.setattr(
        generate, "load_config", lambda path: (_ for _ in ()).throw(ConfigError("плохой конфиг"))
    )
    assert generate.main(["--n", "1", "--output", str(output)]) == 1
    assert "плохой конфиг" in caplog.text
