"""Тесты промптов, парсинга ответа и оркестрации M3 (без реального Ollama)."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import pytest

from progit_assistant.config import config_from_dict
from progit_assistant.generation import (
    REFUSAL_TEXT,
    AnswerError,
    AnswerResult,
    OllamaUnavailableError,
    PromptError,
    answer_question,
    build_context,
    build_messages,
    build_system_prompt,
    parse_llm_response,
)
from progit_assistant.retrieval import SearchResult


def _results() -> list[SearchResult]:
    return [
        SearchResult(
            chunk_id="c1",
            score=0.9,
            section_id="ch02-git-basics-chapter#отмена-изменений",
            source_file="book/02-git-basics/sections/undoing.asc",
            text="Команда git restore восстанавливает файл из индекса или коммита.",
        ),
        SearchResult(
            chunk_id="c2",
            score=0.5,
            section_id="ch03-git-branching#rebase",
            source_file="book/03-git-branching/sections/rebasing.asc",
            text="git rebase переносит коммиты на другую базу.",
        ),
    ]


class FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.queries: list[str] = []

    def search(self, query: str) -> list[SearchResult]:
        self.queries.append(query)
        return list(self.results)


class FakeClient:
    def __init__(self, raw: str = "{}", error: Exception | None = None) -> None:
        self.raw = raw
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.raw


# --- Промпты и контекст -----------------------------------------------------


def test_build_context_numbers_sources_and_metadata() -> None:
    context = build_context(_results())

    assert context.startswith("[1] Раздел: ch02-git-basics-chapter#отмена-изменений")
    assert "Файл: book/02-git-basics/sections/undoing.asc" in context
    assert "Текст:\nКоманда git restore" in context
    assert "[2] Раздел: ch03-git-branching#rebase" in context
    assert context.index("[1]") < context.index("[2]")


def test_build_context_empty_and_invalid_inputs() -> None:
    assert build_context([]) == ""

    with pytest.raises(PromptError, match="последовательность"):
        build_context("not a list")  # type: ignore[arg-type]
    with pytest.raises(PromptError, match="SearchResult"):
        build_context([{"text": "x"}])  # type: ignore[list-item]
    with pytest.raises(PromptError, match="пустой"):
        build_context(
            [
                SearchResult(
                    chunk_id="c",
                    score=0.1,
                    section_id="s",
                    source_file="f",
                    text="   ",
                )
            ]
        )


def test_system_prompts_strict_and_concise() -> None:
    strict = build_system_prompt("strict")
    concise = build_system_prompt("concise")

    assert build_system_prompt() == strict
    assert "только на предоставленный контекст" in strict
    assert REFUSAL_TEXT in strict
    assert "found" in strict and "JSON" in strict and "[1]" in strict
    assert "кратко" in concise
    assert REFUSAL_TEXT in concise and "JSON" in concise
    assert concise != strict

    with pytest.raises(PromptError, match="generation.prompt"):
        build_system_prompt("verbose")


def test_build_messages_roles_and_content() -> None:
    results = _results()
    messages = build_messages("Как отменить изменения?", results)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == build_system_prompt("strict")
    user_content = messages[1]["content"]
    assert "Как отменить изменения?" in user_content
    assert "[1] Раздел: ch02-git-basics-chapter#отмена-изменений" in user_content
    assert "[2] Раздел: ch03-git-branching#rebase" in user_content
    assert "JSON" in user_content


def test_build_messages_concise_and_validation() -> None:
    messages = build_messages("Вопрос", _results(), style="concise")
    assert messages[0]["content"] == build_system_prompt("concise")

    with pytest.raises(PromptError, match="Вопрос"):
        build_messages("   ", _results())
    with pytest.raises(PromptError, match="непустой"):
        build_messages("Вопрос", [])
    with pytest.raises(PromptError):
        build_messages("Вопрос", _results(), style="unknown")


# --- Парсинг ответа ---------------------------------------------------------


def _json_answer(
    answer: str = "Используйте git restore [1].",
    *,
    found: bool = True,
    sources: Any = None,
) -> str:
    payload: dict[str, Any] = {"found": found, "answer": answer}
    if sources is not None:
        payload["sources"] = sources
    return json.dumps(payload, ensure_ascii=False)


def test_parse_valid_json_maps_sources() -> None:
    results = _results()
    raw = _json_answer(sources=[2, 2, 1, 0, 99])

    parsed = parse_llm_response(raw, results)

    assert parsed.found is True
    assert parsed.answer == "Используйте git restore [1]."
    assert parsed.used_llm is True
    assert parsed.retrieved == results
    assert [source.number for source in parsed.sources] == [2, 1]
    assert parsed.sources[0].chunk_id == "c2"
    assert parsed.sources[0].section_id == "ch03-git-branching#rebase"
    assert parsed.sources[0].source_file.endswith("rebasing.asc")
    assert parsed.sources[0].score == 0.5
    assert parsed.sources[0].text.startswith("git rebase")
    assert parsed.sources[1].chunk_id == "c1"

    as_dict = parsed.to_dict()
    assert as_dict["found"] is True
    assert as_dict["answer"] == "Используйте git restore [1]."
    assert as_dict["sources"][0]["number"] == 2
    assert set(as_dict["sources"][0]) == {
        "number",
        "chunk_id",
        "section_id",
        "source_file",
        "score",
        "text",
    }


def test_parse_sources_derived_from_answer_citations() -> None:
    parsed = parse_llm_response(
        _json_answer("См. git restore [2] и [1][2].", sources=[]),
        _results(),
    )
    assert parsed.found is True
    assert [source.number for source in parsed.sources] == [2, 1]

    # Числовые строки и отсутствие поля sources тоже допустимы.
    parsed = parse_llm_response(
        json.dumps({"found": True, "answer": "git restore [1]", "sources": ["[1]"]}),
        _results(),
    )
    assert [source.number for source in parsed.sources] == [1]
    parsed = parse_llm_response(
        json.dumps({"found": True, "answer": "git restore [1]"}),
        _results(),
    )
    assert [source.number for source in parsed.sources] == [1]


def test_parse_json_in_markdown_fence_or_surrounding_text() -> None:
    raw = 'Вот ответ:\n```json\n{"found": true, "answer": "git restore [1]", "sources": [1]}\n```\nГотово.'
    parsed = parse_llm_response(raw, _results())
    assert parsed.found is True
    assert parsed.answer == "git restore [1]"
    assert [source.number for source in parsed.sources] == [1]


def test_parse_found_false_returns_canonical_refusal() -> None:
    parsed = parse_llm_response(
        json.dumps({"found": False, "answer": "Не знаю", "sources": [1]}),
        _results(),
    )

    assert parsed.found is False
    assert parsed.answer == REFUSAL_TEXT
    assert parsed.sources == []
    assert parsed.used_llm is True
    assert len(parsed.retrieved) == 2


def test_parse_found_true_without_sources_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        parsed = parse_llm_response(
            json.dumps({"found": True, "answer": "Просто ответ", "sources": []}),
            _results(),
        )
    assert parsed.found is True
    assert parsed.sources == []
    assert any("без ссылок" in record.getMessage() for record in caplog.records)


def test_parse_invalid_json_fallback_extracts_text_and_citations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parsed = parse_llm_response("Команда git restore отменяет изменения [1] и [2].", _results())

    assert parsed.found is True
    assert parsed.answer == "Команда git restore отменяет изменения [1] и [2]."
    assert [source.number for source in parsed.sources] == [1, 2]
    assert parsed.used_llm is True
    assert any("fallback" in record.getMessage() for record in caplog.records)


def test_parse_invalid_json_fallback_refusal() -> None:
    parsed = parse_llm_response("В документации нет ответа на этот вопрос.", _results())
    assert parsed.found is False
    assert parsed.answer == REFUSAL_TEXT
    assert parsed.sources == []


def test_parse_malformed_json_extracts_answer_field() -> None:
    raw = '{"found": true, "answer": "git restore [2]", "sources": [2,'
    parsed = parse_llm_response(raw, _results())
    assert parsed.found is True
    assert parsed.answer == "git restore [2]"
    assert [source.number for source in parsed.sources] == [2]


def test_parse_invalid_arguments_and_unparseable_json() -> None:
    with pytest.raises(AnswerError, match="строкой"):
        parse_llm_response(None, _results())  # type: ignore[arg-type]
    with pytest.raises(AnswerError, match="пустой"):
        parse_llm_response("   ", _results())
    with pytest.raises(AnswerError, match="последовательность"):
        parse_llm_response("{}", "bad")  # type: ignore[arg-type]
    with pytest.raises(AnswerError, match="SearchResult"):
        parse_llm_response("{}", [{"x": 1}])  # type: ignore[list-item]
    with pytest.raises(AnswerError, match="Не удалось разобрать"):
        parse_llm_response('{"found": true, "answer": "", "sources": [1]}', _results())


# --- Оркестрация ответа -----------------------------------------------------


def test_answer_question_calls_ollama_with_config_and_returns_sources() -> None:
    cfg = config_from_dict(
        {
            "seed": 7,
            "generation": {
                "model": "test/model:1b",
                "base_url": "http://localhost:11434",
                "temperature": 0.2,
                "prompt": "strict",
            },
        }
    )
    retriever = FakeRetriever(_results())
    client = FakeClient(_json_answer(sources=[1]))

    result = answer_question("  Как отменить изменения?  ", retriever, client, cfg)

    assert isinstance(result, AnswerResult)
    assert result.found is True
    assert result.answer == "Используйте git restore [1]."
    assert [source.number for source in result.sources] == [1]
    assert result.retrieved == _results()
    assert result.used_llm is True
    assert retriever.queries == ["Как отменить изменения?"]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "test/model:1b"
    assert call["json_mode"] is True
    assert call["think"] is False
    assert call["options"] == {
        "temperature": 0.2,
        "top_p": 0.9,
        "num_ctx": 8192,
        "seed": 7,
    }
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert "Как отменить изменения?" in call["messages"][1]["content"]


def test_answer_question_concise_prompt_comes_from_config() -> None:
    cfg = config_from_dict({"generation": {"prompt": "concise"}})
    client = FakeClient(_json_answer(sources=[1]))
    answer_question("Вопрос", FakeRetriever(_results()), client, cfg)
    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "кратко" in system_prompt


def test_answer_question_empty_retrieval_refuses_without_llm() -> None:
    cfg = config_from_dict({})
    retriever = FakeRetriever([])
    client = FakeClient(error=AssertionError("LLM не должен вызываться"))

    result = answer_question("Вопрос вне книги", retriever, client, cfg)

    assert result.found is False
    assert result.answer == REFUSAL_TEXT
    assert result.sources == []
    assert result.retrieved == []
    assert result.used_llm is False
    assert client.calls == []


def test_answer_question_below_min_score_refuses_without_llm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = config_from_dict({"generation": {"min_score": 0.95}})
    retriever = FakeRetriever(_results())
    client = FakeClient(error=AssertionError("LLM не должен вызываться"))

    with caplog.at_level(logging.INFO):
        result = answer_question("Вопрос", retriever, client, cfg)

    assert result.found is False
    assert result.answer == REFUSAL_TEXT
    assert result.sources == []
    assert result.retrieved == _results()
    assert result.used_llm is False
    assert client.calls == []
    assert any("min_score" in record.getMessage() for record in caplog.records)


def test_answer_question_at_or_above_min_score_calls_llm() -> None:
    cfg = config_from_dict({"generation": {"min_score": 0.9}})
    client = FakeClient(_json_answer(sources=[1]))
    result = answer_question("Вопрос", FakeRetriever(_results()), client, cfg)
    assert result.found is True
    assert len(client.calls) == 1


def test_answer_question_validates_question_and_threshold() -> None:
    cfg = config_from_dict({})
    retriever = FakeRetriever(_results())
    client = FakeClient()

    with pytest.raises(AnswerError, match="Вопрос"):
        answer_question("   ", retriever, client, cfg)
    assert retriever.queries == []
    assert client.calls == []

    bad_cfg = replace(
        cfg,
        generation=replace(cfg.generation, min_score=float("nan")),
    )
    with pytest.raises(AnswerError, match="min_score"):
        answer_question("Вопрос", retriever, client, bad_cfg)


def test_answer_question_propagates_ollama_errors() -> None:
    cfg = config_from_dict({})
    client = FakeClient(error=OllamaUnavailableError("Ollama недоступен"))
    with pytest.raises(OllamaUnavailableError, match="недоступен"):
        answer_question("Вопрос", FakeRetriever(_results()), client, cfg)
