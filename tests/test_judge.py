"""Тесты LLM-judge: рубрика, парсинг, ретраи и кэш (M5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from progit_assistant.evaluation.dataset import EvalQuestion
from progit_assistant.evaluation.judge import (
    JudgeCache,
    JudgeError,
    build_judge_messages,
    judge_prediction,
    parse_judge_response,
)
from progit_assistant.generation.answer import AnswerResult, AnswerSource
from progit_assistant.retrieval import SearchResult


def _question(qtype: str = "answerable") -> EvalQuestion:
    return EvalQuestion(
        id="q001",
        question="Как отменить изменения?",
        type=qtype,
        gold_sections=("ch02#undo",) if qtype == "answerable" else (),
        gold_answer="git restore" if qtype == "answerable" else "",
        gold_quote="git restore file" if qtype == "answerable" else "",
        notes="",
    )


def _answer(*, found: bool = True, qtype: str = "answerable") -> AnswerResult:
    result = SearchResult(
        chunk_id="c1",
        score=0.9,
        section_id="ch02#undo",
        source_file="undo.asc",
        text="git restore отменяет изменения.",
    )
    sources = (
        [
            AnswerSource(
                number=1,
                chunk_id="c1",
                section_id="ch02#undo",
                source_file="undo.asc",
                score=0.9,
                text=result.text,
            )
        ]
        if found
        else []
    )
    return AnswerResult(
        answer="Используйте git restore [1]."
        if found
        else "В документации нет ответа на этот вопрос.",
        sources=sources,
        found=found,
        retrieved=[result],
        used_llm=True,
    )


def test_parse_judge_response_plain_json() -> None:
    raw = json.dumps(
        {
            "correctness": 2,
            "faithfulness": 1,
            "citation_ok": 1,
            "refusal_ok": 1,
            "reason": "ответ верный",
        },
        ensure_ascii=False,
    )
    parsed = parse_judge_response(raw)
    assert parsed.correctness == 2
    assert parsed.faithfulness == 1
    assert parsed.citation_ok == 1
    assert parsed.refusal_ok == 1
    assert parsed.reason == "ответ верный"


def test_parse_judge_response_handles_fences_prose_strings_and_bools() -> None:
    raw = (
        "Вот оценка:\n```json\n"
        '{"correctness": "1", "faithfulness": true, "citation_ok": false, '
        '"refusal_ok": "0", "reason": "частично"}\n```\nГотово.'
    )
    parsed = parse_judge_response(raw)
    assert parsed.correctness == 1
    assert parsed.faithfulness == 1
    assert parsed.citation_ok == 0
    assert parsed.refusal_ok == 0


def test_parse_judge_response_regex_fallback_when_json_broken() -> None:
    raw = "correctness: 2, faithfulness: 1, citation_ok: 0, refusal_ok: 1"
    parsed = parse_judge_response(raw)
    assert parsed.to_dict() == {
        "correctness": 2,
        "faithfulness": 1,
        "citation_ok": 0,
        "refusal_ok": 1,
        "reason": "",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "не JSON",
        '{"correctness": 5, "faithfulness": 1, "citation_ok": 1, "refusal_ok": 1}',
        '{"correctness": 2, "faithfulness": "maybe"}',
    ],
)
def test_parse_judge_response_rejects_invalid(raw: str) -> None:
    with pytest.raises(JudgeError):
        parse_judge_response(raw)


def test_build_judge_messages_includes_rubric_gold_and_context() -> None:
    messages = build_judge_messages(_question(), _answer())
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "temperature" not in messages[0]["content"]
    assert "correctness" in messages[0]["content"]
    assert "faithfulness" in messages[0]["content"]
    user = messages[1]["content"]
    assert "Тип вопроса: answerable" in user
    assert "Как отменить изменения?" in user
    assert "git restore file" in user
    assert "[1] Раздел: ch02#undo" in user
    assert "Используйте git restore [1]." in user


def test_build_judge_messages_for_unanswerable_and_refusal() -> None:
    q = _question("unanswerable")
    answer = AnswerResult(
        answer="В документации нет ответа на этот вопрос.",
        sources=[],
        found=False,
        retrieved=[],
        used_llm=False,
    )
    messages = build_judge_messages(q, answer)
    user = messages[1]["content"]
    assert "Тип вопроса: unanswerable" in user
    assert "в книге ответа нет" in user
    assert "Контекст пуст" in user
    assert "found: false" in user


class FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Лишний вызов judge")
        return self.responses.pop(0)


def test_judge_prediction_uses_temperature_zero_json_and_think_false() -> None:
    raw = '{"correctness": 2, "faithfulness": 1, "citation_ok": 1, "refusal_ok": 1, "reason": "ok"}'
    client = FakeJudgeClient([raw])
    result = judge_prediction(
        _question(),
        _answer(),
        client=client,
        model="judge/model",
        seed=7,
    )
    assert result.correctness == 2
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "judge/model"
    assert call["json_mode"] is True
    assert call["think"] is False
    assert call["options"]["temperature"] == 0.0
    assert call["options"]["seed"] == 7
    assert call["options"]["num_ctx"] > 0


def test_judge_prediction_retries_on_unparseable_response() -> None:
    good = '{"correctness": 1, "faithfulness": 0, "citation_ok": 1, "refusal_ok": 1}'
    client = FakeJudgeClient(["мусор", good])
    result = judge_prediction(_question(), _answer(), client=client, model="judge/model")
    assert result.correctness == 1
    assert len(client.calls) == 2
    assert "Предыдущий ответ не разобран" in client.calls[1]["messages"][-1]["content"]


def test_judge_prediction_raises_after_two_bad_responses() -> None:
    client = FakeJudgeClient(["мусор", "тоже мусор"])
    with pytest.raises(JudgeError):
        judge_prediction(_question(), _answer(), client=client, model="judge/model")


def test_judge_prediction_uses_sqlite_cache(tmp_path: Path) -> None:
    raw = '{"correctness": 2, "faithfulness": 1, "citation_ok": 1, "refusal_ok": 1, "reason": "ok"}'
    cache_path = tmp_path / "judge.sqlite3"
    with JudgeCache(cache_path) as cache:
        first_client = FakeJudgeClient([raw])
        first = judge_prediction(
            _question(), _answer(), client=first_client, model="judge/model", cache=cache
        )
        second_client = FakeJudgeClient([])
        second = judge_prediction(
            _question(), _answer(), client=second_client, model="judge/model", cache=cache
        )
        assert second_client.calls == []
    assert first == second
    assert cache_path.is_file()
    with JudgeCache(cache_path) as reopened:
        third_client = FakeJudgeClient([])
        third = judge_prediction(
            _question(), _answer(), client=third_client, model="judge/model", cache=reopened
        )
        assert third_client.calls == []
    assert third == first
