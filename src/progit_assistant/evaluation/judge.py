"""LLM-as-judge для ответов RAG: рубрика, temperature=0, кэш и разбор JSON (M5).

Рубрика (spec.md §5.7):
* ``correctness``: 0 — неверно, 1 — частично, 2 — верно (для unanswerable:
  2 — корректный отказ, 0 — попытка ответить);
* ``faithfulness``: 0/1 — все ли утверждения подтверждаются контекстом;
* ``citation_ok``: 0/1 — ссылки указывают на допустимые и релевантные источники;
* ``refusal_ok``: 0/1 — для unanswerable отказ, для answerable ответ дан.

Судья вызывается с ``temperature=0`` и ``think=False``; ответ разбирается
устойчиво (JSON в markdown-блоке, текст вокруг, строковые ``"0"/"1"``).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from progit_assistant.evaluation.dataset import ANSWERABLE, EvalQuestion
from progit_assistant.generation.answer import AnswerResult
from progit_assistant.generation.ollama_client import DEFAULT_NUM_CTX, DEFAULT_TOP_P
from progit_assistant.retrieval.base import SearchResult

__all__ = [
    "JUDGE_SYSTEM_PROMPT",
    "JudgeCache",
    "JudgeClient",
    "JudgeError",
    "JudgeResult",
    "build_judge_messages",
    "judge_prediction",
    "parse_judge_response",
]

JUDGE_SYSTEM_PROMPT = """Ты — строгий эксперт-судья RAG-ответов по русскому переводу книги Pro Git.
Оцени ответ ассистента по рубрике и верни только один JSON-объект без markdown-разметки и текста снаружи:
{"correctness": 0|1|2, "faithfulness": 0|1, "citation_ok": 0|1, "refusal_ok": 0|1, "reason": "кратко по-русски"}

Рубрика:
1. correctness — сверь ответ с эталонным ответом и цитатой:
   * для answerable: 2 — ответ верный и полный по смыслу эталона; 1 — частично верный или неполный; 0 — неверный, не по эталону или отказ;
   * для unanswerable (ответа в книге нет): 2 — ассистент корректно отказался (found=false); 0 — ассистент пытается дать ответ или утверждает, что ответ найден.
2. faithfulness — 1, если каждое фактическое утверждение ответа подтверждается предоставленным контекстом (или ответ — корректный отказ); 0, если есть выдумки или утверждения вне контекста.
3. citation_ok — для found=true: 1, если в ответе есть минимум одна ссылка [n], все номера в допустимом диапазоне, а процитированные фрагменты действительно поддерживают ответ; иначе 0. Для found=false с пустыми источниками — 1, иначе 0.
4. refusal_ok — для unanswerable: 1, если found=false (отказ), иначе 0; для answerable: 1, если ответ дан (found=true), иначе 0.

Все четыре оценки — целые числа 0/1/2, не строки и не boolean. Поле reason — короткое объяснение."""

_JUDGE_OPTIONS: dict[str, Any] = {
    "temperature": 0.0,
    "top_p": DEFAULT_TOP_P,
    "num_ctx": DEFAULT_NUM_CTX,
    "num_predict": 256,
}
_FIELD_PATTERNS: dict[str, str] = {
    "correctness": r"\"?correctness\"?\s*[:=]\s*['\"]?([0-2])",
    "faithfulness": r"\"?faithfulness\"?\s*[:=]\s*['\"]?(0|1|true|false|yes|no)",
    "citation_ok": r"\"?citation_ok\"?\s*[:=]\s*['\"]?(0|1|true|false|yes|no)",
    "refusal_ok": r"\"?refusal_ok\"?\s*[:=]\s*['\"]?(0|1|true|false|yes|no)",
}


class JudgeError(RuntimeError):
    """Ошибка вызова судьи или разбора его ответа."""


class JudgeClient(Protocol):
    """Минимальный интерфейс клиента Ollama для судьи."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        options: Mapping[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        timeout: float | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class JudgeResult:
    """Оценки судьи для одного ответа."""

    correctness: int
    faithfulness: int
    citation_ok: int
    refusal_ok: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать оценки в JSON-совместимый словарь."""
        return {
            "correctness": self.correctness,
            "faithfulness": self.faithfulness,
            "citation_ok": self.citation_ok,
            "refusal_ok": self.refusal_ok,
            "reason": self.reason,
        }


class JudgeCache:
    """SQLite-кэш ответов судьи по ключу (модель + сообщения + параметры)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS judge_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)"
        )
        self._connection.commit()

    def get(self, key: str) -> str | None:
        row = self._connection.execute(
            "SELECT response FROM judge_cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None or not isinstance(row[0], str):
            return None
        return row[0]

    def put(self, key: str, response: str) -> None:
        self._connection.execute(
            "INSERT OR REPLACE INTO judge_cache (key, response) VALUES (?, ?)",
            (key, response),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> JudgeCache:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    opening = re.match(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n?", cleaned)
    if opening:
        cleaned = cleaned[opening.end() :]
    if cleaned.rstrip().endswith("```"):
        cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    cleaned = _strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(parsed, dict):
            return [parsed]

    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, end = decoder.raw_decode(cleaned, index)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)
            if end <= index:
                break
    return objects


def _coerce_score(value: Any, *, field: str, allowed: tuple[int, ...]) -> int | None:
    if isinstance(value, bool):
        if field == "correctness":
            return None
        return int(value) if int(value) in allowed else None
    if isinstance(value, int):
        return value if value in allowed else None
    if isinstance(value, float) and value.is_integer():
        return int(value) if int(value) in allowed else None
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in {"true", "yes", "да"}:
            lowered = "1"
        elif lowered in {"false", "no", "нет"}:
            lowered = "0"
        if lowered.isdigit():
            number = int(lowered)
            return number if number in allowed else None
    return None


def _regex_field(text: str, field: str, allowed: tuple[int, ...]) -> int | None:
    match = re.search(_FIELD_PATTERNS[field], text, re.IGNORECASE)
    if match is None:
        return None
    return _coerce_score(match.group(1), field=field, allowed=allowed)


def parse_judge_response(raw: str) -> JudgeResult:
    """Разобрать ответ судьи в ``JudgeResult``; при необходимости — regex-fallback."""
    if not isinstance(raw, str) or not raw.strip():
        raise JudgeError("Судья вернул пустой ответ")

    allowed = {
        "correctness": (0, 1, 2),
        "faithfulness": (0, 1),
        "citation_ok": (0, 1),
        "refusal_ok": (0, 1),
    }
    score_fields = ("correctness", "faithfulness", "citation_ok", "refusal_ok")
    values: dict[str, int] = {}
    reason = ""

    objects = _extract_json_objects(raw)
    # Предпочитаем объект, где есть хотя бы одно ожидаемое поле оценки.
    selected: dict[str, Any] | None = None
    for obj in objects:
        if any(field in obj for field in score_fields):
            selected = obj
            break
    if selected is not None:
        for field in score_fields:
            coerced = _coerce_score(selected.get(field), field=field, allowed=allowed[field])
            if coerced is not None:
                values[field] = coerced
        raw_reason = selected.get("reason", selected.get("explanation", ""))
        if isinstance(raw_reason, str):
            reason = raw_reason.strip()

    for field in score_fields:
        if field not in values:
            fallback = _regex_field(raw, field, allowed[field])
            if fallback is not None:
                values[field] = fallback

    missing = [field for field in score_fields if field not in values]
    if missing:
        preview = raw.strip().replace("\n", " ")[:200]
        raise JudgeError(
            "Не удалось разобрать оценки судьи (" + ", ".join(missing) + f"): {preview!r}"
        )

    if not reason:
        match = re.search(r'"?reason"?\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.DOTALL)
        if match:
            try:
                decoded = json.loads(f'"{match.group(1)}"')
            except json.JSONDecodeError:
                decoded = match.group(1)
            if isinstance(decoded, str):
                reason = decoded.strip()

    return JudgeResult(
        correctness=values["correctness"],
        faithfulness=values["faithfulness"],
        citation_ok=values["citation_ok"],
        refusal_ok=values["refusal_ok"],
        reason=reason,
    )


def _format_context(results: Sequence[SearchResult], *, limit_per_chunk: int = 1200) -> str:
    if not results:
        return "Контекст пуст (поиск ничего не вернул)."
    blocks: list[str] = []
    for number, result in enumerate(results, start=1):
        text = result.text.strip()
        if len(text) > limit_per_chunk:
            text = text[:limit_per_chunk].rstrip() + "…"
        blocks.append(
            f"[{number}] Раздел: {result.section_id}\nФайл: {result.source_file}\nТекст:\n{text}"
        )
    return "\n\n".join(blocks)


def build_judge_messages(
    question: EvalQuestion,
    answer: AnswerResult,
) -> list[dict[str, str]]:
    """Собрать пару сообщений ``system`` + ``user`` для судьи."""
    if not isinstance(question, EvalQuestion):
        raise JudgeError("question: ожидается EvalQuestion")
    if not isinstance(answer, AnswerResult):
        raise JudgeError("answer: ожидается AnswerResult")

    if question.type == ANSWERABLE:
        gold = (
            f"Эталонный ответ: {question.gold_answer}\n"
            f"Эталонная цитата: {question.gold_quote}\n"
            f"Эталонные разделы: {', '.join(question.gold_sections)}"
        )
    else:
        gold = "Эталона нет: вопрос unanswerable, в книге ответа нет."

    cited = ", ".join(str(source.number) for source in answer.sources) or "нет"
    user = (
        f"Тип вопроса: {question.type}\n"
        f"Вопрос: {question.question}\n"
        f"{gold}\n\n"
        f"Найденный контекст:\n{_format_context(answer.retrieved)}\n\n"
        "Ответ ассистента:\n"
        f"found: {'true' if answer.found else 'false'}\n"
        f"answer: {answer.answer}\n"
        f"использованные источники: {cited}\n\n"
        "Оцени ответ строго по рубрике и верни JSON-объект."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _cache_key(
    model: str,
    messages: Sequence[Mapping[str, str]],
    options: Mapping[str, Any],
) -> str:
    payload = {"model": model, "messages": messages, "options": options}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _retry_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    result = [dict(message) for message in messages]
    result[-1]["content"] += (
        "\n\nПредыдущий ответ не разобран как JSON. Верни ровно один JSON-объект "
        "с целыми полями correctness, faithfulness, citation_ok, refusal_ok и строкой reason."
    )
    return result


def judge_prediction(
    question: EvalQuestion,
    answer: AnswerResult,
    *,
    client: JudgeClient,
    model: str,
    seed: int = 42,
    cache: JudgeCache | None = None,
) -> JudgeResult:
    """Оценить один ответ через LLM-судью (temperature=0, кэш при наличии)."""
    if not isinstance(model, str) or not model.strip():
        raise JudgeError("eval.judge_model: не может быть пустым")
    messages = build_judge_messages(question, answer)
    options = {**_JUDGE_OPTIONS, "seed": seed}
    key = _cache_key(model.strip(), messages, options)

    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            try:
                return parse_judge_response(cached)
            except JudgeError:
                pass

    last_error: JudgeError | None = None
    for attempt in range(2):
        call_messages = messages if attempt == 0 else _retry_messages(messages)
        raw = client.chat(
            model=model.strip(),
            messages=call_messages,
            options=options,
            json_mode=True,
            think=False,
        )
        try:
            parsed = parse_judge_response(raw)
        except JudgeError as exc:
            last_error = exc
            continue
        if cache is not None:
            cache.put(key, raw)
        return parsed

    raise JudgeError(f"Судья вернул неразбираемый ответ после 2 попыток: {last_error}")
