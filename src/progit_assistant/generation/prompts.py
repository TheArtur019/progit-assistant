"""Промпты генерации: стили strict/concise, контекст с [1]…[n] и отказ (M3)."""

from __future__ import annotations

from collections.abc import Sequence

from progit_assistant.retrieval.base import SearchResult

__all__ = [
    "DEFAULT_PROMPT_STYLE",
    "PROMPT_STYLES",
    "REFUSAL_TEXT",
    "PromptError",
    "build_context",
    "build_messages",
    "build_system_prompt",
]

REFUSAL_TEXT = "В документации нет ответа на этот вопрос."
PROMPT_STYLES = ("strict", "concise")
DEFAULT_PROMPT_STYLE = "strict"

_JSON_INSTRUCTIONS = f"""Верни ответ строго одним JSON-объектом без markdown-разметки и без текста снаружи:
{{"found": true, "answer": "текст ответа со ссылками [1]", "sources": [1]}}
Если в контексте нет информации для ответа, верни:
{{"found": false, "answer": "{REFUSAL_TEXT}", "sources": []}}
В поле sources перечисли только номера реально использованных источников (целые числа из контекста)."""

_STRICT_SYSTEM_PROMPT = (
    """Ты — ассистент по русскому переводу книги Pro Git. Отвечай на вопрос, опираясь только на предоставленный контекст, и не привлекай внешние знания или догадки.

Правила:
1. Каждое фактическое утверждение в ответе подкрепляй ссылкой на номер источника из контекста: [1], [2] и так далее.
2. Не ссылайся на номера, которых нет в контексте, и не придумывай источники.
3. Если в контексте недостаточно информации для ответа, верни found=false и answer="""
    + f'"{REFUSAL_TEXT}"'
    + """.
4. Пиши по-русски, понятно и по существу вопроса.
"""
    + "\n"
    + _JSON_INSTRUCTIONS
)

_CONCISE_SYSTEM_PROMPT = (
    """Ты — ассистент по русскому переводу книги Pro Git. Отвечай максимально кратко: 1–3 предложения или короткий список команд, только по предоставленному контексту, без внешних знаний.

Правила:
1. Каждое утверждение подкрепляй ссылкой на источник из контекста: [1], [2] и так далее.
2. Если в контексте нет ответа, верни found=false и answer="""
    + f'"{REFUSAL_TEXT}"'
    + """.
3. Не добавляй вступлений, пересказа контекста и лишних пояснений.
"""
    + "\n"
    + _JSON_INSTRUCTIONS
)


class PromptError(ValueError):
    """Ошибка сборки промпта: некорректный стиль, вопрос или контекст."""


def build_system_prompt(style: str = DEFAULT_PROMPT_STYLE) -> str:
    """Вернуть системный промпт для стиля ``strict`` или ``concise``."""
    if style not in PROMPT_STYLES:
        raise PromptError(f"generation.prompt: {style!r} не из {PROMPT_STYLES}")
    return _STRICT_SYSTEM_PROMPT if style == "strict" else _CONCISE_SYSTEM_PROMPT


def build_context(results: Sequence[SearchResult]) -> str:
    """Собрать нумерованный контекст ``[1]``…``[n]`` с разделами и файлами."""
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise PromptError("results: ожидается последовательность SearchResult")
    blocks: list[str] = []
    for number, result in enumerate(results, start=1):
        if not isinstance(result, SearchResult):
            raise PromptError(f"results[{number - 1}]: ожидается SearchResult")
        section_id = result.section_id.strip()
        source_file = result.source_file.strip()
        text = result.text.strip()
        if not section_id or not source_file or not text:
            raise PromptError(f"results[{number - 1}]: пустой section_id/source_file/text")
        blocks.append(f"[{number}] Раздел: {section_id}\nФайл: {source_file}\nТекст:\n{text}")
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    results: Sequence[SearchResult],
    *,
    style: str = DEFAULT_PROMPT_STYLE,
) -> list[dict[str, str]]:
    """Собрать сообщения ``system`` + ``user`` для Ollama ``/api/chat``."""
    system_prompt = build_system_prompt(style)
    if not isinstance(question, str) or not question.strip():
        raise PromptError("Вопрос должен быть непустой строкой")
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence) or not results:
        raise PromptError("Для генерации нужен непустой список найденных фрагментов")
    context = build_context(results)
    user_prompt = (
        "Контекст:\n"
        f"{context}\n\n"
        f"Вопрос: {question.strip()}\n"
        "Ответь строго JSON-объектом по инструкции."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
