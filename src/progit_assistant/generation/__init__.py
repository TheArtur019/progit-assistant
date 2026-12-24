"""Генерация ответов через Ollama: клиент, промпты и оркестрация (этап M3)."""

from __future__ import annotations

from progit_assistant.generation.answer import (
    AnswerError,
    AnswerResult,
    AnswerSource,
    ChatClient,
    answer_question,
    answer_with_results,
    parse_llm_response,
)
from progit_assistant.generation.ollama_client import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_RETRY_BACKOFF,
    DEFAULT_TIMEOUT,
    DEFAULT_TOP_P,
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaUnavailableError,
)
from progit_assistant.generation.prompts import (
    DEFAULT_PROMPT_STYLE,
    PROMPT_STYLES,
    REFUSAL_TEXT,
    PromptError,
    build_context,
    build_messages,
    build_system_prompt,
)

__all__ = [
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_HEALTH_TIMEOUT",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_NUM_CTX",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_PROMPT_STYLE",
    "DEFAULT_RETRY_BACKOFF",
    "DEFAULT_TIMEOUT",
    "DEFAULT_TOP_P",
    "PROMPT_STYLES",
    "REFUSAL_TEXT",
    "AnswerError",
    "AnswerResult",
    "AnswerSource",
    "ChatClient",
    "OllamaClient",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaUnavailableError",
    "PromptError",
    "answer_question",
    "answer_with_results",
    "build_context",
    "build_messages",
    "build_system_prompt",
    "parse_llm_response",
]
