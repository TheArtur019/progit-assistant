"""HTTP-клиент локального Ollama: health-check, /api/chat, ретраи и JSON-режим (M3).

Клиент не использует внешние сети, кроме указанного ``base_url``. Ошибки
разделены на недоступность сервера (сеть, таймаут, 5xx), отсутствие модели и
некорректный ответ; сообщения содержат команды-подсказки ``ollama serve`` и
``ollama pull``.
"""

from __future__ import annotations

import http.client
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import (
    HTTPHandler,
    HTTPSHandler,
    OpenerDirector,
    Request,
    build_opener,
)

from progit_assistant.config import DEFAULT_OLLAMA_BASE_URL

__all__ = [
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_HEALTH_TIMEOUT",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_NUM_CTX",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_RETRY_BACKOFF",
    "DEFAULT_TIMEOUT",
    "DEFAULT_TOP_P",
    "OllamaClient",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaUnavailableError",
]

DEFAULT_TIMEOUT = 120.0
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_HEALTH_TIMEOUT = 3.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF = 0.5
DEFAULT_TOP_P = 0.9
DEFAULT_NUM_CTX = 8192

_MESSAGE_ROLES = ("system", "user", "assistant", "tool")


class _ConnectTimeoutMixin:
    """Ограничить только установку TCP-соединения, не чтение ответа LLM."""

    connect_timeout = DEFAULT_CONNECT_TIMEOUT

    def connect(self) -> None:
        read_timeout = self.timeout
        if isinstance(read_timeout, (int, float)) and read_timeout > 0:
            self.timeout = min(float(read_timeout), float(self.connect_timeout))
        try:
            super().connect()  # type: ignore[misc]
        finally:
            self.timeout = read_timeout
        if self.sock is not None:
            self.sock.settimeout(read_timeout)


class _HTTPConnection(_ConnectTimeoutMixin, http.client.HTTPConnection):
    pass


class _HTTPSConnection(_ConnectTimeoutMixin, http.client.HTTPSConnection):
    pass


class _HTTPHandler(HTTPHandler):
    def http_open(self, req: Request) -> Any:
        return self.do_open(_HTTPConnection, req)


class _HTTPSHandler(HTTPSHandler):
    def https_open(self, req: Request) -> Any:
        return self.do_open(_HTTPSConnection, req, context=self._context)


def _build_default_opener() -> OpenerDirector:
    return build_opener(_HTTPHandler, _HTTPSHandler)


class OllamaError(RuntimeError):
    """Базовая ошибка обращения к Ollama или некорректных аргументов клиента."""


class OllamaUnavailableError(OllamaError):
    """Ollama недоступен: сеть, таймаут или 5xx после ретраев."""


class OllamaModelNotFoundError(OllamaError):
    """Запрошенная модель не скачана в Ollama."""


class OllamaResponseError(OllamaError):
    """Ollama ответил неожиданным HTTP-статусом или некорректным JSON."""


def _positive_number(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise OllamaError(f"{name}: ожидается положительное конечное число")
    return float(value)


def _non_negative_number(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise OllamaError(f"{name}: ожидается неотрицательное конечное число")
    return float(value)


def _http_error_message(exc: HTTPError) -> str:
    """Достать сообщение об ошибке из тела HTTP-ответа Ollama."""
    try:
        raw = exc.read()
    except Exception:  # pragma: no cover - защита от нечитаемого тела
        raw = b""
    text = ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace").strip()
    elif isinstance(raw, str):
        text = raw.strip()
    if text:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(data, dict) and isinstance(data.get("error"), str):
                return data["error"].strip()
    return text or str(getattr(exc, "reason", exc))


class OllamaClient:
    """Минимальный клиент Ollama HTTP API для генерации ответов."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise OllamaError("generation.base_url: не может быть пустым")
        cleaned = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise OllamaError(
                f"generation.base_url: ожидается http(s)-адрес вида http://host:port, "
                f"получено {base_url!r}"
            )
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise OllamaError("max_retries: ожидается целое число >= 0")

        self.base_url = cleaned
        self.timeout = _positive_number("timeout", timeout)
        self.health_timeout = _positive_number("health_timeout", health_timeout)
        self.max_retries = max_retries
        self.retry_backoff = _non_negative_number("retry_backoff", retry_backoff)
        self._opener = opener if opener is not None else _build_default_opener().open
        self._sleep = sleep if sleep is not None else time.sleep

    def _unavailable_message(self, reason: Any) -> str:
        return (
            f"Не удалось подключиться к Ollama по адресу {self.base_url}: {reason}. "
            "Проверьте, что Ollama запущен (`ollama serve`), и адрес generation.base_url "
            "(или переменную OLLAMA_BASE_URL)."
        )

    def _model_missing_message(self, model: str, server_message: str = "") -> str:
        details = f" Сервер сообщил: {server_message}" if server_message else ""
        return (
            f"Модель Ollama {model!r} не найдена на {self.base_url}.{details} "
            f"Скачайте её: `ollama pull {model}` "
            "(или измените generation.model в конфиге)."
        )

    def _decode_json(self, raw: bytes, url: str) -> Any:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaResponseError(f"Ollama вернул не-UTF-8 ответ для {url}: {exc}") from exc
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            snippet = text.strip()[:200]
            raise OllamaResponseError(
                f"Ollama вернул некорректный JSON для {url}: {exc}. Фрагмент: {snippet!r}"
            ) from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None,
        timeout: float,
        retries: int,
        model: str | None = None,
        check_model_error: bool = False,
    ) -> Any:
        url = f"{self.base_url}{path}"
        body: bytes | None = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            try:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise OllamaError(f"Не удалось сериализовать запрос к Ollama: {exc}") from exc
            headers["Content-Type"] = "application/json; charset=utf-8"

        attempts = retries + 1
        last_network_error: Exception | None = None
        for attempt in range(attempts):
            request = Request(url, data=body, headers=headers, method=method)
            try:
                with self._opener(request, timeout=timeout) as response:
                    raw = response.read()
            except HTTPError as exc:
                message = _http_error_message(exc)
                if exc.code == 404 and check_model_error and model is not None:
                    raise OllamaModelNotFoundError(
                        self._model_missing_message(model, message)
                    ) from exc
                if exc.code >= 500 or exc.code == 429:
                    if attempt + 1 < attempts:
                        self._sleep(self.retry_backoff * (2**attempt))
                        continue
                    raise OllamaUnavailableError(
                        f"Ollama вернул HTTP {exc.code} для {url}: {message}. "
                        "Сервер не смог обработать запрос; проверьте `ollama serve` и логи."
                    ) from exc
                raise OllamaResponseError(
                    f"Ollama вернул HTTP {exc.code} для {url}: {message}"
                ) from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_network_error = exc
                if attempt + 1 < attempts:
                    self._sleep(self.retry_backoff * (2**attempt))
                    continue
                reason = getattr(exc, "reason", exc)
                raise OllamaUnavailableError(self._unavailable_message(reason)) from exc
            else:
                return self._decode_json(raw, url)

        # Цикл всегда завершается return или raise; защита для полноты типизации.
        raise OllamaUnavailableError(
            self._unavailable_message(last_network_error or "неизвестная ошибка")
        )

    def list_models(self) -> list[str]:
        """Вернуть имена моделей, установленных в Ollama (`GET /api/tags`)."""
        data = self._request_json(
            "GET",
            "/api/tags",
            payload=None,
            timeout=self.health_timeout,
            retries=0,
        )
        if not isinstance(data, dict):
            raise OllamaResponseError("Ollama вернул неожиданный ответ /api/tags: ожидается объект")
        raw_models = data.get("models", [])
        if not isinstance(raw_models, list):
            raise OllamaResponseError("Ollama вернул неожиданный ответ /api/tags: models не список")
        names: list[str] = []
        for item in raw_models:
            if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]:
                names.append(item["name"])
        return names

    def check_health(self, model: str | None = None) -> list[str]:
        """Проверить доступность Ollama и (опционально) наличие модели."""
        names = self.list_models()
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise OllamaError("generation.model: не может быть пустым")
            requested = model.strip()
            installed = set(names)
            available = requested in installed or (
                ":" not in requested and f"{requested}:latest" in installed
            )
            if not available:
                raise OllamaModelNotFoundError(self._model_missing_message(requested))
        return names

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        options: Mapping[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        timeout: float | None = None,
    ) -> str:
        """Отправить чат в ``/api/chat`` и вернуть текст ответа ассистента.

        ``think=False`` отключает reasoning-режим моделей вроде Qwen3.5 (поле
        ``think`` в запросе Ollama); ``None`` оставляет поведение сервера по
        умолчанию.
        """
        if not isinstance(model, str) or not model.strip():
            raise OllamaError("generation.model: не может быть пустым")
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
            raise OllamaError("messages: ожидается непустая последовательность сообщений")
        normalized_messages: list[dict[str, str]] = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise OllamaError(f"messages[{index}]: ожидается словарь role/content")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or role not in _MESSAGE_ROLES:
                raise OllamaError(
                    f"messages[{index}].role: ожидается одна из ролей {_MESSAGE_ROLES}"
                )
            if not isinstance(content, str) or not content.strip():
                raise OllamaError(f"messages[{index}].content: ожидается непустая строка")
            normalized_messages.append({"role": role, "content": content})

        if options is not None:
            if not isinstance(options, Mapping):
                raise OllamaError("options: ожидается словарь параметров генерации")
            normalized_options: dict[str, Any] | None = dict(options)
        else:
            normalized_options = None
        if think is not None and not isinstance(think, bool):
            raise OllamaError("think: ожидается bool или None")

        payload: dict[str, Any] = {
            "model": model.strip(),
            "messages": normalized_messages,
            "stream": False,
        }
        if json_mode:
            payload["format"] = "json"
        if think is not None:
            payload["think"] = think
        if normalized_options:
            payload["options"] = normalized_options

        request_timeout = self.timeout if timeout is None else _positive_number("timeout", timeout)
        data = self._request_json(
            "POST",
            "/api/chat",
            payload=payload,
            timeout=request_timeout,
            retries=self.max_retries,
            model=model.strip(),
            check_model_error=True,
        )
        if not isinstance(data, dict):
            raise OllamaResponseError("Ollama вернул неожиданный ответ /api/chat: ожидается объект")
        error = data.get("error")
        if isinstance(error, str) and error.strip():
            if "not found" in error.casefold() and "model" in error.casefold():
                raise OllamaModelNotFoundError(self._model_missing_message(model.strip(), error))
            raise OllamaResponseError(f"Ollama сообщил об ошибке: {error}")
        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaResponseError("Ollama вернул ответ без объекта message")
        content = message.get("content")
        if not isinstance(content, str):
            raise OllamaResponseError("Ollama вернул ответ без строкового message.content")
        if not content.strip():
            raise OllamaResponseError("Ollama вернул пустой ответ")
        return content
