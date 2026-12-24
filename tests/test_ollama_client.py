"""Тесты HTTP-клиента Ollama: /api/tags, /api/chat, ретраи и ошибки (M3)."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from progit_assistant.generation import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaUnavailableError,
)


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def read(self) -> bytes:
        return self.body


class FakeOpener:
    """Подставной urlopen: отдаёт заранее заданные ответы/исключения по очереди."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[Any] = []
        self.timeouts: list[float | None] = []

    def __call__(self, request: Any, timeout: float | None = None) -> FakeResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        if not self.outcomes:
            raise AssertionError("Неожиданный лишний HTTP-запрос")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, (dict, list)):
            outcome = json.dumps(outcome, ensure_ascii=False).encode("utf-8")
        if isinstance(outcome, str):
            outcome = outcome.encode("utf-8")
        if isinstance(outcome, bytes):
            return FakeResponse(outcome)
        if callable(outcome):
            result = outcome(request)
            if isinstance(result, BaseException):
                raise result
            if isinstance(result, (dict, list)):
                result = json.dumps(result, ensure_ascii=False).encode("utf-8")
            return FakeResponse(result if isinstance(result, bytes) else result.encode("utf-8"))
        raise AssertionError(f"Неподдерживаемый outcome: {outcome!r}")


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _http_error(code: int, body: Any = b"", reason: str = "error") -> HTTPError:
    if isinstance(body, (dict, list)):
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    elif isinstance(body, str):
        body = body.encode("utf-8")
    return HTTPError(
        "http://localhost:11434/api/chat",
        code,
        reason,
        {},
        io.BytesIO(body),
    )


def _request_json(request: Any) -> Any:
    assert request.data is not None
    return json.loads(request.data.decode("utf-8"))


def _chat_outcome(content: str = "Ответ [1]") -> dict[str, Any]:
    return {
        "model": "qwen3.5:4b",
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


# --- /api/chat: запрос и ответ ---------------------------------------------


def test_chat_sends_expected_payload_and_returns_content() -> None:
    opener = FakeOpener([_chat_outcome("Git restore [1]")])
    sleep = FakeSleep()
    client = OllamaClient("http://localhost:11434/", opener=opener, sleep=sleep)

    content = client.chat(
        model="qwen3.5:4b",
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ],
        options={"temperature": 0.1, "num_ctx": 8192, "seed": 42},
        json_mode=True,
    )

    assert content == "Git restore [1]"
    assert sleep.calls == []
    assert len(opener.requests) == 1
    request = opener.requests[0]
    assert request.full_url == "http://localhost:11434/api/chat"
    assert request.get_method() == "POST"
    assert opener.timeouts == [DEFAULT_TIMEOUT]
    assert request.get_header("Content-type") == "application/json; charset=utf-8"
    assert request.get_header("Accept") == "application/json"
    payload = _request_json(request)
    assert payload == {
        "model": "qwen3.5:4b",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_ctx": 8192, "seed": 42},
    }


def test_chat_without_json_mode_omits_format_and_options() -> None:
    opener = FakeOpener([_chat_outcome("ok")])
    client = OllamaClient(opener=opener, sleep=FakeSleep())

    assert client.chat(model="qwen3.5:4b", messages=[{"role": "user", "content": "q"}]) == "ok"

    payload = _request_json(opener.requests[0])
    assert payload == {
        "model": "qwen3.5:4b",
        "messages": [{"role": "user", "content": "q"}],
        "stream": False,
    }


def test_chat_passes_think_flag_and_lists_options() -> None:
    opener = FakeOpener([_chat_outcome("ok")])
    client = OllamaClient(opener=opener, sleep=FakeSleep())

    assert (
        client.chat(
            model="qwen3.5:4b",
            messages=[{"role": "user", "content": "q"}],
            json_mode=True,
            think=False,
        )
        == "ok"
    )
    payload = _request_json(opener.requests[0])
    assert payload["think"] is False
    assert payload["format"] == "json"

    with pytest.raises(OllamaError, match="think"):
        client.chat(
            model="qwen3.5:4b",
            messages=[{"role": "user", "content": "q"}],
            think="no",  # type: ignore[arg-type]
        )
    assert len(opener.requests) == 1


def test_chat_custom_timeout_is_passed() -> None:
    opener = FakeOpener([_chat_outcome()])
    client = OllamaClient(opener=opener, timeout=10.0, sleep=FakeSleep())
    client.chat(model="m", messages=[{"role": "user", "content": "q"}], timeout=1.5)
    assert opener.timeouts == [1.5]


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (b"not json", "некорректный JSON"),
        (b"\xff\xfe", "не-UTF-8"),
        ({"message": {"content": "   "}}, "пустой ответ"),
        ({"message": {}}, "message.content"),
        ({"done": True}, "без объекта message"),
        ({"error": "internal failure"}, "сообщил об ошибке"),
        (b"[]", "ожидается объект"),
    ],
)
def test_chat_malformed_responses_raise_response_error(outcome: Any, match: str) -> None:
    opener = FakeOpener([outcome])
    client = OllamaClient(opener=opener, max_retries=0, sleep=FakeSleep())

    with pytest.raises(OllamaResponseError, match=match):
        client.chat(model="m", messages=[{"role": "user", "content": "q"}])
    assert len(opener.requests) == 1


def test_chat_200_with_model_error_is_mapped_to_missing_model() -> None:
    opener = FakeOpener([{"error": "model 'qwen3.5:4b' not found, try pulling it first"}])
    client = OllamaClient(opener=opener, max_retries=0, sleep=FakeSleep())
    with pytest.raises(OllamaModelNotFoundError, match="ollama pull qwen3.5:4b"):
        client.chat(model="qwen3.5:4b", messages=[{"role": "user", "content": "q"}])


# --- /api/tags: health-check ------------------------------------------------


def test_check_health_lists_models_and_matches_exact_tag() -> None:
    models = {"models": [{"name": "qwen3.5:4b"}, {"name": "nomic-embed-text:latest"}]}
    opener = FakeOpener([models])
    client = OllamaClient(opener=opener, sleep=FakeSleep())

    names = client.check_health("qwen3.5:4b")

    assert names == ["qwen3.5:4b", "nomic-embed-text:latest"]
    assert len(opener.requests) == 1
    request = opener.requests[0]
    assert request.full_url == "http://localhost:11434/api/tags"
    assert request.get_method() == "GET"
    assert opener.timeouts == [DEFAULT_HEALTH_TIMEOUT]


def test_check_health_without_model_only_checks_server() -> None:
    opener = FakeOpener([{"models": []}])
    client = OllamaClient(opener=opener, sleep=FakeSleep())
    assert client.check_health() == []
    assert len(opener.requests) == 1


def test_check_health_matches_latest_tag_when_request_has_no_tag() -> None:
    opener = FakeOpener([{"models": [{"name": "qwen3.5:latest"}]}])
    client = OllamaClient(opener=opener, sleep=FakeSleep())
    assert client.check_health("qwen3.5") == ["qwen3.5:latest"]


def test_check_health_missing_model_has_pull_hint() -> None:
    opener = FakeOpener([{"models": [{"name": "other:latest"}]}])
    client = OllamaClient(opener=opener, sleep=FakeSleep())

    with pytest.raises(OllamaModelNotFoundError) as exc_info:
        client.check_health("qwen3.5:4b")

    message = str(exc_info.value)
    assert "qwen3.5:4b" in message
    assert "ollama pull qwen3.5:4b" in message
    assert "generation.model" in message
    assert len(opener.requests) == 1


def test_check_health_connection_error_is_unavailable_without_retries() -> None:
    opener = FakeOpener([URLError(ConnectionRefusedError("connection refused"))])
    sleep = FakeSleep()
    client = OllamaClient("http://127.0.0.1:11434", opener=opener, sleep=sleep)

    with pytest.raises(OllamaUnavailableError) as exc_info:
        client.check_health("qwen3.5:4b")

    message = str(exc_info.value)
    assert "http://127.0.0.1:11434" in message
    assert "ollama serve" in message
    assert "generation.base_url" in message
    assert "OLLAMA_BASE_URL" in message
    assert len(opener.requests) == 1
    assert sleep.calls == []


def test_list_models_invalid_payload() -> None:
    client = OllamaClient(opener=FakeOpener([[]]), sleep=FakeSleep())
    with pytest.raises(OllamaResponseError, match="ожидается объект"):
        client.list_models()

    client = OllamaClient(opener=FakeOpener([{"models": "bad"}]), sleep=FakeSleep())
    with pytest.raises(OllamaResponseError, match="models не список"):
        client.list_models()

    client = OllamaClient(opener=FakeOpener([{"models": [{"name": ""}, {"name": 1}, "x"]}]))
    assert client.list_models() == []


# --- Ретраи и HTTP-ошибки ---------------------------------------------------


def test_chat_retries_network_errors_with_exponential_backoff() -> None:
    opener = FakeOpener(
        [
            URLError(ConnectionRefusedError("refused")),
            TimeoutError("timed out"),
            _chat_outcome("после ретраев"),
        ]
    )
    sleep = FakeSleep()
    client = OllamaClient(
        opener=opener,
        sleep=sleep,
        max_retries=2,
        retry_backoff=0.5,
    )

    result = client.chat(model="m", messages=[{"role": "user", "content": "q"}])

    assert result == "после ретраев"
    assert len(opener.requests) == 3
    assert sleep.calls == [0.5, 1.0]


def test_chat_retries_5xx_and_429_then_raises_unavailable() -> None:
    opener = FakeOpener(
        [
            _http_error(500, {"error": "boom"}),
            _http_error(503, "service unavailable"),
            _http_error(429, {"error": "too many requests"}),
        ]
    )
    sleep = FakeSleep()
    client = OllamaClient(opener=opener, sleep=sleep, max_retries=2, retry_backoff=0.25)

    with pytest.raises(OllamaUnavailableError, match="HTTP 429"):
        client.chat(model="m", messages=[{"role": "user", "content": "q"}])

    assert len(opener.requests) == 3
    assert sleep.calls == [0.25, 0.5]


def test_chat_retries_5xx_then_succeeds() -> None:
    opener = FakeOpener([_http_error(502, "bad gateway"), _chat_outcome("ok")])
    sleep = FakeSleep()
    client = OllamaClient(opener=opener, sleep=sleep, max_retries=1, retry_backoff=0.1)
    assert client.chat(model="m", messages=[{"role": "user", "content": "q"}]) == "ok"
    assert len(opener.requests) == 2
    assert sleep.calls == [0.1]


def test_chat_model_404_is_not_retried_and_contains_hint() -> None:
    opener = FakeOpener(
        [
            _http_error(
                404,
                {"error": "model 'qwen3.5:4b' not found, try pulling it first"},
                "Not Found",
            )
        ]
    )
    sleep = FakeSleep()
    client = OllamaClient(opener=opener, sleep=sleep, max_retries=2)

    with pytest.raises(OllamaModelNotFoundError) as exc_info:
        client.chat(model="qwen3.5:4b", messages=[{"role": "user", "content": "q"}])

    message = str(exc_info.value)
    assert "ollama pull qwen3.5:4b" in message
    assert "model 'qwen3.5:4b' not found" in message
    assert len(opener.requests) == 1
    assert sleep.calls == []


def test_chat_other_4xx_raises_response_error_without_retry() -> None:
    opener = FakeOpener([_http_error(400, {"error": "invalid options"}, "Bad Request")])
    sleep = FakeSleep()
    client = OllamaClient(opener=opener, sleep=sleep, max_retries=2)

    with pytest.raises(OllamaResponseError, match="HTTP 400.*invalid options"):
        client.chat(model="m", messages=[{"role": "user", "content": "q"}])
    assert len(opener.requests) == 1
    assert sleep.calls == []


def test_chat_network_error_after_all_retries_is_unavailable() -> None:
    opener = FakeOpener([URLError("one"), URLError("two")])
    sleep = FakeSleep()
    client = OllamaClient(opener=opener, sleep=sleep, max_retries=1, retry_backoff=0)

    with pytest.raises(OllamaUnavailableError, match="ollama serve"):
        client.chat(model="m", messages=[{"role": "user", "content": "q"}])
    assert len(opener.requests) == 2
    assert sleep.calls == [0.0]


def test_http_error_without_json_body_uses_raw_text_or_reason() -> None:
    opener = FakeOpener([_http_error(400, "plain failure")])
    client = OllamaClient(opener=opener, max_retries=0, sleep=FakeSleep())
    with pytest.raises(OllamaResponseError, match="plain failure"):
        client.chat(model="m", messages=[{"role": "user", "content": "q"}])


# --- Валидация аргументов ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"base_url": ""}, "base_url"),
        ({"base_url": "localhost:11434"}, "http"),
        ({"base_url": "ftp://localhost:11434"}, "http"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"health_timeout": -1}, "health_timeout"),
        ({"max_retries": -1}, "max_retries"),
        ({"max_retries": True}, "max_retries"),
        ({"retry_backoff": -0.1}, "retry_backoff"),
    ],
)
def test_client_constructor_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(OllamaError, match=match):
        OllamaClient(**kwargs)


@pytest.mark.parametrize(
    ("model", "messages", "options", "timeout", "match"),
    [
        ("", [{"role": "user", "content": "q"}], None, None, "model"),
        ("m", [], None, None, "messages"),
        ("m", "bad", None, None, "messages"),
        ("m", [{"role": "hacker", "content": "q"}], None, None, "role"),
        ("m", [{"role": "user", "content": "  "}], None, None, "content"),
        ("m", ["bad"], None, None, "словарь"),
        ("m", [{"role": "user", "content": "q"}], "bad", None, "options"),
        ("m", [{"role": "user", "content": "q"}], None, 0, "timeout"),
    ],
)
def test_chat_argument_validation(
    model: Any,
    messages: Any,
    options: Any,
    timeout: Any,
    match: str,
) -> None:
    opener = FakeOpener([])
    client = OllamaClient(opener=opener, sleep=FakeSleep())
    with pytest.raises(OllamaError, match=match):
        client.chat(
            model=model,
            messages=messages,
            options=options,
            timeout=timeout,
        )
    assert opener.requests == []


def test_defaults_are_reasonable() -> None:
    client = OllamaClient()
    assert client.timeout == DEFAULT_TIMEOUT
    assert client.health_timeout == DEFAULT_HEALTH_TIMEOUT
    assert client.max_retries == DEFAULT_MAX_RETRIES
    assert client.base_url == "http://localhost:11434"
    assert DEFAULT_CONNECT_TIMEOUT < DEFAULT_TIMEOUT


def test_default_opener_works_with_live_local_http_server() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            assert self.path == "/api/tags"
            body = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        client = OllamaClient(f"http://127.0.0.1:{port}", sleep=FakeSleep())
        assert client.check_health("qwen3.5:4b") == ["qwen3.5:4b"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
