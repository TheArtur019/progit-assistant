"""Загрузка и валидация конфигурации ProGit Assistant.

Схема повторяет spec.md §5.10. Все поля имеют значения по умолчанию,
поэтому конфиг может переопределять только нужные параметры.
"""

from __future__ import annotations

import math
import os
import types
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

_CHUNKING_STRATEGIES = ("fixed", "headings", "recursive")
_EMBEDDING_DEVICES = ("auto", "cpu", "cuda", "mps")
_RETRIEVAL_MODES = ("dense", "sparse", "hybrid")
_PROMPT_STYLES = ("strict", "concise")


class ConfigError(ValueError):
    """Ошибка загрузки или валидации конфигурации."""


def _ollama_base_url_from_env() -> str | None:
    """Адрес Ollama из ``OLLAMA_BASE_URL``, если переменная задана."""
    value = os.environ.get("OLLAMA_BASE_URL")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _default_ollama_base_url() -> str:
    """Адрес Ollama из ``OLLAMA_BASE_URL`` или локальный адрес по умолчанию."""
    return _ollama_base_url_from_env() or DEFAULT_OLLAMA_BASE_URL


@dataclass
class CorpusConfig:
    path: str = "data/raw/progit2-ru"
    include: list[str] = field(default_factory=lambda: ["*.asc"])


@dataclass
class ChunkingConfig:
    strategy: str = "headings"
    size: int = 400
    overlap: int = 80


@dataclass
class EmbeddingConfig:
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    device: str = "auto"
    batch_size: int = 32


@dataclass
class RerankConfig:
    enabled: bool = False
    model: str = "Qwen/Qwen3-Reranker-0.6B"


@dataclass
class RetrievalConfig:
    mode: str = "hybrid"
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    rerank: RerankConfig = field(default_factory=RerankConfig)


@dataclass
class GenerationConfig:
    provider: str = "ollama"
    model: str = "qwen3.5:4b"
    base_url: str = field(default_factory=_default_ollama_base_url)
    temperature: float = 0.1
    prompt: str = "strict"
    min_score: float | None = None


@dataclass
class EvalConfig:
    dataset: str = "data/eval/questions.jsonl"
    judge_model: str = "qwen3.5:4b"
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])


@dataclass
class Config:
    seed: int = 42
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and is_dataclass(tp)


def _build_section(cls: type, raw: Any, path: str) -> Any:
    """Собрать dataclass-секцию из словаря, отвергая неизвестные поля."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        prefix = path or "config"
        raise ConfigError(f"{prefix}: ожидается словарь, получено {type(raw).__name__}")

    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        names = ", ".join(sorted(unknown))
        prefix = f"{path}." if path else ""
        raise ConfigError(f"Неизвестные поля конфигурации: {prefix}{names}")

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        field_path = f"{path}.{f.name}" if path else f.name
        hint = hints[f.name]
        if _is_dataclass_type(hint):
            kwargs[f.name] = _build_section(hint, value, field_path)
        else:
            kwargs[f.name] = _validate_scalar(value, hint, field_path)
    return cls(**kwargs)


def _validate_scalar(value: Any, hint: Any, path: str) -> Any:
    """Проверить тип скалярного поля (с учётом list[int], list[str])."""
    origin = get_origin(hint)
    args = get_args(hint)

    if origin is list:
        if not isinstance(value, list) or not all(isinstance(v, args[0]) for v in value):
            raise ConfigError(f"{path}: ожидается список типа {args[0].__name__}")
        return list(value)

    # Optional-поля (например, float | None): null допустим, иначе проверяем
    # значение по единственному не-None типу.
    if origin in (Union, types.UnionType):
        if value is None:
            if type(None) in args:
                return None
            raise ConfigError(f"{path}: null не допускается")
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _validate_scalar(value, non_none[0], path)
        raise ConfigError(f"{path}: неподдерживаемый составной тип")

    # bool — подкласс int, поэтому проверяем раньше int
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: ожидается bool, получено {type(value).__name__}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: ожидается int, получено {type(value).__name__}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: ожидается число, получено {type(value).__name__}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: ожидается строка, получено {type(value).__name__}")
        return value
    return value


def validate_config(cfg: Config) -> None:
    """Семантическая валидация значений конфигурации."""
    if cfg.chunking.strategy not in _CHUNKING_STRATEGIES:
        raise ConfigError(
            f"chunking.strategy: {cfg.chunking.strategy!r} не из {_CHUNKING_STRATEGIES}"
        )
    if cfg.chunking.size <= 0:
        raise ConfigError("chunking.size: должно быть > 0")
    if cfg.chunking.overlap < 0 or cfg.chunking.overlap >= cfg.chunking.size:
        raise ConfigError("chunking.overlap: должно быть в диапазоне [0, chunking.size)")

    if not cfg.embedding.model.strip():
        raise ConfigError("embedding.model: не может быть пустым")
    if cfg.embedding.device not in _EMBEDDING_DEVICES:
        raise ConfigError(f"embedding.device: {cfg.embedding.device!r} не из {_EMBEDDING_DEVICES}")
    if cfg.embedding.batch_size <= 0:
        raise ConfigError("embedding.batch_size: должно быть > 0")

    if cfg.retrieval.mode not in _RETRIEVAL_MODES:
        raise ConfigError(f"retrieval.mode: {cfg.retrieval.mode!r} не из {_RETRIEVAL_MODES}")
    if cfg.retrieval.top_k <= 0:
        raise ConfigError("retrieval.top_k: должно быть > 0")
    if cfg.retrieval.candidate_k < cfg.retrieval.top_k:
        raise ConfigError("retrieval.candidate_k: должно быть >= retrieval.top_k")
    if cfg.retrieval.rrf_k <= 0:
        raise ConfigError("retrieval.rrf_k: должно быть > 0")

    if not cfg.generation.model.strip():
        raise ConfigError("generation.model: не может быть пустым")
    if not cfg.generation.base_url.strip():
        raise ConfigError("generation.base_url: не может быть пустым")
    if cfg.generation.provider != "ollama":
        raise ConfigError(
            f"generation.provider: поддерживается только 'ollama', не {cfg.generation.provider!r}"
        )
    if not 0.0 <= cfg.generation.temperature <= 2.0:
        raise ConfigError("generation.temperature: должно быть в диапазоне [0, 2]")
    if cfg.generation.min_score is not None and not math.isfinite(cfg.generation.min_score):
        raise ConfigError("generation.min_score: должно быть конечным числом или null")
    if cfg.generation.prompt not in _PROMPT_STYLES:
        raise ConfigError(f"generation.prompt: {cfg.generation.prompt!r} не из {_PROMPT_STYLES}")

    k_values = cfg.eval.k_values
    if any(k <= 0 for k in k_values):
        raise ConfigError("eval.k_values: все значения должны быть > 0")
    if k_values != sorted(k_values) or len(set(k_values)) != len(k_values):
        raise ConfigError("eval.k_values: значения должны быть уникальными и по возрастанию")


def config_from_dict(data: dict[str, Any] | None) -> Config:
    """Построить и провалидировать Config из словаря (например, из YAML)."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"Корень конфигурации должен быть словарём, получено {type(data).__name__}"
        )
    cfg: Config = _build_section(Config, data, "")
    env_base_url = _ollama_base_url_from_env()
    if env_base_url is not None:
        cfg.generation.base_url = env_base_url
    validate_config(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    """Загрузить YAML-конфиг с проверкой схемы и значений."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Файл конфигурации не найден: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Некорректный YAML в {path}: {exc}") from exc
    return config_from_dict(raw)


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Обратное преобразование Config в словарь (для manifest.json и отчётов)."""
    if is_dataclass(cfg):
        return {f.name: config_to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, list):
        return [config_to_dict(v) for v in cfg]
    return cfg
