from pathlib import Path

import pytest

from progit_assistant.config import (
    ConfigError,
    config_from_dict,
    config_to_dict,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]


def test_empty_config_uses_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    cfg = config_from_dict({})
    assert cfg.seed == 42
    assert cfg.chunking.strategy == "headings"
    assert cfg.chunking.size == 400
    assert cfg.chunking.overlap == 80
    assert cfg.embedding.model == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.retrieval.mode == "hybrid"
    assert cfg.retrieval.top_k == 5
    assert cfg.retrieval.candidate_k == 20
    assert cfg.retrieval.rrf_k == 60
    assert cfg.retrieval.rerank.enabled is False
    assert cfg.generation.base_url == "http://localhost:11434"
    assert cfg.generation.prompt == "strict"
    assert cfg.generation.min_score is None
    assert cfg.eval.k_values == [1, 3, 5, 10]


def test_ollama_base_url_overrides_yaml_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "  http://ollama.local:11434  ")
    cfg = config_from_dict({})
    assert cfg.generation.base_url == "http://ollama.local:11434"

    explicit = config_from_dict({"generation": {"base_url": "http://localhost:9999"}})
    assert explicit.generation.base_url == "http://ollama.local:11434"


def test_explicit_ollama_base_url_used_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    cfg = config_from_dict({"generation": {"base_url": "http://localhost:9999"}})
    assert cfg.generation.base_url == "http://localhost:9999"


def test_base_yaml_is_valid() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert cfg.chunking.strategy == "headings"
    assert cfg.embedding.model
    assert cfg.embedding.device == "auto"
    assert cfg.embedding.batch_size == 32
    assert cfg.retrieval.rerank.enabled is False
    assert cfg.retrieval.rerank.model == "Qwen/Qwen3-Reranker-0.6B"
    assert cfg.generation.model == "qwen3.5:4b"
    assert cfg.generation.prompt == "strict"
    assert cfg.generation.min_score is None
    assert cfg.eval.dataset == "data/eval/questions.jsonl"


def test_empty_embedding_model_rejected() -> None:
    with pytest.raises(ConfigError, match="embedding.model"):
        config_from_dict({"embedding": {"model": "   "}})


def test_partial_override_keeps_defaults() -> None:
    cfg = config_from_dict(
        {
            "chunking": {"strategy": "fixed"},
            "retrieval": {"mode": "dense", "rerank": {"enabled": True}},
        }
    )
    assert cfg.chunking.strategy == "fixed"
    assert cfg.chunking.size == 400
    assert cfg.retrieval.mode == "dense"
    assert cfg.retrieval.rerank.enabled is True
    assert cfg.retrieval.rerank.model == "Qwen/Qwen3-Reranker-0.6B"


def test_unknown_top_level_field_rejected() -> None:
    with pytest.raises(ConfigError, match="Неизвестные поля"):
        config_from_dict({"unknown": 1})


def test_unknown_nested_field_rejected() -> None:
    with pytest.raises(ConfigError, match=r"chunking\.stratery"):
        config_from_dict({"chunking": {"stratery": "fixed"}})


def test_wrong_type_rejected() -> None:
    with pytest.raises(ConfigError, match="chunking.size"):
        config_from_dict({"chunking": {"size": "400"}})


def test_bool_is_not_int() -> None:
    with pytest.raises(ConfigError, match="seed"):
        config_from_dict({"seed": True})


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"chunking": {"strategy": "semantic"}}, "chunking.strategy"),
        ({"chunking": {"size": 100, "overlap": 100}}, "chunking.overlap"),
        ({"embedding": {"device": "tpu"}}, "embedding.device"),
        ({"retrieval": {"mode": "bm25"}}, "retrieval.mode"),
        ({"retrieval": {"top_k": 30, "candidate_k": 20}}, "candidate_k"),
        ({"generation": {"prompt": "verbose"}}, "generation.prompt"),
        ({"generation": {"provider": "openai"}}, "generation.provider"),
        ({"generation": {"model": "  "}}, "generation.model"),
        ({"generation": {"base_url": "  "}}, "generation.base_url"),
        ({"generation": {"min_score": "0.2"}}, "generation.min_score"),
        ({"eval": {"k_values": [5, 1]}}, "eval.k_values"),
    ],
)
def test_invalid_values_rejected(data: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        config_from_dict(data)


def test_min_score_accepts_number_and_rejects_non_finite() -> None:
    cfg = config_from_dict({"generation": {"min_score": 0}})
    assert cfg.generation.min_score == 0.0
    assert isinstance(cfg.generation.min_score, float)

    with pytest.raises(ConfigError, match="generation.min_score"):
        config_from_dict({"generation": {"min_score": float("nan")}})
    with pytest.raises(ConfigError, match="generation.min_score"):
        config_from_dict({"generation": {"min_score": float("inf")}})


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="не найден"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(bad)


def test_config_to_dict_roundtrip() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    data = config_to_dict(cfg)
    assert data["retrieval"]["rerank"]["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert config_from_dict(data) == cfg
