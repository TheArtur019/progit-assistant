"""Streamlit-демо ProGit Assistant (этап M3).

Запуск: ``uv run streamlit run app/streamlit_app.py``.

Страница позволяет выбрать конфиг из ``configs/`` и готовый индекс из
``artifacts/indexes/``, задать вопрос и получить ответ с источниками. Текст
источников подсвечивает слова вопроса. Если Ollama не запущена или модель не
скачана, приложение не падает, а показывает предупреждение с подсказкой.
"""

from __future__ import annotations

import html
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import streamlit as st

from progit_assistant.config import Config, ConfigError, config_to_dict, load_config
from progit_assistant.generation import (
    AnswerError,
    AnswerResult,
    OllamaClient,
    OllamaError,
    OllamaUnavailableError,
    answer_question,
)
from progit_assistant.indexing import (
    BM25Error,
    EmbeddingError,
    FaissError,
    LoadedIndex,
    StoreError,
    load_index,
    read_manifest,
)
from progit_assistant.retrieval import RetrievalError, Retriever, build_retriever

APP_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = APP_ROOT / "configs"
INDEXES_DIR = APP_ROOT / "artifacts" / "indexes"
RESULTS_DIR = APP_ROOT / "results"
HEALTH_TIMEOUT = 1.5
OLLAMA_HEALTH_TTL_SECONDS = 10

_TOKEN_RE = re.compile(r"[0-9a-zа-я]+")
_WORD_CHAR_RE = re.compile(r"[0-9a-zа-я]")
_STOPWORDS = frozenset(
    {
        "без",
        "более",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "будет",
        "будут",
        "вас",
        "вам",
        "весь",
        "все",
        "всех",
        "где",
        "да",
        "даже",
        "для",
        "до",
        "его",
        "ее",
        "её",
        "если",
        "есть",
        "еще",
        "ещё",
        "же",
        "зачем",
        "здесь",
        "или",
        "им",
        "их",
        "как",
        "какая",
        "какие",
        "какой",
        "когда",
        "который",
        "которая",
        "которые",
        "кто",
        "либо",
        "между",
        "меня",
        "может",
        "можно",
        "мой",
        "моя",
        "над",
        "надо",
        "нас",
        "нет",
        "ним",
        "них",
        "нужно",
        "она",
        "они",
        "оно",
        "около",
        "перед",
        "по",
        "под",
        "после",
        "почему",
        "при",
        "про",
        "так",
        "также",
        "там",
        "тебя",
        "тем",
        "то",
        "тогда",
        "тоже",
        "только",
        "том",
        "тот",
        "тут",
        "уже",
        "через",
        "чего",
        "чем",
        "чему",
        "что",
        "чтобы",
        "эта",
        "эти",
        "это",
        "этот",
        "эту",
        "and",
        "are",
        "can",
        "does",
        "for",
        "from",
        "how",
        "not",
        "that",
        "the",
        "this",
        "was",
        "were",
        "what",
        "why",
        "with",
        "you",
        "your",
    }
)

_CSS = """
<style>
mark { background-color: #ffe08a; color: #1f2328; padding: 0 2px; border-radius: 3px; }
.source-text { white-space: pre-wrap; line-height: 1.55; }
</style>
"""


# --- Чистые вспомогательные функции (тестируются без запуска Streamlit) -----


def _env_path(name: str, default: Path) -> Path:
    """Каталог из переменной окружения или путь по умолчанию."""
    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return Path(value.strip()).expanduser().resolve()
    return default


def _fold_text(text: str) -> str:
    """Привести текст к нижнему регистру и ``ё → е`` с сохранением длины."""
    chars: list[str] = []
    for char in text:
        lowered = char.lower()
        if len(lowered) != 1:
            chars.append(char)
        elif lowered == "ё":
            chars.append("е")
        else:
            chars.append(lowered)
    return "".join(chars)


def _highlight_terms(query: str) -> list[str]:
    """Выделить из вопроса основы значимых слов для подсветки в источниках."""
    if not isinstance(query, str):
        return []
    terms: list[str] = []
    for token in _TOKEN_RE.findall(_fold_text(query)):
        if len(token) < 3 or token in _STOPWORDS:
            continue
        stem = token if len(token) <= 4 else token[: max(4, len(token) - 3)]
        if stem not in terms:
            terms.append(stem)
    return terms


def highlight_fragment(text: str, query: str) -> str:
    """Экранировать HTML и подсветить в тексте слова из вопроса тегом ``<mark>``."""
    if not isinstance(text, str):
        raise TypeError("text должен быть строкой")
    escaped = html.escape(text)
    if not text:
        return escaped
    terms = _highlight_terms(query)
    if not terms:
        return escaped

    folded = _fold_text(text)
    ordered = sorted(set(terms), key=len, reverse=True)
    pattern = re.compile(r"(?<![0-9a-zа-я])(?:" + "|".join(re.escape(t) for t in ordered) + ")")
    parts: list[str] = []
    position = 0
    for match in pattern.finditer(folded):
        start = match.start()
        end = match.end()
        while end < len(folded) and _WORD_CHAR_RE.match(folded[end]):
            end += 1
        if start < position:
            continue
        parts.append(html.escape(text[position:start]))
        parts.append(f"<mark>{html.escape(text[start:end])}</mark>")
        position = end
    parts.append(html.escape(text[position:]))
    return "".join(parts)


def find_config_files(configs_dir: str | Path) -> list[Path]:
    """Найти YAML-конфиги в каталоге в стабильном порядке."""
    root = Path(configs_dir)
    if not root.is_dir():
        return []
    found: dict[str, Path] = {}
    for pattern in ("*.yaml", "*.yml"):
        for path in root.glob(pattern):
            if path.is_file():
                found[path.name] = path.resolve()
    return [found[name] for name in sorted(found)]


def select_default_config(configs: list[Path]) -> Path | None:
    """Выбрать конфиг по умолчанию: ``local.yaml``, иначе ``base.yaml``, иначе первый."""
    if not configs:
        return None
    by_name = {path.name: path for path in configs}
    if "local.yaml" in by_name:
        return by_name["local.yaml"]
    if "base.yaml" in by_name:
        return by_name["base.yaml"]
    return configs[0]


def find_index_directories(indexes_dir: str | Path) -> list[Path]:
    """Найти каталоги готовых индексов (с ``manifest.json``)."""
    root = Path(indexes_dir)
    if not root.is_dir():
        return []
    directories = [
        path for path in root.iterdir() if path.is_dir() and (path / "manifest.json").is_file()
    ]
    return sorted(directories, key=lambda path: path.name)


def read_index_manifest(directory: str | Path) -> dict[str, Any]:
    """Безопасно прочитать manifest индекса; при ошибке вернуть пустой словарь."""
    try:
        return read_manifest(Path(directory) / "manifest.json")
    except StoreError:
        return {}


def index_label(directory: str | Path, manifest: Mapping[str, Any] | None = None) -> str:
    """Короткая подпись индекса для выпадающего списка."""
    path = Path(directory)
    data = dict(manifest) if manifest is not None else read_index_manifest(path)
    key = data.get("key") if isinstance(data.get("key"), str) else path.name
    counts = data.get("counts") if isinstance(data.get("counts"), Mapping) else {}
    embedding = data.get("embedding") if isinstance(data.get("embedding"), Mapping) else {}
    chunks = counts.get("chunks", "?")
    raw_model = embedding.get("model", "?")
    model = Path(str(raw_model)).name or str(raw_model)
    return f"{key} · чанков: {chunks} · {model}"


def manifest_matches_config(manifest: Mapping[str, Any], cfg: Config) -> bool:
    """Совпадают ли чанкинг и модель эмбеддингов индекса с конфигом."""
    config = manifest.get("config")
    if not isinstance(config, Mapping):
        return False
    chunking = config.get("chunking")
    embedding = config.get("embedding")
    if not isinstance(chunking, Mapping) or not isinstance(embedding, Mapping):
        return False
    return (
        chunking.get("strategy") == cfg.chunking.strategy
        and chunking.get("size") == cfg.chunking.size
        and chunking.get("overlap") == cfg.chunking.overlap
        and embedding.get("model") == cfg.embedding.model
    )


def embedding_matches_config(manifest: Mapping[str, Any], cfg: Config) -> bool:
    """Совпадает ли модель эмбеддингов индекса с моделью конфига."""
    config = manifest.get("config")
    model: Any = None
    if isinstance(config, Mapping):
        embedding = config.get("embedding")
        if isinstance(embedding, Mapping):
            model = embedding.get("model")
    if model is None:
        embedding = manifest.get("embedding")
        if isinstance(embedding, Mapping):
            model = embedding.get("model")
    return model == cfg.embedding.model


def choose_default_index(indexes: list[Path], cfg: Config | None) -> Path | None:
    """Выбрать индекс, соответствующий конфигу, иначе первый доступный."""
    if not indexes:
        return None
    if cfg is not None:
        for directory in indexes:
            if manifest_matches_config(read_index_manifest(directory), cfg):
                return directory
    return indexes[0]


def find_latest_eval(results_dir: str | Path) -> tuple[Path, dict[str, Any]] | None:
    """Найти самый свежий ``results/<run>/metrics.json`` (если он есть)."""
    root = Path(results_dir)
    if not root.is_dir():
        return None
    candidates: list[Path] = []
    for child in root.iterdir():
        if child.is_dir():
            metrics_path = child / "metrics.json"
            if metrics_path.is_file():
                candidates.append(metrics_path)
    candidates.sort(
        key=lambda path: (path.stat().st_mtime_ns, path.parent.name),
        reverse=True,
    )
    for metrics_path in candidates:
        try:
            raw = metrics_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return metrics_path.parent, data
    return None


def retrieval_signature(cfg: Config) -> str:
    """Ключ кэша ретривера: только параметры эмбеддингов и поиска."""
    payload = {
        "embedding": {
            "model": cfg.embedding.model,
            "device": cfg.embedding.device,
            "batch_size": cfg.embedding.batch_size,
        },
        "retrieval": config_to_dict(cfg)["retrieval"],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def check_ollama_health(
    base_url: str,
    model: str,
    *,
    health_timeout: float = HEALTH_TIMEOUT,
) -> tuple[bool, str]:
    """Проверить доступность Ollama и наличие модели; вернуть статус и сообщение."""
    client = OllamaClient(base_url, health_timeout=health_timeout)
    try:
        client.check_health(model)
    except OllamaError as exc:
        return False, str(exc)
    return True, f"Ollama доступен, модель {model!r} готова."


# --- Кэширование тяжёлых ресурсов Streamlit ----------------------------------


@st.cache_data(ttl=OLLAMA_HEALTH_TTL_SECONDS, show_spinner=False)
def _check_ollama_cached(base_url: str, model: str) -> tuple[bool, str]:
    return check_ollama_health(base_url, model)


@st.cache_resource(show_spinner=False)
def _load_index_cached(index_dir: str, manifest_mtime_ns: int) -> LoadedIndex:
    return load_index(index_dir)


@st.cache_resource(show_spinner="Загрузка модели поиска…")
def _load_retriever_cached(
    index_dir: str,
    manifest_mtime_ns: int,
    config_path: str,
    retrieval_key: str,
) -> Retriever:
    cfg = load_config(config_path)
    index = _load_index_cached(index_dir, manifest_mtime_ns)
    return build_retriever(index, cfg)


# --- UI ----------------------------------------------------------------------


def _render_answer(result: AnswerResult, query: str) -> None:
    st.divider()
    if result.found:
        st.success("Ответ найден в документации.")
    elif result.used_llm:
        st.warning("Модель не нашла ответа в найденном контексте (found=false).")
    else:
        st.info("Отказ без вызова LLM: поиск не дал достаточно релевантных фрагментов.")

    st.subheader("Ответ")
    with st.container(border=True):
        st.markdown(result.answer)

    st.subheader("Источники")
    if not result.sources:
        st.caption("Цитируемых источников нет.")
        return
    for source in result.sources:
        title = (
            f"[{source.number}] {source.section_id} — {source.source_file} "
            f"(score {source.score:.4f})"
        )
        with st.expander(title, expanded=source.number == result.sources[0].number):
            st.caption(f"chunk_id: {source.chunk_id} · score: {source.score:.4f}")
            st.markdown(
                f"<div class='source-text'>{highlight_fragment(source.text, query)}</div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(page_title="ProGit Assistant", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    configs_dir = _env_path("PROGIT_CONFIGS_DIR", CONFIGS_DIR)
    indexes_dir = _env_path("PROGIT_INDEXES_DIR", INDEXES_DIR)
    results_dir = _env_path("PROGIT_RESULTS_DIR", RESULTS_DIR)

    config_paths = find_config_files(configs_dir)
    index_dirs = find_index_directories(indexes_dir)

    st.title("ProGit Assistant")
    st.caption(
        "RAG-ассистент по русскому переводу Pro Git: ответы только по найденным "
        "разделам книги, со ссылками на источники."
    )

    cfg: Config | None = None
    selected_config: Path | None = None
    selected_index: Path | None = None
    manifest: dict[str, Any] = {}
    can_ask = False

    with st.sidebar:
        st.header("Конфигурация и индекс")
        if config_paths:
            default_config = select_default_config(config_paths)
            config_names = [path.name for path in config_paths]
            default_config_index = (
                config_names.index(default_config.name) if default_config is not None else 0
            )
            chosen_config = st.selectbox(
                "Конфигурация",
                config_names,
                index=default_config_index,
                key="config_select",
            )
            selected_config = configs_dir / chosen_config
            try:
                cfg = load_config(selected_config)
            except ConfigError as exc:
                st.error(f"Ошибка конфигурации {selected_config.name}: {exc}")
        else:
            st.error(
                f"В каталоге {configs_dir} нет YAML-конфигов (ожидается base.yaml или local.yaml)."
            )

        index_options: dict[str, Path] = {}
        for directory in index_dirs:
            label = index_label(directory)
            if label in index_options:
                label = f"{label} ({directory.name})"
            index_options[label] = directory

        if index_options:
            labels = list(index_options)
            default_index = choose_default_index(index_dirs, cfg)
            default_label = next(
                label for label, path in index_options.items() if path == default_index
            )
            config_key = selected_config.stem if selected_config is not None else "none"
            chosen_label = st.selectbox(
                "Индекс",
                labels,
                index=labels.index(default_label),
                key=f"index_select_{config_key}",
            )
            selected_index = index_options[chosen_label]
            manifest = read_index_manifest(selected_index)
            if not manifest:
                st.error(f"Не удалось прочитать manifest.json индекса {selected_index}.")
            else:
                counts = (
                    manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
                )
                embedding = (
                    manifest.get("embedding")
                    if isinstance(manifest.get("embedding"), Mapping)
                    else {}
                )
                st.caption(f"Ключ: {manifest.get('key', selected_index.name)}")
                st.caption(
                    f"Файлов: {counts.get('files', '?')} · разделов: {counts.get('sections', '?')} "
                    f"· чанков: {counts.get('chunks', '?')}"
                )
                st.caption(
                    f"Эмбеддинги: {embedding.get('model', '?')} · dim {embedding.get('dimension', '?')} "
                    f"· device {embedding.get('device', '?')}"
                )
        else:
            st.info(
                "Готовых индексов нет. Постройте индекс командой "
                "`uv run rag index --config configs/local.yaml` (или `configs/base.yaml`)."
            )

        if cfg is not None:
            rerank_state = "вкл" if cfg.retrieval.rerank.enabled else "выкл"
            st.caption(
                f"Поиск: {cfg.retrieval.mode} (top-{cfg.retrieval.top_k}), реранкер: {rerank_state}"
            )
            st.caption(
                f"Генерация: {cfg.generation.model}, prompt={cfg.generation.prompt}, "
                f"temperature={cfg.generation.temperature}"
            )

        if cfg is not None and selected_index is not None and manifest:
            if not embedding_matches_config(manifest, cfg):
                st.error(
                    "Индекс собран с другой моделью эмбеддингов, чем указано в конфиге. "
                    "Выберите совместимый индекс или пересоберите его: "
                    f"`uv run rag index --config {selected_config}`."
                )
            else:
                can_ask = True
                if not manifest_matches_config(manifest, cfg):
                    st.caption(
                        "Индекс собран с другим чанкингом — поиск работает, но состав "
                        "фрагментов отличается от выбранного конфига."
                    )

        with st.expander("Последний eval-прогон"):
            latest_eval = find_latest_eval(results_dir)
            if latest_eval is None:
                st.caption("Отчётов пока нет. Они появятся после `rag eval` (этап M5).")
            else:
                run_dir, metrics = latest_eval
                st.caption(f"Прогон: {run_dir.name}")
                st.json(metrics, expanded=1)

    ollama_ok = True
    ollama_message = ""
    if cfg is not None:
        ollama_ok, ollama_message = _check_ollama_cached(
            cfg.generation.base_url,
            cfg.generation.model,
        )
        if not ollama_ok:
            st.warning(f"Ollama недоступен или модель не готова. {ollama_message}")

    selection = (
        str(selected_index) if selected_index is not None else None,
        str(selected_config) if selected_config is not None else None,
    )
    if st.session_state.get("answer_selection") != selection:
        st.session_state.pop("answer_result", None)
        st.session_state.pop("answer_query", None)
        st.session_state["answer_selection"] = selection

    if selected_index is None:
        st.info(
            "Готовый индекс не найден. Постройте его командой "
            "`uv run rag index --config <конфиг>` и обновите страницу."
        )
    elif cfg is None:
        st.error("Не удалось загрузить конфигурацию — исправьте ошибку в боковой панели.")
    elif not can_ask:
        st.error(
            "Выбранный индекс несовместим с конфигурацией. Выберите другой индекс "
            "или пересоберите индекс для этого конфига."
        )

    if selected_index is not None and cfg is not None:
        with st.form("ask_form"):
            question = st.text_area(
                "Вопрос по книге",
                placeholder="Например: Как отменить изменения в файле, не трогая индекс?",
                height=110,
                key="question_input",
            )
            submitted = st.form_submit_button(
                "Найти ответ",
                type="primary",
                disabled=not can_ask,
            )

        if submitted:
            cleaned_question = question.strip()
            st.session_state.pop("answer_result", None)
            if not cleaned_question:
                st.warning("Введите вопрос.")
            elif not can_ask or selected_config is None or manifest is None:
                st.error("Выберите совместимый индекс и конфигурацию.")
            else:
                try:
                    manifest_mtime = (selected_index / "manifest.json").stat().st_mtime_ns
                    retriever = _load_retriever_cached(
                        str(selected_index),
                        manifest_mtime,
                        str(selected_config),
                        retrieval_signature(cfg),
                    )
                    client = OllamaClient(cfg.generation.base_url)
                    result = answer_question(cleaned_question, retriever, client, cfg)
                except (
                    ConfigError,
                    StoreError,
                    FaissError,
                    BM25Error,
                    EmbeddingError,
                    RetrievalError,
                ) as exc:
                    st.error(f"Ошибка загрузки индекса или поиска: {exc}")
                except OllamaUnavailableError as exc:
                    st.error(f"Ollama недоступен: {exc}")
                except (OllamaError, AnswerError, OSError) as exc:
                    st.error(f"Ошибка генерации ответа: {exc}")
                else:
                    st.session_state["answer_result"] = result
                    st.session_state["answer_query"] = cleaned_question
                    st.session_state["answer_selection"] = selection

    stored_result = st.session_state.get("answer_result")
    stored_query = st.session_state.get("answer_query", "")
    if isinstance(stored_result, AnswerResult):
        _render_answer(stored_result, stored_query if isinstance(stored_query, str) else "")

    if cfg is not None and not ollama_ok and not stored_result:
        st.caption(
            f"Подсказка: запустите Ollama (`ollama serve`) и скачайте модель "
            f"(`ollama pull {cfg.generation.model}`), затем обновите страницу."
        )


if __name__ == "__main__":
    main()
