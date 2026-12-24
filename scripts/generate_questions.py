#!/usr/bin/env python3
"""Генерация кандидатов для eval-датасета Pro Git (этап M4).

Скрипт сэмплирует чанки по главам и приложениям (детерминированно по ``--seed``),
просит локальную LLM через Ollama составить по каждому фрагменту один вопрос,
эталонный ответ и дословную цитату, проверяет цитату на точное вхождение в
фрагмент и убирает дубликаты. Результат — файл кандидатов (по умолчанию
``data/eval/candidates.jsonl``), который человек проверяет вручную и переносит
в ``data/eval/questions.jsonl``.

Пример:
    uv run python scripts/generate_questions.py --n 40
    uv run python scripts/generate_questions.py --n 64 --seed 42 --output data/eval/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from progit_assistant.chunking import Chunk, ChunkingError, chunk_sections
from progit_assistant.config import Config, ConfigError, load_config
from progit_assistant.evaluation.dataset import (
    ANSWERABLE,
    APPENDIX_ROOTS,
    CHAPTER_ROOTS,
    KNOWN_ROOTS,
    DatasetError,
    EvalQuestion,
    load_questions,
    normalize_question,
    parse_question,
    section_root,
    write_questions,
)
from progit_assistant.generation import (
    OllamaClient,
    OllamaError,
    OllamaUnavailableError,
)
from progit_assistant.indexing.store import StoreError, resolve_corpus_path
from progit_assistant.ingest.asciidoc import parse_corpus
from progit_assistant.ingest.loader import LoadError

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "eval" / "candidates.jsonl"
DEFAULT_N = 40
DEFAULT_SEED = 42
DEFAULT_MAX_ATTEMPTS = 2
MIN_CHUNK_CHARS = 180
MIN_QUESTION_CHARS = 15
MAX_QUESTION_CHARS = 300
MIN_ANSWER_CHARS = 15
MAX_ANSWER_CHARS = 1000
MIN_QUOTE_CHARS = 20
MAX_QUOTE_CHARS = 600
GENERATION_TEMPERATURE = 0.2
GENERATION_TOP_P = 0.9
GENERATION_NUM_CTX = 8192
GENERATION_TIMEOUT = 180.0

_SYSTEM_PROMPT = (
    "Ты помогаешь составлять проверочный датасет для RAG-ассистента по книге Pro Git "
    "(русский перевод). Ты возвращаешь только валидный JSON без пояснений и без "
    "markdown-обёртки."
)

_USER_TEMPLATE = """По фрагменту книги ниже придумай ОДИН естественный вопрос пользователя на русском языке, ответ на который полностью содержится во фрагменте.

Требования к вопросу:
- содержательный вопрос (не «да/нет»), одно предложение, заканчивается знаком «?»;
- не упоминай «этот фрагмент», «данный текст», «эта глава», «согласно тексту»;
- не копируй заголовок раздела как вопрос.

Требования к ответу:
- 1–3 предложения на русском языке, только факты из фрагмента, без домыслов;
- не начинай с «В документации сказано» или «Согласно тексту».

Требования к цитате:
- quote — ДОСЛОВНАЯ подстрока из фрагмента (скопируй символы без изменений: пробелы, дефисы, экранирование, регистр);
- 1–2 соседних предложения длиной примерно 20–400 символов;
- без многоточий, без пересказа, без пропусков слов и без правок орфографии.

Если фрагмент не подходит для осмысленного вопроса (короткий список, обрывок таблицы, нет законченной мысли), верни {{"skip": true}}.

Верни строго JSON одного из двух видов:
{{"question": "...", "answer": "...", "quote": "..."}}
{{"skip": true}}

Раздел: {section}
Фрагмент:
<<<
{text}
>>>
"""

_RETRY_NOTE = (
    "\nПредыдущая попытка отклонена: {reason}. "
    "Верни новый корректный JSON, строго следуя требованиям; особенно проверь, "
    "что quote является точной подстрокой фрагмента."
)

_FORBIDDEN_QUESTION_PHRASES = (
    "в этом фрагменте",
    "в данном фрагменте",
    "в этом разделе",
    "в данном разделе",
    "согласно тексту",
    "согласно фрагменту",
    "в этой главе",
    "в главе",
    "на основании текста",
    "данный фрагмент",
)
_YES_NO_PREFIXES = (
    "можно ли",
    "нужно ли",
    "следует ли",
    "является ли",
    "верно ли",
    "правда ли",
    "стоит ли",
    "обязательно ли",
)
_REFUSAL_PHRASES = (
    "нет ответа",
    "не содержит ответа",
    "невозможно ответить",
    "нельзя ответить",
    "в документации нет",
)


class GenerationError(RuntimeError):
    """Ошибка подготовки или генерации кандидатов."""


@dataclass(frozen=True)
class CandidateDraft:
    """Проверенный кандидат до присвоения id и section_id."""

    question: str
    answer: str
    quote: str


@dataclass
class GenerationResult:
    """Итоги генерации: принятые вопросы и счётчики отказов."""

    questions: list[EvalQuestion] = field(default_factory=list)
    requested: int = 0
    attempts: int = 0
    skipped: int = 0
    failed: int = 0
    duplicates: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> int:
        return len(self.questions)


# --- Подготовка чанков --------------------------------------------------------


def load_corpus_chunks(cfg: Config, *, corpus_path: str | Path | None = None) -> list[Chunk]:
    """Распарсить корпус и нарезать его чанками по параметрам конфига."""
    root = (
        Path(corpus_path).expanduser().resolve()
        if corpus_path is not None
        else resolve_corpus_path(cfg.corpus.path)
    )
    if not root.is_dir():
        raise GenerationError(
            f"Каталог корпуса не найден: {root}. "
            "Скачайте корпус: `uv run python scripts/fetch_corpus.py`."
        )
    sections = parse_corpus(root)
    chunks = chunk_sections(
        sections,
        cfg.chunking.strategy,
        size=cfg.chunking.size,
        overlap=cfg.chunking.overlap,
    )
    if not chunks:
        raise GenerationError("Чанкинг не дал ни одного чанка — проверьте корпус и настройки")
    return chunks


def allocate_quotas(n: int, available: Mapping[str, int] | None = None) -> dict[str, int]:
    """Распределить ``n`` вопросов по корням: главы равномерно, приложения — по 2.

    Для ``n >= 2 * len(KNOWN_ROOTS)`` каждому приложению планируется 2 вопроса,
    а остальные делятся по главам; если в каком-то корне не хватает чанков,
    остаток перераспределяется. Для маленьких ``n`` используется круговое
    распределение (сначала главы, потом приложения).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise GenerationError("n: ожидается целое число >= 0")
    roots = list(KNOWN_ROOTS)
    if available is None:
        avail = {root: n for root in roots}
    else:
        avail = {root: max(0, int(available.get(root, 0))) for root in roots}
    if n > sum(avail.values()):
        raise GenerationError(
            f"Недостаточно подходящих чанков: запрошено {n}, доступно {sum(avail.values())}"
        )
    quotas = {root: 0 for root in roots}
    remaining = n
    if remaining == 0:
        return quotas

    if n >= 2 * len(roots):
        for root in APPENDIX_ROOTS:
            quotas[root] = min(2, avail[root])
            remaining -= quotas[root]
        while remaining > 0:
            progressed = False
            for root in CHAPTER_ROOTS:
                if remaining <= 0:
                    break
                if quotas[root] < avail[root]:
                    quotas[root] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
    else:
        order = list(CHAPTER_ROOTS) + list(APPENDIX_ROOTS)
        while remaining > 0:
            progressed = False
            for root in order:
                if remaining <= 0:
                    break
                if quotas[root] < avail[root]:
                    quotas[root] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    while remaining > 0:
        progressed = False
        for root in roots:
            if remaining <= 0:
                break
            if quotas[root] < avail[root]:
                quotas[root] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def eligible_section_chunks(
    chunks: Sequence[Chunk],
    *,
    min_chars: int = MIN_CHUNK_CHARS,
    exclude_sections: Collection[str] = (),
) -> dict[str, list[Chunk]]:
    """Сгруппировать по корням лучший (самый длинный) подходящий чанк каждого раздела."""
    excluded = set(exclude_sections)
    best: dict[str, Chunk] = {}
    for chunk in chunks:
        if not isinstance(chunk, Chunk):
            raise GenerationError("Ожидался объект Chunk")
        root = section_root(chunk.section_id)
        if root not in KNOWN_ROOTS or chunk.section_id in excluded:
            continue
        text = chunk.text.strip()
        if len(text) < min_chars or not any(char.isalpha() for char in text):
            continue
        current = best.get(chunk.section_id)
        if current is None or len(text) > len(current.text.strip()):
            best[chunk.section_id] = chunk
    grouped: dict[str, list[Chunk]] = {root: [] for root in KNOWN_ROOTS}
    for chunk in best.values():
        grouped[section_root(chunk.section_id)].append(chunk)
    return grouped


def sample_chunks(
    chunks: Sequence[Chunk],
    n: int,
    *,
    seed: int = DEFAULT_SEED,
    exclude_sections: Collection[str] = (),
    min_chars: int = MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Детерминированно выбрать ``n`` чанков разных разделов с покрытием глав и приложений."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise GenerationError("n: ожидается целое число >= 0")
    grouped = eligible_section_chunks(
        chunks, min_chars=min_chars, exclude_sections=exclude_sections
    )
    available = {root: len(grouped[root]) for root in KNOWN_ROOTS}
    quotas = allocate_quotas(n, available)
    rng = random.Random(seed)
    selected: list[Chunk] = []
    for root in KNOWN_ROOTS:
        pool = sorted(grouped[root], key=lambda chunk: (chunk.section_id, chunk.chunk_index))
        rng.shuffle(pool)
        selected.extend(pool[: quotas[root]])
    root_order = {root: index for index, root in enumerate(KNOWN_ROOTS)}
    selected.sort(
        key=lambda chunk: (
            root_order[section_root(chunk.section_id)],
            chunk.section_id,
            chunk.chunk_index,
        )
    )
    return selected


# --- Промпт и разбор ответа LLM ----------------------------------------------


def build_generation_messages(
    chunk: Chunk,
    *,
    previous_error: str | None = None,
) -> list[dict[str, str]]:
    """Собрать сообщения для Ollama по одному фрагменту."""
    section = chunk.section or chunk.subsection or chunk.section_id
    user = _USER_TEMPLATE.format(section=section, text=chunk.text.strip())
    if previous_error:
        user += _RETRY_NOTE.format(reason=previous_error)
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _extract_json_object(raw: Any) -> dict[str, Any] | None:
    """Достать JSON-объект из ответа модели (в т.ч. из markdown-обёртки)."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def validate_candidate(
    payload: Mapping[str, Any] | None,
    chunk: Chunk,
    *,
    existing_questions: Collection[str] = (),
) -> tuple[CandidateDraft | None, str]:
    """Проверить ответ LLM; вернуть ``(draft, "")`` или ``(None, причина)``.

    Причина ``"skip"`` означает, что модель штатно отказалась составлять вопрос.
    """
    if payload is None:
        return None, "некорректный JSON"
    if payload.get("skip") is True:
        return None, "skip"
    raw_question = payload.get("question")
    raw_answer = payload.get("answer")
    raw_quote = payload.get("quote")
    if not all(isinstance(value, str) for value in (raw_question, raw_answer, raw_quote)):
        return None, "в JSON нет строковых полей question, answer и quote"
    question = raw_question.strip()
    answer = raw_answer.strip()
    quote = raw_quote.strip()

    if not (MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS):
        return (
            None,
            f"длина вопроса {len(question)} вне диапазона {MIN_QUESTION_CHARS}–{MAX_QUESTION_CHARS}",
        )
    if not question.endswith("?"):
        return None, "вопрос должен заканчиваться знаком «?»"
    lowered_question = question.casefold()
    if any(phrase in lowered_question for phrase in _FORBIDDEN_QUESTION_PHRASES):
        return None, "вопрос ссылается на фрагмент/текст/главу"
    if lowered_question.startswith(_YES_NO_PREFIXES):
        return None, "вопрос должен быть содержательным, а не «да/нет»"
    if len(question.split()) < 3:
        return None, "слишком короткий вопрос"
    if normalize_question(question) in set(existing_questions):
        return None, "дубликат вопроса"

    if not (MIN_ANSWER_CHARS <= len(answer) <= MAX_ANSWER_CHARS):
        return (
            None,
            f"длина ответа {len(answer)} вне диапазона {MIN_ANSWER_CHARS}–{MAX_ANSWER_CHARS}",
        )
    if any(phrase in answer.casefold() for phrase in _REFUSAL_PHRASES):
        return None, "ответ похож на отказ, а не на эталонный ответ"

    if not (MIN_QUOTE_CHARS <= len(quote) <= MAX_QUOTE_CHARS):
        return None, f"длина цитаты {len(quote)} вне диапазона {MIN_QUOTE_CHARS}–{MAX_QUOTE_CHARS}"
    if "…" in quote or "..." in quote:
        return None, "цитата содержит многоточие"
    if quote not in chunk.text:
        return None, "цитата не является точной подстрокой фрагмента"
    return CandidateDraft(question=question, answer=answer, quote=quote), ""


def _parse_candidate(
    raw: Any, chunk: Chunk, existing: Collection[str]
) -> tuple[CandidateDraft | None, str]:
    payload = raw if isinstance(raw, Mapping) else _extract_json_object(raw)
    return validate_candidate(payload, chunk, existing_questions=existing)


def _next_id_number(existing: Sequence[EvalQuestion]) -> int:
    numbers = [
        int(match.group(1))
        for item in existing
        if (match := re.fullmatch(r"q(\d+)", item.id)) is not None
    ]
    return max(numbers, default=0) + 1


def _make_question(question_id: str, draft: CandidateDraft, chunk: Chunk) -> EvalQuestion:
    return parse_question(
        {
            "id": question_id,
            "question": draft.question,
            "type": ANSWERABLE,
            "gold_sections": [chunk.section_id],
            "gold_answer": draft.answer,
            "gold_quote": draft.quote,
            "notes": "",
        },
        where=f"candidate {question_id}",
    )


# --- Генерация ----------------------------------------------------------------


def generate_candidates(
    cfg: Config,
    *,
    n: int,
    seed: int = DEFAULT_SEED,
    client: OllamaClient | None = None,
    chunks: Sequence[Chunk] | None = None,
    model: str | None = None,
    base_url: str | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    existing: Sequence[EvalQuestion] = (),
    progress: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Сгенерировать до ``n`` кандидатов-вопросов и вернуть результат со счётчиками."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise GenerationError("n: ожидается целое число >= 0")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise GenerationError("max_attempts: ожидается целое число >= 1")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise GenerationError("seed: ожидается целое число")

    chosen_model = (model or cfg.generation.model).strip()
    if not chosen_model:
        raise GenerationError("model: не может быть пустым")
    chosen_url = (base_url or cfg.generation.base_url).strip()
    if not chosen_url:
        raise GenerationError("base_url: не может быть пустым")
    chat_client = client if client is not None else OllamaClient(chosen_url)

    existing_list = list(existing)
    existing_norms = {normalize_question(item.question) for item in existing_list}
    excluded_sections = {section for item in existing_list for section in item.gold_sections}

    source_chunks = list(chunks) if chunks is not None else load_corpus_chunks(cfg)
    selected = sample_chunks(
        source_chunks,
        n,
        seed=seed,
        exclude_sections=excluded_sections,
    )
    result = GenerationResult(requested=n)
    next_number = _next_id_number(existing_list)

    for index, chunk in enumerate(selected):
        previous_error: str | None = None
        accepted_here = False
        skipped_here = False
        for attempt in range(1, max_attempts + 1):
            result.attempts += 1
            messages = build_generation_messages(chunk, previous_error=previous_error)
            raw = chat_client.chat(
                model=chosen_model,
                messages=messages,
                options={
                    "temperature": GENERATION_TEMPERATURE,
                    "top_p": GENERATION_TOP_P,
                    "num_ctx": GENERATION_NUM_CTX,
                    "seed": seed + index * 10 + (attempt - 1),
                },
                json_mode=True,
                think=False,
                timeout=GENERATION_TIMEOUT,
            )
            draft, reason = _parse_candidate(raw, chunk, existing_norms)
            if draft is not None:
                question_id = f"q{next_number:03d}"
                question = _make_question(question_id, draft, chunk)
                result.questions.append(question)
                existing_norms.add(normalize_question(question.question))
                next_number += 1
                accepted_here = True
                if progress is not None:
                    progress(f"[{len(result.questions)}/{n}] {question_id} {chunk.section_id} — ok")
                break
            if reason == "skip":
                result.skipped += 1
                skipped_here = True
                if progress is not None:
                    progress(f"[-/{n}] {chunk.section_id} — skip")
                break
            if reason == "дубликат вопроса":
                result.duplicates += 1
            previous_error = reason
            logger.debug(
                "Кандидат для %s отклонён (попытка %s/%s): %s",
                chunk.section_id,
                attempt,
                max_attempts,
                reason,
            )
            if progress is not None and attempt == max_attempts:
                progress(
                    f"[-/{n}] {chunk.section_id} — отклонён: {reason} (попыток: {max_attempts})"
                )
        if not accepted_here and not skipped_here:
            result.failed += 1
            result.failures.append(f"{chunk.section_id}: {previous_error or 'не принят'}")
    return result


# --- CLI ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Сгенерировать кандидатов вопросов для eval-датасета Pro Git через Ollama."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"YAML-конфиг (корпус, чанкинг, generation; по умолчанию {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"куда записать кандидатов (по умолчанию {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"сколько кандидатов сгенерировать (по умолчанию {DEFAULT_N})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed сэмплирования чанков (по умолчанию {DEFAULT_SEED})",
    )
    parser.add_argument("--model", default=None, help="модель Ollama (по умолчанию из конфига)")
    parser.add_argument("--base-url", default=None, help="адрес Ollama (по умолчанию из конфига)")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help=f"попыток на один чанк (по умолчанию {DEFAULT_MAX_ATTEMPTS})",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="дописать кандидатов в существующий --output и учесть его id/вопросы/разделы",
    )
    return parser


def _progress_printer(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        existing: list[EvalQuestion] = []
        if args.append and args.output.exists():
            existing = load_questions(args.output)
        result = generate_candidates(
            cfg,
            n=args.n,
            seed=args.seed,
            model=args.model,
            base_url=args.base_url,
            max_attempts=args.max_attempts,
            existing=existing,
            progress=_progress_printer if sys.stderr.isatty() else logger.info,
        )
        all_questions = existing + result.questions if args.append else result.questions
        written = write_questions(args.output, all_questions)
    except OllamaUnavailableError as exc:
        logger.error("Ollama недоступен: %s", exc)
        return 2
    except (
        ConfigError,
        DatasetError,
        GenerationError,
        StoreError,
        LoadError,
        ChunkingError,
        OllamaError,
        OSError,
    ) as exc:
        logger.error("Ошибка генерации кандидатов: %s", exc)
        return 1

    print("Генерация кандидатов завершена")
    print(
        f"  принято: {result.accepted}, пропущено (skip): {result.skipped}, "
        f"отклонено: {result.failed}, дубликатов: {result.duplicates}, "
        f"запросов к LLM: {result.attempts}"
    )
    print(f"  записано в файл: {written} (включая прежние: {len(existing) if args.append else 0})")
    print(f"  файл: {args.output}")
    if result.failures:
        print("  отклонённые фрагменты:")
        for failure in result.failures:
            print(f"    - {failure}")
    print(
        "Дальше: проверьте кандидатов вручную (формулировки, gold_sections, gold_quote), "
        "добавьте unanswerable-вопросы и перенесите итог в data/eval/questions.jsonl."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
