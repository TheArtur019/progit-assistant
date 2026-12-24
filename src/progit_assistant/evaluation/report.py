"""Eval-прогон и отчёты: metrics.json, predictions.jsonl, report.md (M5)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from progit_assistant.config import Config, config_to_dict
from progit_assistant.evaluation.dataset import (
    ANSWERABLE,
    UNANSWERABLE,
    EvalQuestion,
    load_questions,
)
from progit_assistant.evaluation.judge import JudgeCache, JudgeResult, judge_prediction
from progit_assistant.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    unique_sections,
)
from progit_assistant.generation.answer import answer_with_results

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_RESULTS_DIR",
    "EvaluationError",
    "EvaluationRun",
    "Prediction",
    "compute_judge_agreement",
    "error_examples",
    "metrics_summary",
    "render_comparison_report",
    "render_report",
    "resolve_dataset_path",
    "run_evaluation",
    "write_predictions",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
SCHEMA_VERSION = 1


class EvaluationError(RuntimeError):
    """Ошибка подготовки или выполнения eval-прогона."""


def resolve_dataset_path(value: str | Path, *, cwd: Path | None = None) -> Path:
    """Найти датасет: абсолютный путь, от cwd или от корня проекта."""
    raw = str(value).strip()
    if not raw:
        raise EvaluationError("eval.dataset: пустой путь к датасету")
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    base = Path(cwd) if cwd is not None else Path.cwd()
    candidate = base / path
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Prediction:
    """Одна строка ``predictions.jsonl``: ответ ассистента, источники и оценки судьи."""

    question_id: str
    question: str
    type: str
    gold_sections: tuple[str, ...]
    gold_answer: str
    gold_quote: str
    retrieved: tuple[dict[str, Any], ...]
    retrieved_sections: tuple[str, ...]
    answer: str
    found: bool
    sources: tuple[dict[str, Any], ...]
    used_llm: bool
    judge: dict[str, Any] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать запись для JSONL."""
        return {
            "question_id": self.question_id,
            "question": self.question,
            "type": self.type,
            "gold_sections": list(self.gold_sections),
            "gold_answer": self.gold_answer,
            "gold_quote": self.gold_quote,
            "retrieved": [dict(item) for item in self.retrieved],
            "retrieved_sections": list(self.retrieved_sections),
            "answer": self.answer,
            "found": self.found,
            "sources": [dict(item) for item in self.sources],
            "used_llm": self.used_llm,
            "judge": dict(self.judge) if self.judge is not None else None,
            "timings_ms": dict(self.timings_ms),
        }


@dataclass(frozen=True)
class EvaluationRun:
    """Результат прогона одного конфига: путь, метрики и предсказания."""

    run_id: str
    config_name: str
    run_dir: Path
    metrics: dict[str, Any]
    predictions: tuple[Prediction, ...]

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.json"

    @property
    def predictions_path(self) -> Path:
        return self.run_dir / "predictions.jsonl"

    @property
    def report_path(self) -> Path:
        return self.run_dir / "report.md"


def write_predictions(path: str | Path, predictions: Sequence[Prediction]) -> int:
    """Записать предсказания в JSONL; вернуть число строк."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, Prediction):
            raise EvaluationError(f"predictions[{index}]: ожидается Prediction")
        lines.append(json.dumps(prediction.to_dict(), ensure_ascii=False))
    target.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return len(lines)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _judge_values(predictions: Sequence[Prediction], field_name: str) -> list[int]:
    values: list[int] = []
    for prediction in predictions:
        if prediction.judge is None:
            continue
        value = prediction.judge.get(field_name)
        if isinstance(value, bool):
            value = int(value)
        if isinstance(value, (int, float)):
            values.append(int(value))
    return values


def _answers_metrics(predictions: Sequence[Prediction]) -> dict[str, Any]:
    answerable = [p for p in predictions if p.type == ANSWERABLE]
    unanswerable = [p for p in predictions if p.type == UNANSWERABLE]
    refused_unanswerable = sum(1 for p in unanswerable if not p.found)
    answered_answerable = sum(1 for p in answerable if p.found)

    correctness = _judge_values(predictions, "correctness")
    correctness_answerable = [
        int(p.judge["correctness"])
        for p in answerable
        if p.judge is not None and isinstance(p.judge.get("correctness"), (int, float))
    ]
    distribution = {"0": 0, "1": 0, "2": 0}
    for value in correctness:
        key = str(value)
        if key in distribution:
            distribution[key] += 1

    return {
        "n_total": len(predictions),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "answer_rate_answerable": round(
            answered_answerable / len(answerable) if answerable else 0.0, 6
        ),
        "refusal_accuracy": round(
            refused_unanswerable / len(unanswerable) if unanswerable else 0.0, 6
        ),
        "correctness": round(_mean(correctness), 6),
        "correctness_answerable": round(_mean(correctness_answerable), 6),
        "correctness_distribution": distribution,
        "faithfulness": round(_mean(_judge_values(predictions, "faithfulness")), 6),
        "citation_ok": round(_mean(_judge_values(predictions, "citation_ok")), 6),
        "refusal_ok": round(_mean(_judge_values(predictions, "refusal_ok")), 6),
    }


def _index_info(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        return {}
    info: dict[str, Any] = {}
    for name in ("key", "schema_version"):
        if name in manifest:
            info[name] = manifest[name]
    for name in ("counts", "embedding", "corpus"):
        value = manifest.get(name)
        if isinstance(value, Mapping):
            if name == "corpus":
                info["corpus"] = {
                    key: value[key]
                    for key in ("sha256", "files", "sections", "chunks")
                    if key in value
                }
            elif name == "embedding":
                info["embedding"] = {
                    key: value[key]
                    for key in ("model", "source", "device", "dimension")
                    if key in value
                }
            else:
                info["counts"] = dict(value)
    return info


def run_evaluation(
    cfg: Config,
    *,
    retriever: Any,
    client: Any,
    run_id: str,
    config_name: str,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    dataset_path: str | Path | None = None,
    limit: int | None = None,
    judge_cache: JudgeCache | None = None,
    index_manifest: Mapping[str, Any] | None = None,
    questions: Sequence[EvalQuestion] | None = None,
) -> EvaluationRun:
    """Прогнать eval-датасет на одном конфиге и записать три артефакта отчёта.

    Поиск выполняется один раз с глубиной ``max(eval.k_values)``; для генерации
    используется первые ``retrieval.top_k`` результатов, поэтому поведение
    совпадает с ``answer_question``.
    """
    if isinstance(limit, bool) or (
        limit is not None and (not isinstance(limit, int) or limit <= 0)
    ):
        raise EvaluationError("limit: ожидается целое число > 0 или None")
    if not isinstance(run_id, str) or not run_id.strip():
        raise EvaluationError("run_id: не может быть пустым")
    if not isinstance(config_name, str) or not config_name.strip():
        raise EvaluationError("config_name: не может быть пустым")

    if questions is None:
        source = dataset_path if dataset_path is not None else cfg.eval.dataset
        all_questions = load_questions(resolve_dataset_path(source))
    else:
        all_questions = list(questions)
    if not all_questions:
        raise EvaluationError("Eval-датасет пуст")
    evaluated = all_questions[:limit] if limit is not None else list(all_questions)
    if not evaluated:
        raise EvaluationError("После применения limit не осталось вопросов")

    max_k = max(cfg.eval.k_values)
    rankings: dict[str, list[str]] = {}
    predictions: list[Prediction] = []

    retrieval_seconds = 0.0
    generation_seconds = 0.0
    judge_seconds = 0.0

    for question in evaluated:
        started = time.perf_counter()
        retrieved = list(retriever.search(question.question, top_k=max_k))
        retrieval_elapsed = time.perf_counter() - started
        retrieval_seconds += retrieval_elapsed
        retrieved_section_ids = unique_sections([item.section_id for item in retrieved])
        rankings[question.id] = retrieved_section_ids

        answer_input = retrieved[: cfg.retrieval.top_k]
        started = time.perf_counter()
        answer_result = answer_with_results(question.question, answer_input, client, cfg)
        generation_elapsed = time.perf_counter() - started
        generation_seconds += generation_elapsed

        started = time.perf_counter()
        judge_result: JudgeResult = judge_prediction(
            question,
            answer_result,
            client=client,
            model=cfg.eval.judge_model,
            seed=cfg.seed,
            cache=judge_cache,
        )
        judge_elapsed = time.perf_counter() - started
        judge_seconds += judge_elapsed

        predictions.append(
            Prediction(
                question_id=question.id,
                question=question.question,
                type=question.type,
                gold_sections=tuple(question.gold_sections),
                gold_answer=question.gold_answer,
                gold_quote=question.gold_quote,
                retrieved=tuple(item.to_dict() for item in retrieved),
                retrieved_sections=tuple(retrieved_section_ids),
                answer=answer_result.answer,
                found=answer_result.found,
                sources=tuple(source.to_dict() for source in answer_result.sources),
                used_llm=answer_result.used_llm,
                judge=judge_result.to_dict(),
                timings_ms={
                    "retrieval": round(retrieval_elapsed * 1000, 2),
                    "generation": round(generation_elapsed * 1000, 2),
                    "judge": round(judge_elapsed * 1000, 2),
                },
            )
        )

    retrieval_metrics = evaluate_retrieval(evaluated, rankings, cfg.eval.k_values).to_dict()
    answer_metrics = _answers_metrics(predictions)
    total_seconds = retrieval_seconds + generation_seconds + judge_seconds

    metrics: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "config_name": config_name,
        "dataset": {
            "path": str(
                resolve_dataset_path(dataset_path if dataset_path is not None else cfg.eval.dataset)
            ),
            "total": len(all_questions),
            "evaluated": len(evaluated),
            "answerable": sum(1 for q in evaluated if q.type == ANSWERABLE),
            "unanswerable": sum(1 for q in evaluated if q.type == UNANSWERABLE),
            "limit": limit,
        },
        "config": config_to_dict(cfg),
        "index": _index_info(index_manifest),
        "retrieval": retrieval_metrics,
        "answers": answer_metrics,
        "timings": {
            "retrieval_seconds": round(retrieval_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "judge_seconds": round(judge_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "seconds_per_question": round(total_seconds / len(evaluated) if evaluated else 0.0, 3),
        },
    }

    run_dir = Path(results_dir) / run_id.strip()
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        write_predictions(run_dir / "predictions.jsonl", predictions)
        (run_dir / "report.md").write_text(
            render_report(metrics, predictions),
            encoding="utf-8",
        )
    except OSError as exc:
        raise EvaluationError(f"Не удалось записать результаты в {run_dir}: {exc}") from exc

    logger.info("Eval %s завершён: %s", config_name, run_dir)
    return EvaluationRun(
        run_id=run_id.strip(),
        config_name=config_name.strip(),
        run_dir=run_dir,
        metrics=metrics,
        predictions=tuple(predictions),
    )


def _clip(text: str, limit: int = 320) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "…"


def error_examples(
    predictions: Sequence[Prediction],
    *,
    limit: int = 10,
) -> list[tuple[Prediction, list[str]]]:
    """Выбрать до ``limit`` показательных ошибок, отсортированных по важности."""
    found: list[tuple[int, Prediction, list[str]]] = []
    for prediction in predictions:
        reasons: list[str] = []
        severity = 0
        judge = prediction.judge or {}
        if prediction.type == ANSWERABLE and not prediction.found:
            reasons.append("неверный отказ на answerable-вопрос")
            severity = max(severity, 6)
        if prediction.type == UNANSWERABLE and prediction.found:
            reasons.append("не отказ на unanswerable-вопрос")
            severity = max(severity, 6)
        if judge.get("correctness") == 0:
            reasons.append("correctness=0")
            severity = max(severity, 5)
        if judge.get("faithfulness") == 0:
            reasons.append("faithfulness=0")
            severity = max(severity, 4)
        if judge.get("citation_ok") == 0:
            reasons.append("citation_ok=0")
            severity = max(severity, 4)
        if judge.get("correctness") == 1:
            reasons.append("correctness=1 (частично)")
            severity = max(severity, 3)
        if (
            prediction.type == ANSWERABLE
            and prediction.gold_sections
            and not set(prediction.retrieved_sections[:5]) & set(prediction.gold_sections)
        ):
            reasons.append("эталонный раздел не попал в top-5")
            severity = max(severity, 2)
        if reasons:
            found.append((severity, prediction, reasons))
    found.sort(key=lambda item: (-item[0], item[1].question_id))
    return [(prediction, reasons) for _, prediction, reasons in found[:limit]]


def _render_error_examples(
    examples: Sequence[tuple[Prediction, list[str]]],
    *,
    config_name: str | None = None,
    start: int = 0,
) -> list[str]:
    lines: list[str] = []
    if not examples:
        lines.append("Ошибок не найдено.")
        return lines
    for index, (prediction, reasons) in enumerate(examples, start=start + 1):
        title = f"{index}. `{prediction.question_id}` ({prediction.type})"
        if config_name:
            title += f" — {config_name}"
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"- Вопрос: {_clip(prediction.question, 240)}")
        if prediction.type == ANSWERABLE:
            lines.append(f"- Эталон: {_clip(prediction.gold_answer, 240)}")
        lines.append(f"- Ответ: {_clip(prediction.answer, 360)}")
        lines.append(f"- `found`: {str(prediction.found).lower()}")
        lines.append(
            "- Источники: "
            + (", ".join(f"`{item}`" for item in prediction.retrieved_sections[:5]) or "нет")
        )
        if prediction.judge is not None:
            judge = prediction.judge
            lines.append(
                "- Judge: "
                f"correctness={judge.get('correctness')}, "
                f"faithfulness={judge.get('faithfulness')}, "
                f"citation_ok={judge.get('citation_ok')}, "
                f"refusal_ok={judge.get('refusal_ok')}"
                + (f" — {_clip(str(judge.get('reason', '')), 240)}" if judge.get("reason") else "")
            )
        lines.append(f"- Почему в примерах ошибок: {', '.join(reasons)}")
        lines.append("")
    return lines


def _format_float(value: Any, digits: int = 3) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{float(value):.{digits}f}"


def _single_conclusions(metrics: Mapping[str, Any]) -> list[str]:
    retrieval = metrics.get("retrieval", {})
    answers = metrics.get("answers", {})
    recall5 = retrieval.get("recall@5")
    mrr = retrieval.get("mrr")
    recall1 = retrieval.get("recall@1")
    refusal = answers.get("refusal_accuracy")
    correctness = answers.get("correctness")
    faithfulness = answers.get("faithfulness")
    citation = answers.get("citation_ok")
    conclusions = [
        f"Поиск: Recall@1 = {_format_float(recall1)}, Recall@5 = {_format_float(recall5)}, "
        f"MRR = {_format_float(mrr)} на {retrieval.get('n_questions', 0)} answerable-вопросах.",
        f"Ответы: refusal accuracy = {_format_float(refusal)}, "
        f"средняя correctness = {_format_float(correctness)}, "
        f"faithfulness = {_format_float(faithfulness)}, citation_ok = {_format_float(citation)}.",
    ]
    if isinstance(recall5, (int, float)) and recall5 < 0.7:
        conclusions.append(
            "Recall@5 ниже 0.70 — заметная часть эталонных разделов не попадает в top-5."
        )
    if isinstance(refusal, (int, float)) and refusal < 0.8:
        conclusions.append(
            "Refusal accuracy ниже целевых 80% — ассистент отвечает на вопросы вне книги."
        )
    return conclusions


def _render_config_rows(metrics: Mapping[str, Any]) -> list[str]:
    cfg = metrics.get("config", {})
    if not isinstance(cfg, Mapping):
        cfg = {}
    chunking = cfg.get("chunking", {}) if isinstance(cfg.get("chunking"), Mapping) else {}
    retrieval = cfg.get("retrieval", {}) if isinstance(cfg.get("retrieval"), Mapping) else {}
    rerank = retrieval.get("rerank", {}) if isinstance(retrieval.get("rerank"), Mapping) else {}
    generation = cfg.get("generation", {}) if isinstance(cfg.get("generation"), Mapping) else {}
    evaluation = cfg.get("eval", {}) if isinstance(cfg.get("eval"), Mapping) else {}
    index = metrics.get("index", {}) if isinstance(metrics.get("index"), Mapping) else {}
    counts = index.get("counts", {}) if isinstance(index.get("counts"), Mapping) else {}

    rows = [
        (
            "чанкинг",
            f"{chunking.get('strategy')} (size={chunking.get('size')}, overlap={chunking.get('overlap')})",
        ),
        (
            "поиск",
            f"{retrieval.get('mode')} (top_k={retrieval.get('top_k')}, candidate_k={retrieval.get('candidate_k')}, rrf_k={retrieval.get('rrf_k')})",
        ),
        (
            "реранкер",
            f"{'включён' if rerank.get('enabled') else 'выключен'}: {rerank.get('model')}",
        ),
        ("промпт", str(generation.get("prompt"))),
        (
            "модель генерации",
            f"{generation.get('model')} (temperature={generation.get('temperature')})",
        ),
        ("модель judge", str(evaluation.get("judge_model"))),
        ("seed", str(cfg.get("seed"))),
        (
            "индекс",
            f"key={index.get('key', '—')}, чанков={counts.get('chunks', '—')}, разделов={counts.get('sections', '—')}",
        ),
    ]
    return [f"| {name} | {value} |" for name, value in rows]


def render_report(
    metrics: Mapping[str, Any],
    predictions: Sequence[Prediction],
    *,
    title: str | None = None,
) -> str:
    """Собрать ``report.md`` по одному конфигу: таблицы, выводы, примеры ошибок."""
    config_name = metrics.get("config_name", "config")
    dataset = metrics.get("dataset", {}) if isinstance(metrics.get("dataset"), Mapping) else {}
    retrieval = (
        metrics.get("retrieval", {}) if isinstance(metrics.get("retrieval"), Mapping) else {}
    )
    answers = metrics.get("answers", {}) if isinstance(metrics.get("answers"), Mapping) else {}
    timings = metrics.get("timings", {}) if isinstance(metrics.get("timings"), Mapping) else {}
    k_values = metrics.get("config", {}).get("eval", {}).get("k_values", [1, 3, 5, 10])

    lines: list[str] = [
        f"# {title or f'Eval-отчёт: {config_name}'}",
        "",
        f"- Прогон: `{metrics.get('run_id')}`",
        f"- Конфиг: `{config_name}`",
        f"- Датасет: `{dataset.get('path')}` (оценено {dataset.get('evaluated')} из "
        f"{dataset.get('total')}: answerable={dataset.get('answerable')}, "
        f"unanswerable={dataset.get('unanswerable')}, limit={dataset.get('limit')})",
        "",
        "## Конфигурация",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        *_render_config_rows(metrics),
        "",
        "## Метрики",
        "",
        "| Метрика | Значение |",
        "|---|---|",
    ]
    for k in k_values:
        lines.append(f"| Recall@{k} | {_format_float(retrieval.get(f'recall@{k}'))} |")
    for k in k_values:
        lines.append(f"| Hit@{k} | {_format_float(retrieval.get(f'hit@{k}'))} |")
    lines.extend(
        [
            f"| MRR | {_format_float(retrieval.get('mrr'))} |",
            f"| Refusal accuracy (unanswerable) | {_format_float(answers.get('refusal_accuracy'))} |",
            f"| Answer rate (answerable) | {_format_float(answers.get('answer_rate_answerable'))} |",
            f"| Correctness (среднее 0–2) | {_format_float(answers.get('correctness'))} |",
            f"| Correctness answerable | {_format_float(answers.get('correctness_answerable'))} |",
            f"| Faithfulness | {_format_float(answers.get('faithfulness'))} |",
            f"| Citation OK | {_format_float(answers.get('citation_ok'))} |",
            f"| Refusal OK | {_format_float(answers.get('refusal_ok'))} |",
            f"| Время, с (всего) | {_format_float(timings.get('total_seconds'), 1)} |",
            f"| Время, с/вопрос | {_format_float(timings.get('seconds_per_question'), 2)} |",
            "",
            "## Выводы",
            "",
            *[f"- {item}" for item in _single_conclusions(metrics)],
            "",
            "## Примеры ошибок",
            "",
        ]
    )
    lines.extend(_render_error_examples(error_examples(predictions, limit=10)))
    return "\n".join(lines).rstrip() + "\n"


def metrics_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Выделить ключевые поля метрик для сравнительной таблицы."""
    retrieval = (
        metrics.get("retrieval", {}) if isinstance(metrics.get("retrieval"), Mapping) else {}
    )
    answers = metrics.get("answers", {}) if isinstance(metrics.get("answers"), Mapping) else {}
    config = metrics.get("config", {}) if isinstance(metrics.get("config"), Mapping) else {}
    chunking = config.get("chunking", {}) if isinstance(config.get("chunking"), Mapping) else {}
    retrieval_cfg = (
        config.get("retrieval", {}) if isinstance(config.get("retrieval"), Mapping) else {}
    )
    rerank_cfg = (
        retrieval_cfg.get("rerank", {}) if isinstance(retrieval_cfg.get("rerank"), Mapping) else {}
    )
    generation = (
        config.get("generation", {}) if isinstance(config.get("generation"), Mapping) else {}
    )
    return {
        "config_name": metrics.get("config_name", ""),
        "run_id": metrics.get("run_id", ""),
        "chunking": chunking.get("strategy", "—"),
        "mode": retrieval_cfg.get("mode", "—"),
        "rerank": "да" if rerank_cfg.get("enabled") else "нет",
        "prompt": generation.get("prompt", "—"),
        "recall@5": retrieval.get("recall@5", 0.0),
        "recall@10": retrieval.get("recall@10", 0.0),
        "mrr": retrieval.get("mrr", 0.0),
        "hit@5": retrieval.get("hit@5", 0.0),
        "refusal_accuracy": answers.get("refusal_accuracy", 0.0),
        "correctness": answers.get("correctness", 0.0),
        "faithfulness": answers.get("faithfulness", 0.0),
        "citation_ok": answers.get("citation_ok", 0.0),
        "refusal_ok": answers.get("refusal_ok", 0.0),
        "total_seconds": metrics.get("timings", {}).get("total_seconds", 0.0)
        if isinstance(metrics.get("timings"), Mapping)
        else 0.0,
    }


def _relative_improvement(best: float, baseline: float) -> float | None:
    if baseline <= 0:
        return None
    return (best - baseline) / baseline


def render_comparison_report(
    runs: Sequence[Mapping[str, Any]],
    *,
    baseline_name: str | None = None,
    examples: Sequence[tuple[str, Prediction, list[str]]] | None = None,
    title: str = "Сравнение конфигураций ProGit Assistant",
) -> str:
    """Собрать сводный отчёт по нескольким конфигам с таблицей и выводами."""
    if not runs:
        raise EvaluationError("render_comparison_report: нет прогонов")
    rows = [metrics_summary(run) for run in runs]
    baseline = None
    if baseline_name:
        baseline = next((row for row in rows if row["config_name"] == baseline_name), None)
    if baseline is None:
        dense_rows = [row for row in rows if row["mode"] == "dense" and row["rerank"] == "нет"]
        baseline = (
            max(
                dense_rows,
                key=lambda row: (float(row["recall@5"]), float(row["mrr"])),
            )
            if dense_rows
            else None
        )
    best = sorted(
        rows,
        key=lambda row: (
            -float(row["recall@5"]),
            -float(row["mrr"]),
            -float(row["correctness"]),
            row["config_name"],
        ),
    )[0]

    lines = [
        f"# {title}",
        "",
        "## Сводная таблица",
        "",
        "| Конфиг | Чанкинг | Поиск | Реранкер | Промпт | Recall@5 | Recall@10 | MRR | Hit@5 | Refusal acc | Correctness | Faithfulness | Citation OK | Время, с |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['config_name']} | {row['chunking']} | {row['mode']} | {row['rerank']} | "
            f"{row['prompt']} | {_format_float(row['recall@5'])} | "
            f"{_format_float(row['recall@10'])} | {_format_float(row['mrr'])} | "
            f"{_format_float(row['hit@5'])} | {_format_float(row['refusal_accuracy'])} | "
            f"{_format_float(row['correctness'])} | {_format_float(row['faithfulness'])} | "
            f"{_format_float(row['citation_ok'])} | {_format_float(row['total_seconds'], 1)} |"
        )

    lines.extend(["", "## Выводы", ""])
    lines.append(
        f"- Лучший конфиг по Recall@5/MRR: **{best['config_name']}** "
        f"(Recall@5 = {_format_float(best['recall@5'])}, MRR = {_format_float(best['mrr'])})."
    )
    if baseline is not None:
        diff = _relative_improvement(float(best["recall@5"]), float(baseline["recall@5"]))
        diff_text = f"{diff * 100:+.1f}%" if diff is not None else "н/д"
        lines.append(
            f"- Dense-бейзлайн `{baseline['config_name']}`: Recall@5 = "
            f"{_format_float(baseline['recall@5'])}; относительный прирост лучшего конфига: "
            f"{diff_text} (цель ≥ +10%)."
        )
    lines.append(
        f"- Refusal accuracy лучшего конфига: {_format_float(best['refusal_accuracy'])} "
        "(цель ≥ 0.80)."
    )

    dense_strategies = [row for row in rows if row["mode"] == "dense" and row["rerank"] == "нет"]
    if len(dense_strategies) >= 2:
        ranking = sorted(
            dense_strategies, key=lambda row: (-float(row["recall@5"]), -float(row["mrr"]))
        )
        lines.append(
            "- Вклад чанкинга (dense, без реранкера): "
            + ", ".join(
                f"{row['chunking']} → Recall@5 {_format_float(row['recall@5'])}" for row in ranking
            )
            + "."
        )
    hybrid_rows = [row for row in rows if row["mode"] == "hybrid" and row["rerank"] == "нет"]
    if hybrid_rows and dense_strategies:
        for hybrid in hybrid_rows:
            same_chunk = next(
                (row for row in dense_strategies if row["chunking"] == hybrid["chunking"]),
                None,
            )
            if same_chunk is not None:
                lines.append(
                    f"- Гибридный поиск на чанкинге `{hybrid['chunking']}`: Recall@5 "
                    f"{_format_float(hybrid['recall@5'])} против "
                    f"{_format_float(same_chunk['recall@5'])} у dense."
                )
                break
    reranked = [row for row in rows if row["rerank"] == "да"]
    if reranked:
        lines.append(
            "- С реранкером: "
            + "; ".join(
                f"`{row['config_name']}`: Recall@5 {_format_float(row['recall@5'])}, "
                f"MRR {_format_float(row['mrr'])}"
                for row in reranked
            )
            + "."
        )
    by_prompt = {
        row["prompt"]: row for row in rows if row["rerank"] == "да" and row["mode"] == "hybrid"
    }
    if "strict" in by_prompt and "concise" in by_prompt:
        strict_row, concise_row = by_prompt["strict"], by_prompt["concise"]
        lines.append(
            "- Влияние промпта (hybrid+rerank): strict correctness = "
            f"{_format_float(strict_row['correctness'])}, concise correctness = "
            f"{_format_float(concise_row['correctness'])}; Recall@5 одинаков, так как промпт "
            "влияет только на генерацию."
        )

    def _mark(ok: bool) -> str:
        return "да" if ok else "нет"

    lines.extend(
        [
            "",
            "## Проверка целевых критериев (spec.md §7)",
            "",
            "| Критерий | Факт | Цель | Достигнуто |",
            "|---|---|---|---|",
        ]
    )
    gain_ok = False
    if baseline is not None:
        gain = _relative_improvement(float(best["recall@5"]), float(baseline["recall@5"]))
        gain_ok = gain is not None and gain >= 0.10
        gain_text = f"{gain * 100:+.1f}%" if gain is not None else "н/д"
        lines.append(
            f"| Прирост Recall@5 к dense-бейзлайну `{baseline['config_name']}` | "
            f"{gain_text} | ≥ +10% | {_mark(gain_ok)} |"
        )
    else:
        lines.append("| Прирост Recall@5 к dense-бейзлайну | — | ≥ +10% | нет |")
    refusal_ok = float(best["refusal_accuracy"]) >= 0.80
    lines.append(
        f"| Refusal accuracy (unanswerable) | {_format_float(best['refusal_accuracy'])} | "
        f"≥ 0.80 | {_mark(refusal_ok)} |"
    )
    lines.append(
        "| Согласие judge с ручной проверкой (20%) | см. раздел ручной проверки | ≥ 80% | — |"
    )

    if examples:
        lines.extend(["", "## Примеры ошибок", ""])
        for offset, (run_name, prediction, reasons) in enumerate(examples):
            lines.extend(
                _render_error_examples([(prediction, reasons)], config_name=run_name, start=offset)[
                    :-1
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def compute_judge_agreement(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Посчитать согласие judge с ручной проверкой по записям ``manual_check.jsonl``.

    Каждая запись содержит ``judge`` и ``manual`` — словари с полями
    ``correctness``, ``faithfulness``, ``citation_ok``, ``refusal_ok``.
    """
    fields = ("correctness", "faithfulness", "citation_ok", "refusal_ok")
    counts = {name: 0 for name in fields}
    all_equal = 0
    total = 0
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise EvaluationError(f"records[{index}]: ожидается объект")
        judge = record.get("judge")
        manual = record.get("manual")
        if not isinstance(judge, Mapping) or not isinstance(manual, Mapping):
            raise EvaluationError(f"records[{index}]: нужны объекты judge и manual")
        total += 1
        matches = 0
        for name in fields:
            if name in judge and name in manual and judge[name] == manual[name]:
                counts[name] += 1
                matches += 1
        if matches == len(fields):
            all_equal += 1
    field_agreement = {name: round(counts[name] / total, 6) if total else 0.0 for name in fields}
    overall = round(sum(counts.values()) / (total * len(fields)), 6) if total else 0.0
    return {
        "n_checked": total,
        "field_agreement": field_agreement,
        "overall_agreement": overall,
        "all_fields_agreement": round(all_equal / total, 6) if total else 0.0,
    }
