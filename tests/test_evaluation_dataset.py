"""Тесты eval-датасета (M4): схема, JSONL, дубликаты, покрытие и DoD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from progit_assistant.evaluation import dataset
from progit_assistant.evaluation.dataset import (
    APPENDIX_ROOTS,
    CHAPTER_ROOTS,
    DEFAULT_DATASET_PATH,
    DatasetError,
    EvalQuestion,
    dataset_stats,
    format_dataset_stats,
    load_questions,
    main,
    normalize_question,
    parse_question,
    section_root,
    validate_dataset,
    write_questions,
)


def _answerable(
    qid: str = "q001",
    section_id: str = "ch02-git-basics-chapter#отмена-изменений",
    **overrides: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": qid,
        "question": "Как отменить изменения в файле, не трогая индекс?",
        "type": "answerable",
        "gold_sections": [section_id],
        "gold_answer": "Использовать команду git restore <file>.",
        "gold_quote": "git restore <file>",
        "notes": "",
    }
    data.update(overrides)
    return data


def _unanswerable(qid: str = "q100", **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": qid,
        "question": "Как приготовить классический борщ?",
        "type": "unanswerable",
        "gold_sections": [],
        "gold_answer": "",
        "gold_quote": "",
        "notes": "Вопрос вне тематики книги.",
    }
    data.update(overrides)
    return data


def _full_questions() -> list[EvalQuestion]:
    """Собрать 72 валидных вопроса: 56 answerable + 16 unanswerable."""
    raw: list[dict[str, Any]] = []
    counter = 1
    for chapter in CHAPTER_ROOTS:
        for index in range(5):
            raw.append(
                _answerable(
                    qid=f"q{counter:03d}",
                    section_id=f"{chapter}#section-{index}",
                    question=f"Вопрос {counter} по главе {chapter}?",
                )
            )
            counter += 1
    for appendix in APPENDIX_ROOTS:
        for index in range(2):
            raw.append(
                _answerable(
                    qid=f"q{counter:03d}",
                    section_id=f"{appendix}#section-{index}",
                    question=f"Вопрос {counter} по приложению {appendix}?",
                )
            )
            counter += 1
    for _index in range(16):
        raw.append(
            _unanswerable(
                qid=f"q{counter:03d}",
                question=f"Вопрос вне книги номер {counter}?",
            )
        )
        counter += 1
    return [parse_question(item) for item in raw]


# --- Схема и отдельные записи ------------------------------------------------


def test_parse_question_answerable_and_unanswerable_roundtrip() -> None:
    answerable = parse_question(_answerable())
    assert answerable.id == "q001"
    assert answerable.type == "answerable"
    assert answerable.gold_sections == ("ch02-git-basics-chapter#отмена-изменений",)
    assert set(answerable.to_dict()) == {
        "id",
        "question",
        "type",
        "gold_sections",
        "gold_answer",
        "gold_quote",
        "notes",
    }
    assert answerable.to_dict()["gold_sections"] == ["ch02-git-basics-chapter#отмена-изменений"]

    unanswerable = parse_question(_unanswerable())
    assert unanswerable.type == "unanswerable"
    assert unanswerable.gold_sections == ()
    assert unanswerable.gold_answer == ""
    assert unanswerable.gold_quote == ""


def test_parse_question_strips_fields() -> None:
    item = parse_question(
        _answerable(
            question="  Вопрос?  ",
            gold_sections=["  ch01-getting-started#intro  "],
            gold_answer="  Ответ.  ",
            gold_quote="  цитата  ",
            notes="  заметка  ",
        )
    )
    assert item.question == "Вопрос?"
    assert item.gold_sections == ("ch01-getting-started#intro",)
    assert item.gold_answer == "Ответ."
    assert item.gold_quote == "цитата"
    assert item.notes == "заметка"


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.pop("notes"), "нет полей: notes"),
        (lambda d: d.update(extra=1), "лишние поля: extra"),
        (lambda d: d.update(id=" "), "id не может быть пустым"),
        (lambda d: d.update(id="q 001"), "id .* должен состоять"),
        (lambda d: d.update(question=""), "question не может быть пустым"),
        (lambda d: d.update(type="unknown"), "type должен быть одним из"),
        (lambda d: d.update(gold_sections="строка"), "gold_sections должен быть списком"),
        (lambda d: d.update(gold_sections=[1]), "gold_sections должен быть списком"),
        (lambda d: d.update(gold_sections=[""]), "пустые строки"),
        (
            lambda d: d.update(gold_sections=["ch01-getting-started#a", "ch01-getting-started#a"]),
            "дубликат в gold_sections",
        ),
        (lambda d: d.update(gold_sections=["unknown#section"]), "неизвестный корень"),
        (lambda d: d.update(gold_sections=[]), "непустой gold_sections"),
        (lambda d: d.update(gold_answer=""), "непустой gold_answer"),
        (lambda d: d.update(gold_quote=""), "непустой gold_quote"),
        (lambda d: d.update(notes=123), "notes должен быть строкой"),
        (lambda d: d.update(gold_answer=5), "gold_answer должен быть строкой"),
        (lambda d: d.update(gold_quote=[]), "gold_quote должен быть строкой"),
    ],
)
def test_parse_question_rejects_invalid_answerable(mutator: Any, match: str) -> None:
    data = _answerable()
    mutator(data)
    with pytest.raises(DatasetError, match=match):
        parse_question(data)


def test_parse_question_rejects_bad_unanswerable_and_non_object() -> None:
    with pytest.raises(DatasetError, match="ожидается JSON-объект"):
        parse_question(["not", "object"])
    with pytest.raises(DatasetError, match="ожидается JSON-объект"):
        parse_question(None)

    for overrides, match in (
        ({"gold_sections": ["ch01-getting-started#intro"]}, "пустой gold_sections"),
        ({"gold_answer": "Ответ"}, "пустой gold_answer"),
        ({"gold_quote": "цитата"}, "пустой gold_quote"),
    ):
        data = _unanswerable(**overrides)
        with pytest.raises(DatasetError, match=match):
            parse_question(data)


def test_normalize_question_and_section_root() -> None:
    assert normalize_question("  Как ОТМЕНИТЬ изменения, не трогая индекс?! ") == (
        normalize_question("как отменить изменения не трогая индекс")
    )
    assert normalize_question("Ещё вопрос?") == normalize_question("Еще вопрос")
    assert normalize_question("Вопрос") != normalize_question("Другой вопрос")
    with pytest.raises(TypeError):
        normalize_question(123)  # type: ignore[arg-type]

    assert section_root("ch02-git-basics-chapter#r_undoing") == "ch02-git-basics-chapter"
    assert section_root("ch01-getting-started") == "ch01-getting-started"
    with pytest.raises(DatasetError, match="непустая строка"):
        section_root("")


# --- JSONL, дубликаты, статистика и DoD --------------------------------------


def test_write_and_load_questions_roundtrip(tmp_path: Path) -> None:
    questions = _full_questions()[:3]
    path = tmp_path / "nested" / "questions.jsonl"
    assert write_questions(path, questions) == 3

    loaded = load_questions(path)
    assert loaded == questions

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n\n")
    assert load_questions(path) == questions


def test_load_questions_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="не найден"):
        load_questions(tmp_path / "missing.jsonl")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="пуст"):
        load_questions(empty)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"id": "q001"', encoding="utf-8")
    with pytest.raises(DatasetError, match="некорректный JSON"):
        load_questions(bad_json)

    duplicate_id = tmp_path / "duplicate_id.jsonl"
    write_questions(
        duplicate_id,
        [
            parse_question(_answerable("q001")),
            parse_question(_answerable("q001", question="Другой вопрос?")),
        ],
    )
    with pytest.raises(DatasetError, match="Дубликат id"):
        load_questions(duplicate_id)

    duplicate_text = tmp_path / "duplicate_text.jsonl"
    write_questions(
        duplicate_text,
        [
            parse_question(_answerable("q001", question="Один и тот же вопрос?")),
            parse_question(_answerable("q002", question="Один и тот же вопрос!")),
        ],
    )
    with pytest.raises(DatasetError, match="Дубликат вопроса"):
        load_questions(duplicate_text)

    with pytest.raises(DatasetError, match="ожидается EvalQuestion"):
        write_questions(tmp_path / "x.jsonl", [{"id": "q001"}])  # type: ignore[list-item]


def test_dataset_stats_and_validate_dataset_accepts_full_dataset() -> None:
    questions = _full_questions()
    stats = dataset_stats(questions)

    assert stats.total == 72
    assert stats.answerable == 56
    assert stats.unanswerable == 16
    assert stats.covered_chapters == CHAPTER_ROOTS
    assert stats.covered_appendices == APPENDIX_ROOTS
    assert stats.chapters["ch01-getting-started"] == 5
    assert stats.appendices["A-git-in-other-environments"] == 2
    assert stats.to_dict()["covered_appendices"] == list(APPENDIX_ROOTS)

    assert validate_dataset(questions) == stats
    known_sections = {section for item in questions for section in item.gold_sections}
    assert validate_dataset(questions, known_sections=known_sections) == stats

    summary = format_dataset_stats(stats)
    assert "Всего вопросов: 72" in summary
    assert "Покрытие глав: 10/10" in summary
    assert "Покрытие приложений: 3/3" in summary


def test_validate_dataset_reports_count_and_coverage_problems() -> None:
    questions = _full_questions()
    with pytest.raises(DatasetError, match="всего вопросов"):
        validate_dataset(questions[:10])

    too_many_answerable = questions + [
        parse_question(
            _answerable(
                qid=f"q9{i}",
                section_id=f"ch01-getting-started#extra-{i}",
                question=f"Дополнительный вопрос {i}?",
            )
        )
        for i in range(10)
    ]
    with pytest.raises(DatasetError, match="answerable"):
        validate_dataset(too_many_answerable)

    answered = [q for q in questions if q.type == "answerable"]
    unanswerable = [q for q in questions if q.type == "unanswerable"]
    without_ch10 = [q for q in answered if q.gold_sections[0].split("#")[0] != "ch10-git-internals"]
    with pytest.raises(DatasetError, match="ch10-git-internals"):
        validate_dataset(without_ch10 + unanswerable)

    only_one_appendix = [
        q
        for q in questions
        if q.type == "unanswerable"
        or section_root(q.gold_sections[0]) in CHAPTER_ROOTS
        or section_root(q.gold_sections[0]) == APPENDIX_ROOTS[0]
    ]
    with pytest.raises(DatasetError, match="покрыто приложений 1"):
        validate_dataset(only_one_appendix)

    unknown_known = {"ch01-getting-started#section-0"}
    with pytest.raises(DatasetError, match="отсутствуют в индексе/корпусе"):
        validate_dataset(questions, known_sections=unknown_known)


def test_dataset_cli_returns_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "questions.jsonl"
    write_questions(path, _full_questions())
    assert main([str(path)]) == 0
    output = capsys.readouterr().out
    assert "Всего вопросов: 72" in output

    invalid = tmp_path / "invalid.jsonl"
    write_questions(invalid, [parse_question(_answerable())])
    assert main([str(invalid)]) == 1
    assert "Ошибка:" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.jsonl")]) == 1


# --- Проверка реального датасета репозитория ---------------------------------


def test_repository_dataset_satisfies_schema_and_dod() -> None:
    questions = load_questions(DEFAULT_DATASET_PATH)
    stats = validate_dataset(questions)
    assert stats.answerable >= 45
    assert stats.unanswerable >= 15
    assert stats.total <= 80
    assert len(stats.covered_chapters) == 10
    assert len(stats.covered_appendices) >= 2
    assert [item.id for item in questions] == sorted(item.id for item in questions)
    assert len({item.id for item in questions}) == len(questions)


def test_repository_unanswerable_have_empty_gold_fields() -> None:
    questions = load_questions(DEFAULT_DATASET_PATH)
    unanswerable = [item for item in questions if item.type == "unanswerable"]
    assert 15 <= len(unanswerable) <= 20
    for item in unanswerable:
        assert item.gold_sections == ()
        assert item.gold_answer == ""
        assert item.gold_quote == ""
        assert item.notes


def test_repository_dataset_quotes_are_in_index_chunks_if_available() -> None:
    indexes_dir = dataset.PROJECT_ROOT / "artifacts" / "indexes"
    metadata_files = sorted(indexes_dir.glob("*/metadata.jsonl"))
    if not metadata_files:
        pytest.skip(
            "нет локального индекса artifacts/indexes — проверка цитат по корпусу пропущена"
        )

    chunks_by_section: dict[str, list[str]] = {}
    for line in metadata_files[0].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunk = json.loads(line)
        chunks_by_section.setdefault(chunk["section_id"], []).append(chunk["text"])
    questions = load_questions(DEFAULT_DATASET_PATH)
    for item in questions:
        if item.type != "answerable":
            continue
        section_text = "\n".join(
            text for section in item.gold_sections for text in chunks_by_section.get(section, [])
        )
        assert section_text, f"{item.id}: нет текста разделов {item.gold_sections}"
        assert item.gold_quote in section_text, f"{item.id}: gold_quote не найден в разделе"
