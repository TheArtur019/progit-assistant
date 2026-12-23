"""Тесты парсера AsciiDoc: разметка, структура разделов, include, таблицы."""

from __future__ import annotations

from pathlib import Path

import pytest

from progit_assistant.ingest.asciidoc import (
    Section,
    clean_inline,
    parse_corpus,
    parse_document,
    slugify,
)
from progit_assistant.ingest.loader import Document, iter_asc_files, load_document, load_documents

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "raw" / "progit2-ru"
corpus_required = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="корпус не скачан: uv run python scripts/fetch_corpus.py",
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _parse(tmp_path: Path, text: str, name: str = "doc.asc") -> list[Section]:
    path = tmp_path / name
    _write(path, text)
    return parse_document(load_document(path, tmp_path))


def _source_heading_count(document: Document) -> int:
    """Независимо посчитать заголовки вне код-блоков, таблиц и example-блоков."""
    count = 0
    listing: str | None = None
    table: str | None = None
    example: str | None = None
    for line in document.lines:
        stripped = line.text.strip()
        if listing is not None:
            if stripped == listing:
                listing = None
            continue
        if table is not None:
            if stripped == table:
                table = None
            continue
        if example is not None and stripped == example:
            example = None
            continue
        if stripped.startswith("----") and set(stripped) == {"-"} and len(stripped) >= 4:
            listing = stripped
        elif stripped.startswith("|") and len(stripped) >= 5 and set(stripped[1:]) == {"="}:
            table = stripped
        elif len(stripped) >= 4 and set(stripped) == {"="}:
            if example is None:
                example = stripped
        elif stripped.startswith("=") and " " in stripped:
            level, _, rest = stripped.partition(" ")
            if 1 <= len(level) <= 6 and set(level) == {"="} and rest.strip():
                count += 1
    return count


# --- Инлайн-разметка --------------------------------------------------------


def test_clean_inline_strips_formatting_and_keeps_code_text() -> None:
    assert (
        clean_inline("*жирный* и _курсив_ и **сильный** и __акцент__")
        == "жирный и курсив и сильный и акцент"
    )
    # разметка внутри инлайн-кода не должна интерпретироваться
    assert clean_inline("Код `git *status*` тут") == "Код git *status* тут"
    assert clean_inline("Файл `a_b_c` и `x\\y`") == "Файл a_b_c и x\\y"


def test_clean_inline_strips_index_terms_links_and_images() -> None:
    assert clean_inline("Термин (((контроль версий))) важен.") == "Термин важен."
    assert clean_inline("см. <<target>>", {"target": "Нужный раздел"}) == "см. Нужный раздел"
    assert clean_inline("см. <<target>>") == "см."
    assert clean_inline("Подробнее: <<target,в другом разделе>>") == "Подробнее: в другом разделе"
    assert clean_inline("<<id, метка с пробелом>>") == "метка с пробелом"
    assert (
        clean_inline("сайт https://example.com[пример] и https://example.org[^]")
        == "сайт пример и https://example.org"
    )
    assert clean_inline("link:https://example.com[ссылка]") == "ссылка"
    assert clean_inline("image:images/x.png[alt] текст") == "текст"


def test_clean_inline_handles_plus_superscript_and_literal_underscores() -> None:
    assert clean_inline("символ (+*+) и +jane+") == "символ (*) и jane"
    assert clean_inline("2^80^ -- это 1.2 × 10^24^") == "2^80 -- это 1.2 × 10^24"
    assert clean_inline('__git_ps1 " (%s)"') == '__git_ps1 " (%s)"'
    assert clean_inline("  несколько   пробелов\tи таб  ") == "несколько пробелов и таб"


def test_slugify_keeps_cyrillic_and_is_stable() -> None:
    assert slugify("Отмена изменений в файле") == "отмена-изменений-в-файле"
    assert slugify("Git в PowerShell") == "git-в-powershell"
    assert slugify("  Что-то / ещё!  ") == "что-то-ещё"
    assert slugify("!!!") == "section"
    assert slugify("Отмена изменений в файле") == slugify("отмена изменений в файле")


# --- Структура разделов -----------------------------------------------------


def test_headings_build_paths_and_direct_body(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
[[root-anchor]]
== Глава первая

Введение главы.

=== Раздел A

Текст A.

==== Подраздел A1

Текст A1.

=== Раздел B

Текст B.
""",
    )

    assert [s.title for s in sections] == [
        "Глава первая",
        "Раздел A",
        "Подраздел A1",
        "Раздел B",
    ]
    assert [s.section_id for s in sections] == [
        "doc",
        "doc#раздел-a",
        "doc#подраздел-a1",
        "doc#раздел-b",
    ]
    assert [s.level for s in sections] == [2, 3, 4, 3]
    assert [s.anchor for s in sections] == ["root-anchor", None, None, None]
    assert [s.path for s in sections] == [
        ("Глава первая",),
        ("Глава первая", "Раздел A"),
        ("Глава первая", "Раздел A", "Подраздел A1"),
        ("Глава первая", "Раздел B"),
    ]
    root, part_a, part_a1, part_b = sections
    assert root.text == "Введение главы."
    assert part_a.text == "Текст A."
    assert part_a1.text == "Текст A1."
    assert part_b.text == "Текст B."
    assert all(s.doc_id == "doc" for s in sections)
    assert all(s.source_file == "doc.asc" for s in sections)


def test_anchors_attribute_lines_and_duplicate_slugs(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
:attribute: value
:toc:

[[root]]
== Глава

=== Установка

Первый.

=== Установка

Второй.

[#custom_anchor]
=== Установка

Третий.

=== Раздел *с* _разметкой_

Четвёртый.
""",
        name="ch01-test.asc",
    )

    assert [s.section_id for s in sections] == [
        "ch01-test",
        "ch01-test#установка",
        "ch01-test#установка-2",
        "ch01-test#custom_anchor",
        "ch01-test#раздел-с-разметкой",
    ]
    assert [s.anchor for s in sections] == [
        "root",
        None,
        None,
        "custom_anchor",
        None,
    ]
    assert sections[4].title == "Раздел с разметкой"
    assert sections[0].text == ""
    assert sections[1].text == "Первый."
    assert sections[2].text == "Второй."
    assert sections[3].text == "Третий."
    assert sections[4].text == "Четвёртый."
    # строки атрибутов и block-атрибуты не попадают в текст
    assert all("attribute" not in s.text for s in sections)


def test_document_without_headings_returns_no_sections(tmp_path: Path) -> None:
    assert _parse(tmp_path, "Просто текст без заголовков.\n") == []


# --- Блоки ------------------------------------------------------------------


def test_code_block_text_preserved_verbatim(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
== Код

До блока.

[source,console]
----
$ git commit --amend
*не жирный* и _не курсив_ и <<не ссылка>>
[[не якорь]]
:не атрибут: value

----

После блока.
""",
    )

    assert len(sections) == 1
    body = sections[0].text
    assert body.startswith("До блока.")
    assert body.endswith("После блока.")
    for fragment in (
        "$ git commit --amend",
        "*не жирный* и _не курсив_ и <<не ссылка>>",
        "[[не якорь]]",
        ":не атрибут: value",
    ):
        assert fragment in body
    assert "[source,console]" not in body
    assert "----" not in body


def test_example_and_admonition_blocks_keep_text(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
== Примечание

[NOTE]
====
Это примечание с *жирным*.

[source,sh]
----
echo "----"
----
====

После примечания.
""",
    )

    assert len(sections) == 1
    body = sections[0].text
    assert "Это примечание с жирным." in body
    assert 'echo "----"' in body
    assert "После примечания." in body
    assert "[NOTE]" not in body
    assert "====" not in body


@pytest.mark.parametrize(
    "delimiter",
    [
        "|====",
        "|======",
        "|==============================================================",
    ],
)
def test_table_is_flattened_to_rows(tmp_path: Path, delimiter: str) -> None:
    sections = _parse(
        tmp_path,
        f"""\
== Таблица

[[rpretty_format]]
.Полезные опции
[cols="1,4",options="header"]
{delimiter}
| Опция    | Описание
| `%H`     | Хеш коммита
| `a|b`    | Значение с *жирным*
{delimiter}

После таблицы.
""",
    )

    assert len(sections) == 1
    body = sections[0].text
    lines = body.splitlines()
    assert "Полезные опции" in lines
    assert "Опция | Описание" in lines
    assert "%H | Хеш коммита" in lines
    assert "a|b | Значение с жирным" in lines
    assert "После таблицы." in lines
    assert delimiter not in body
    assert "`" not in body
    assert "[cols" not in body


def test_image_and_block_title_are_not_leaked(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
== Картинка

Перед картинкой.

.Подпись к рисунку
image::images/picture.png["Альтернативный текст"]

После картинки.
""",
    )

    body = sections[0].text
    assert "Перед картинкой." in body
    assert "После картинки." in body
    assert "image::" not in body
    assert "Подпись к рисунку" not in body


def test_lists_keep_items_and_inline_markup_cleanup(tmp_path: Path) -> None:
    sections = _parse(
        tmp_path,
        """\
== Список

* *первый* пункт
* второй пункт
  с продолжением

. раз
. два
""",
    )

    body = sections[0].text
    assert "- первый пункт" in body
    assert "- второй пункт с продолжением" in body
    assert ". раз" in body
    assert ". два" in body


# --- Include и перекрёстные ссылки -----------------------------------------


def test_parse_document_with_nested_includes_keeps_paths_and_provenance(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "ch01-test.asc",
        "[[ch01-test]]\n== Глава\n\nДо.\n\ninclude::book/part.asc[]\n",
    )
    _write(
        tmp_path / "book" / "part.asc",
        "=== Раздел\n\nТекст раздела.\n\ninclude::nested/frag.asc[]\n",
    )
    _write(
        tmp_path / "book" / "nested" / "frag.asc",
        '==== Подраздел\n\nТекст подраздела.\n\n[source,console]\n----\necho "из include"\n----\n',
    )

    sections = parse_document(load_document(tmp_path / "ch01-test.asc", tmp_path))

    assert [s.section_id for s in sections] == [
        "ch01-test",
        "ch01-test#раздел",
        "ch01-test#подраздел",
    ]
    assert sections[0].path == ("Глава",)
    assert sections[1].path == ("Глава", "Раздел")
    assert sections[2].path == ("Глава", "Раздел", "Подраздел")
    assert [s.source_file for s in sections] == [
        "ch01-test.asc",
        "book/part.asc",
        "book/nested/frag.asc",
    ]
    assert sections[2].text == 'Текст подраздела.\n\necho "из include"'


def test_parse_corpus_resolves_xrefs_between_documents(tmp_path: Path) -> None:
    _write(
        tmp_path / "ch01-test.asc",
        """\
[[ch01-test]]
== Первая глава

=== Установка

[[r_install]]
==== Установка Git

Текст про установку.

[[tbl_anchor]]
.Название таблицы
[cols="1"]
|===
| Ячейка
|===
""",
    )
    _write(
        tmp_path / "ch02-other.asc",
        """\
[[ch02-other]]
== Вторая глава

Кратко: <<ch01-test#r_install>>.

Подробнее: <<ch01-test#r_install,в разделе про установку>>.

Таблица: <<tbl_anchor>>.

См. также <<ch02-other#ch02-other>> и неизвестное <<no_such_anchor>>.
""",
    )

    sections = parse_corpus(tmp_path)
    by_id = {s.section_id: s for s in sections}
    ch02 = by_id["ch02-other"]

    assert "Кратко: Установка Git." in ch02.text
    assert "Подробнее: в разделе про установку." in ch02.text
    assert "Таблица: Название таблицы." in ch02.text
    assert "См. также Вторая глава и неизвестное ." in ch02.text
    assert "<<" not in ch02.text
    assert ">>" not in ch02.text


# --- Smoke-тест на реальном корпусе -----------------------------------------


@corpus_required
def test_smoke_all_corpus_files_parse_without_heading_loss() -> None:
    files = iter_asc_files(CORPUS)
    assert len(files) >= 100

    total_sections = 0
    for path in files:
        document = load_document(path, CORPUS)
        sections = parse_document(document)
        expected = _source_heading_count(document)
        assert len(sections) == expected, f"потеряны заголовки в {document.rel_path}"
        assert len({s.section_id for s in sections}) == len(sections)
        assert all(s.title.strip() for s in sections)
        total_sections += len(sections)

    assert total_sections >= 538


@corpus_required
def test_smoke_main_documents_structure_and_representative_sections() -> None:
    documents = load_documents(CORPUS)
    assert [d.doc_id for d in documents] == [
        "ch01-getting-started",
        "ch02-git-basics-chapter",
        "ch03-git-branching",
        "ch04-git-on-the-server",
        "ch05-distributed-git",
        "ch06-github",
        "ch07-git-tools",
        "ch08-customizing-git",
        "ch09-git-and-other-systems",
        "ch10-git-internals",
        "A-git-in-other-environments",
        "B-embedding-git-in-your-applications",
        "C-git-commands",
    ]
    assert all(not d.missing_includes for d in documents)

    sections = parse_corpus(CORPUS)
    by_id = {s.section_id: s for s in sections}

    assert len(by_id) == len(sections)
    assert len(sections) == sum(_source_heading_count(d) for d in documents)
    assert len(sections) >= 500

    # путь и уровень согласованы, у каждого подраздела есть родительский путь
    seen_paths: set[tuple[str, ...]] = set()
    for section in sections:
        assert section.path[-1] == section.title
        assert len(section.path) == section.level - 1
        if len(section.path) > 1:
            assert section.path[:-1] in seen_paths
        seen_paths.add(section.path)

    root = by_id["ch02-git-basics-chapter"]
    assert root.title == "Основы Git"
    assert root.level == 2
    assert root.anchor == "ch02-git-basics-chapter"
    assert root.path == ("Основы Git",)
    assert root.source_file == "ch02-git-basics-chapter.asc"

    undo = by_id["ch02-git-basics-chapter#r_undoing"]
    assert undo.title == "Операции отмены"
    assert undo.path == ("Основы Git", "Операции отмены")
    assert undo.anchor == "r_undoing"
    assert undo.source_file == "book/02-git-basics/sections/undoing.asc"
    assert "$ git commit --amend" in undo.text
    assert "[source,console]" not in undo.text
    assert "\n----\n" not in undo.text

    # таблица преобразована в плоский текст с сохранением рядов
    limit = by_id["ch02-git-basics-chapter#ограничение-вывода"]
    assert "-(n) | Показывает только последние n коммитов." in limit.text
    assert "|===" not in limit.text

    # include раскрыт, включая файл без расширения .asc
    ch07 = next(d for d in documents if d.doc_id == "ch07-git-tools")
    assert "book/07-git-tools/git-credential-read-only" in ch07.files
    assert "book/07-git-tools/sections/subtree-merges.asc" in ch07.files
    assert "book/07-git-tools/sections/subtree-merges.asc" in {
        s.source_file for s in sections if s.doc_id == "ch07-git-tools"
    }

    # инлайн-разметка и xref без подписи заменены читаемым текстом
    cancel = by_id["ch02-git-basics-chapter#отмена-изменений-в-файле"]
    assert "Помните, всё что попало в коммит" in cancel.text
    assert "__коммит__" not in cancel.text
    assert "<<" not in cancel.text

    editor = by_id["C-git-commands#r_core_editor"]
    assert "в разделе Выбор редактора главы 1" in editor.text
    assert "<<" not in editor.text
    assert "Редактор | Команда" in editor.text
