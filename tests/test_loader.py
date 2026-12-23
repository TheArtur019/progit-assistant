"""Тесты загрузчика корпуса: обход файлов, чтение, include и метаданные."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from progit_assistant.ingest.loader import (
    Document,
    LoadError,
    SourceFile,
    discover_main_documents,
    iter_asc_files,
    load_document,
    load_documents,
    load_source_file,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_iter_asc_files_sorted_and_ignores_other_extensions(tmp_path: Path) -> None:
    _write(tmp_path / "b.asc", "B\n")
    _write(tmp_path / "a.asc", "A\n")
    _write(tmp_path / "sub" / "c.asc", "C\n")
    _write(tmp_path / "notes.md", "не .asc\n")
    _write(tmp_path / "image.png", "не текст\n")

    files = iter_asc_files(tmp_path)

    rel_paths = [p.relative_to(tmp_path).as_posix() for p in files]
    assert rel_paths == ["a.asc", "b.asc", "sub/c.asc"]


def test_load_source_file_metadata_and_newline_normalization(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "chapter.asc"
    path.parent.mkdir(parents=True)
    path.write_bytes("Первая\r\nВторая\r\n".encode())

    src = load_source_file(path, tmp_path)

    assert isinstance(src, SourceFile)
    assert src.path == path.resolve()
    assert src.rel_path == "sub/chapter.asc"
    assert src.text == "Первая\nВторая\n"
    assert src.size_bytes == path.stat().st_size


def test_load_source_file_accepts_relative_path_to_corpus(tmp_path: Path) -> None:
    _write(tmp_path / "chapter.asc", "Текст\n")

    src = load_source_file(Path("chapter.asc"), tmp_path)

    assert src.rel_path == "chapter.asc"


def test_load_source_file_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "broken.asc"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(LoadError, match="UTF-8"):
        load_source_file(path, tmp_path)


def test_loader_reports_missing_corpus_and_file(tmp_path: Path) -> None:
    with pytest.raises(LoadError, match="Каталог корпуса не найден"):
        iter_asc_files(tmp_path / "нет-такого-каталога")

    with pytest.raises(LoadError, match="Файл корпуса не найден"):
        load_source_file(tmp_path / "missing.asc", tmp_path)

    with pytest.raises(LoadError, match="Файл документа не найден"):
        load_document(tmp_path / "missing.asc", tmp_path)


def test_discover_main_documents_order_and_filtering(tmp_path: Path) -> None:
    for name in (
        "ch10-j.asc",
        "ch02-b.asc",
        "ch01-a.asc",
        "C-app.asc",
        "A-app.asc",
        "B-app.asc",
        "index.asc",
        "progit.asc",
        "README.asc",
    ):
        _write(tmp_path / name, "= Документ\n")
    _write(tmp_path / "book" / "ch99-nested.asc", "= Не основной\n")

    docs = discover_main_documents(tmp_path)

    assert [p.name for p in docs] == [
        "ch01-a.asc",
        "ch02-b.asc",
        "ch10-j.asc",
        "A-app.asc",
        "B-app.asc",
        "C-app.asc",
    ]
    assert all(p.is_absolute() for p in docs)


def test_discover_main_documents_requires_chapters(tmp_path: Path) -> None:
    _write(tmp_path / "index.asc", "= Index\n")
    _write(tmp_path / "progit.asc", "= Pro Git\n")

    with pytest.raises(LoadError, match="fetch_corpus"):
        discover_main_documents(tmp_path)


def test_load_documents_returns_main_documents(tmp_path: Path) -> None:
    _write(tmp_path / "ch01-one.asc", "= Один\n")
    _write(tmp_path / "A-app.asc", "= Приложение\n")

    docs = load_documents(tmp_path)

    assert [d.doc_id for d in docs] == ["ch01-one", "A-app"]
    assert all(isinstance(d, Document) for d in docs)


def test_load_document_expands_nested_relative_includes_and_tracks_files(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "ch01-test.asc",
        "[[ch01-test]]\n== Глава\n\nДо включения.\n\n"
        "include::book/part.asc[]\n\nПосле включения.\n",
    )
    _write(
        tmp_path / "book" / "part.asc",
        "=== Раздел из part\n\nТекст part.\n\n"
        "include::nested/frag.asc[leveloffset=+1]\n\nКонец part.\n",
    )
    _write(
        tmp_path / "book" / "nested" / "frag.asc",
        "==== Подраздел из frag\n\nТекст frag.\n\n"
        "[source,console]\n----\ninclude::snippet.txt[]\n----\n",
    )
    _write(tmp_path / "book" / "nested" / "snippet.txt", 'puts "привет"\n')

    document = load_document(tmp_path / "ch01-test.asc", tmp_path)

    assert document.doc_id == "ch01-test"
    assert document.rel_path == "ch01-test.asc"
    assert document.missing_includes == ()
    assert document.files == (
        "ch01-test.asc",
        "book/part.asc",
        "book/nested/frag.asc",
        "book/nested/snippet.txt",
    )
    by_text = {line.text: line.file for line in document.lines}
    assert by_text["До включения."] == "ch01-test.asc"
    assert by_text["Текст part."] == "book/part.asc"
    assert by_text["Текст frag."] == "book/nested/frag.asc"
    assert by_text['puts "привет"'] == "book/nested/snippet.txt"
    assert by_text["После включения."] == "ch01-test.asc"
    assert "include::" not in document.text
    # include внутри код-блока раскрывается до парсинга, как препроцессор AsciiDoc
    assert '[source,console]\n----\nputs "привет"\n----' in document.text


def test_load_document_missing_include_skipped_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(
        tmp_path / "ch01-test.asc",
        "До.\n\ninclude::missing.asc[]\n\nПосле.\n",
    )

    with caplog.at_level(logging.WARNING, logger="progit_assistant.ingest.loader"):
        document = load_document(tmp_path / "ch01-test.asc", tmp_path)

    assert [line.text for line in document.lines if line.text] == ["До.", "После."]
    assert document.missing_includes == ("ch01-test.asc: include::missing.asc[]",)
    assert any("missing.asc" in record.message for record in caplog.records)


def test_load_document_detects_include_cycle(tmp_path: Path) -> None:
    _write(tmp_path / "a.asc", "A\n\ninclude::b.asc[]\n")
    _write(tmp_path / "b.asc", "B\n\ninclude::a.asc[]\n")

    with pytest.raises(LoadError, match="Циклический include"):
        load_document(tmp_path / "a.asc", tmp_path)


def test_load_document_self_include_is_cycle(tmp_path: Path) -> None:
    _write(tmp_path / "a.asc", "include::a.asc[]\n")

    with pytest.raises(LoadError, match="Циклический include"):
        load_document(tmp_path / "a.asc", tmp_path)


def test_load_document_ignores_non_include_lines_with_similar_prefix(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "a.asc",
        "include::not-a-directive\nТекст с include::x[] внутри строки.\n  include::nested.asc[]\n",
    )
    _write(tmp_path / "nested.asc", "Вложенный текст\n")

    document = load_document(tmp_path / "a.asc", tmp_path)

    texts = [line.text for line in document.lines if line.text]
    assert texts == [
        "include::not-a-directive",
        "Текст с include::x[] внутри строки.",
        "Вложенный текст",
    ]
