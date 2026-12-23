"""Обход и чтение файлов корпуса, раскрытие директив ``include::``.

Загрузчик не знает про разметку AsciiDoc: он читает исходники в UTF-8,
нормализует переводы строк, рекурсивно подставляет содержимое ``include::``
относительно каталога включающего файла и сохраняет для каждой строки путь
файла-источника (нужен парсеру для метаданных ``source_file``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

INCLUDE_RE = re.compile(r"^\s*include::([^\[\s]+)\[[^\]]*\]\s*$")
_MAIN_CHAPTER_RE = re.compile(r"^ch(\d{2})-.+\.asc$")
_MAIN_APPENDIX_RE = re.compile(r"^([ABC])-.+\.asc$")


class LoadError(RuntimeError):
    """Ошибка чтения корпуса или раскрытия include."""


@dataclass(frozen=True)
class SourceLine:
    """Одна строка раскрытого документа с путём файла-источника."""

    text: str
    file: str


@dataclass(frozen=True)
class SourceFile:
    """Прочитанный файл корпуса и его метаданные."""

    path: Path
    rel_path: str
    text: str
    size_bytes: int


@dataclass(frozen=True)
class Document:
    """Документ корпуса (глава/приложение) с раскрытыми include."""

    doc_id: str
    path: Path
    rel_path: str
    lines: tuple[SourceLine, ...]
    files: tuple[str, ...]
    missing_includes: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _rel_posix(path: Path, corpus_root: Path) -> str:
    try:
        return path.resolve().relative_to(corpus_root.resolve()).as_posix()
    except ValueError as exc:
        raise LoadError(f"Файл {path} находится вне каталога корпуса {corpus_root}") from exc


def _check_root(corpus_root: Path) -> Path:
    root = Path(corpus_root)
    if not root.is_dir():
        raise LoadError(
            f"Каталог корпуса не найден: {root}. Запустите `uv run python scripts/fetch_corpus.py`."
        )
    return root


def iter_asc_files(corpus_root: Path) -> list[Path]:
    """Вернуть все ``*.asc`` файлы корпуса в стабильном порядке."""
    root = _check_root(corpus_root)
    files = [p for p in root.rglob("*.asc") if p.is_file()]
    return sorted(files, key=lambda p: _rel_posix(p, root))


def discover_main_documents(corpus_root: Path) -> list[Path]:
    """Найти основные документы корпуса: главы ``ch01``…``ch10`` и приложения A/B/C."""
    root = _check_root(corpus_root)
    found: list[Path] = []
    for path in root.iterdir():
        if not path.is_file() or path.suffix != ".asc":
            continue
        name = path.name
        if _MAIN_CHAPTER_RE.match(name) or _MAIN_APPENDIX_RE.match(name):
            found.append(path)

    def sort_key(path: Path) -> tuple[int, int, str]:
        ch = _MAIN_CHAPTER_RE.match(path.name)
        if ch:
            return (0, int(ch.group(1)), path.name)
        return (1, ord(path.name[0]), path.name)

    docs = sorted(found, key=sort_key)
    if not docs:
        raise LoadError(
            f"В каталоге корпуса {root} не найдены главы ch01…ch10 и приложения A/B/C. "
            "Запустите `uv run python scripts/fetch_corpus.py`."
        )
    return [p.resolve() for p in docs]


def _resolve_input_path(path: Path, root: Path) -> Path:
    """Принять абсолютный путь, путь от cwd или путь относительно корпуса."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (root / candidate).resolve()


def load_source_file(path: Path, corpus_root: Path) -> SourceFile:
    """Прочитать один файл корпуса и вернуть его текст и метаданные."""
    root = _check_root(corpus_root)
    file_path = _resolve_input_path(path, root)
    if not file_path.is_file():
        raise LoadError(f"Файл корпуса не найден: {file_path}")
    try:
        raw = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise LoadError(f"Файл {file_path} не в UTF-8: {exc}") from exc
    return SourceFile(
        path=file_path.resolve(),
        rel_path=_rel_posix(file_path, root),
        text=_normalize_newlines(raw),
        size_bytes=file_path.stat().st_size,
    )


def _expand_file(
    path: Path,
    corpus_root: Path,
    active: tuple[Path, ...],
    files: list[str],
    missing: list[str],
) -> list[SourceLine]:
    resolved = path.resolve()
    if resolved in active:
        chain = " -> ".join(p.name for p in (*active, resolved))
        raise LoadError(f"Циклический include: {chain}")

    src = load_source_file(resolved, corpus_root)
    files.append(src.rel_path)
    result: list[SourceLine] = []
    child_active = (*active, resolved)

    raw_lines = src.text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    for raw_line in raw_lines:
        match = INCLUDE_RE.match(raw_line)
        if match is None:
            result.append(SourceLine(raw_line, src.rel_path))
            continue

        target_name = match.group(1)
        target = (resolved.parent / target_name).resolve()
        if not target.is_file():
            note = f"{src.rel_path}: include::{target_name}[]"
            missing.append(note)
            logger.warning("include не найден: %s (из %s)", target_name, src.rel_path)
            continue
        result.extend(_expand_file(target, corpus_root, child_active, files, missing))

    return result


def load_document(path: Path, corpus_root: Path) -> Document:
    """Загрузить документ с рекурсивным раскрытием ``include::``."""
    root = _check_root(corpus_root)
    file_path = _resolve_input_path(path, root)
    if not file_path.is_file():
        raise LoadError(f"Файл документа не найден: {file_path}")

    files: list[str] = []
    missing: list[str] = []
    lines = _expand_file(file_path, root, (), files, missing)
    return Document(
        doc_id=file_path.stem,
        path=file_path.resolve(),
        rel_path=_rel_posix(file_path, root),
        lines=tuple(lines),
        files=tuple(dict.fromkeys(files)),
        missing_includes=tuple(missing),
    )


def load_documents(corpus_root: Path) -> list[Document]:
    """Загрузить все основные документы корпуса (10 глав + 3 приложения)."""
    root = _check_root(corpus_root)
    return [load_document(path, root) for path in discover_main_documents(root)]
