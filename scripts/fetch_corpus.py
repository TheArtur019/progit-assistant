#!/usr/bin/env python3
"""Загрузка, обновление и проверка корпуса progit2-ru (этап M1.1).

Скрипт клонирует репозиторий корпуса в data/raw/progit2-ru (или обновляет уже
скачанный), проверяет наличие обязательных файлов (главы ch01…ch10, приложения
A/B/C, index.asc и progit.asc), печатает статистику и сохраняет метаданные
(коммит, дата, размеры) в data/corpus_meta.json.

Пример:
    uv run python scripts/fetch_corpus.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "https://github.com/progit/progit2-ru.git"
DEFAULT_DEST = PROJECT_ROOT / "data" / "raw" / "progit2-ru"
DEFAULT_META = PROJECT_ROOT / "data" / "corpus_meta.json"

CHAPTER_RE = re.compile(r"^(ch\d{2})-.+\.asc$")
APPENDIX_RE = re.compile(r"^([ABC])-.+\.asc$")
EXPECTED_CHAPTERS = tuple(f"ch{i:02d}" for i in range(1, 11))
EXPECTED_APPENDICES = ("A", "B", "C")
REQUIRED_ROOT_FILES = ("index.asc", "progit.asc")


class FetchError(RuntimeError):
    """Ошибка скачивания или проверки корпуса."""


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    cmd = ["git", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise FetchError("git не найден в PATH — установите Git и повторите запуск") from exc
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip()
        raise FetchError(
            f"команда `{' '.join(cmd)}` завершилась с ошибкой: {details or exc.returncode}"
        ) from exc
    return proc.stdout.strip()


def ensure_repo(repo: str, dest: Path) -> str:
    """Склонировать корпус или обновить существующий клон.

    Возвращает действие: ``"cloned"`` или ``"updated"``.
    """
    dest = Path(dest).resolve()
    if (dest / ".git").exists():
        _run_git(["pull", "--ff-only", "--quiet"], cwd=dest)
        return "updated"

    if dest.exists():
        if not dest.is_dir() or any(dest.iterdir()):
            raise FetchError(
                f"{dest} уже существует и не является git-репозиторием — "
                "удалите каталог или укажите другой --dest"
            )
        dest.rmdir()

    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_git(["clone", "--depth", "1", "--quiet", repo, str(dest)])
    return "cloned"


def discover_required(dest: Path) -> dict[str, Any]:
    """Найти обязательные файлы корпуса и вернуть их имена.

    Бросает FetchError, если чего-то не хватает или файл неоднозначен.
    """
    root_asc = sorted(p.name for p in dest.iterdir() if p.is_file() and p.suffix == ".asc")
    chapters_found: dict[str, list[str]] = {}
    appendices_found: dict[str, list[str]] = {}
    for name in root_asc:
        ch = CHAPTER_RE.match(name)
        if ch:
            chapters_found.setdefault(ch.group(1), []).append(name)
            continue
        app = APPENDIX_RE.match(name)
        if app:
            appendices_found.setdefault(app.group(1), []).append(name)

    problems: list[str] = []

    chapters: dict[str, str] = {}
    for key in EXPECTED_CHAPTERS:
        found = chapters_found.get(key, [])
        if not found:
            problems.append(f"{key}-*.asc")
        elif len(found) > 1:
            problems.append(f"{key}: несколько файлов ({', '.join(found)})")
        else:
            chapters[key] = found[0]

    appendices: dict[str, str] = {}
    for key in EXPECTED_APPENDICES:
        found = appendices_found.get(key, [])
        if not found:
            problems.append(f"{key}-*.asc")
        elif len(found) > 1:
            problems.append(f"{key}: несколько файлов ({', '.join(found)})")
        else:
            appendices[key] = found[0]

    for name in REQUIRED_ROOT_FILES:
        if not (dest / name).is_file():
            problems.append(name)

    if problems:
        raise FetchError(
            "в корпусе отсутствуют или неоднозначны обязательные файлы: " + ", ".join(problems)
        )

    return {
        "chapters": chapters,
        "appendices": appendices,
        "index": "index.asc",
        "progit": "progit.asc",
    }


def collect_stats(dest: Path) -> dict[str, int]:
    """Посчитать файлы и байты корпуса (без каталога .git)."""
    files = asc_files = total_bytes = asc_bytes = 0
    for dirpath, dirnames, filenames in os.walk(dest):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in filenames:
            path = Path(dirpath) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            files += 1
            total_bytes += size
            if path.suffix == ".asc":
                asc_files += 1
                asc_bytes += size
    return {
        "files": files,
        "total_bytes": total_bytes,
        "asc_files": asc_files,
        "asc_bytes": asc_bytes,
    }


def git_info(dest: Path) -> dict[str, str]:
    """Получить ветку, коммит и дату коммита клона."""
    return {
        "branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=dest),
        "commit": _run_git(["rev-parse", "HEAD"], cwd=dest),
        "commit_date": _run_git(["log", "-1", "--format=%cI"], cwd=dest),
    }


def _display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("Б", "КиБ", "МиБ", "ГиБ"):
        if size < 1024 or unit == "ГиБ":
            return f"{size:.0f} {unit}" if unit == "Б" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} Б"


def fetch_corpus(
    repo: str = DEFAULT_REPO,
    dest: Path = DEFAULT_DEST,
    meta: Path | None = DEFAULT_META,
) -> tuple[dict[str, Any], str]:
    """Скачать/обновить корпус, проверить его и сохранить метаданные.

    Возвращает пару (метаданные, действие).
    """
    dest = Path(dest)
    action = ensure_repo(repo, dest)
    required = discover_required(dest)
    info = git_info(dest)
    metadata: dict[str, Any] = {
        "repository": repo,
        "path": _display_path(dest),
        "branch": info["branch"],
        "commit": info["commit"],
        "commit_date": info["commit_date"],
        "stats": collect_stats(dest),
        "required": required,
    }
    if meta is not None:
        meta = Path(meta)
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return metadata, action


def format_summary(metadata: dict[str, Any], action: str, meta: Path | None = DEFAULT_META) -> str:
    """Сформировать человекочитаемую сводку по корпусу."""
    stats = metadata["stats"]
    required = metadata["required"]
    action_ru = {"cloned": "склонирован", "updated": "обновлён"}.get(action, action)
    lines = [
        f"Корпус: {metadata['path']} ({action_ru})",
        f"Коммит: {metadata['commit'][:12]} ({metadata['commit_date']}), "
        f"ветка {metadata['branch']}",
        f"Файлов: {stats['files']} ({_human_size(stats['total_bytes'])}), "
        f".asc: {stats['asc_files']} ({_human_size(stats['asc_bytes'])})",
        f"Главы: {len(required['chapters'])}/{len(EXPECTED_CHAPTERS)} "
        f"({', '.join(required['chapters'])})",
        f"Приложения: {len(required['appendices'])}/{len(EXPECTED_APPENDICES)} "
        f"({', '.join(required['appendices'])})",
        "Обязательные файлы: index.asc, progit.asc — есть",
    ]
    if meta is not None:
        lines.append(f"Метаданные: {_display_path(meta)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Скачать/обновить и проверить корпус progit2-ru.")
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"URL или путь к репозиторию корпуса (по умолчанию {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"каталог корпуса (по умолчанию {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
        help=f"файл метаданных (по умолчанию {DEFAULT_META})",
    )
    parser.add_argument(
        "--no-meta",
        action="store_true",
        help="не записывать файл метаданных",
    )
    args = parser.parse_args(argv)

    meta = None if args.no_meta else args.meta
    try:
        metadata, action = fetch_corpus(args.repo, args.dest, meta)
    except FetchError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(format_summary(metadata, action, meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
