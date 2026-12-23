import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fetch_corpus.py"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="для тестов загрузки корпуса нужен git"
)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_corpus", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = _load_script()


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.stdout.strip()


def _write(path: Path, text: str = "текст\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_upstream(tmp_path: Path) -> Path:
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    for i in range(1, 11):
        _write(repo / f"ch{i:02d}-chapter.asc", f"= Глава {i}\n")
    _write(repo / "A-app.asc")
    _write(repo / "B-app.asc")
    _write(repo / "C-app.asc")
    _write(repo / "index.asc")
    _write(repo / "progit.asc")
    _write(repo / "book" / "01-intro" / "sections" / "about.asc", "== About\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def test_fetch_clones_and_writes_metadata(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    dest = tmp_path / "data" / "raw" / "progit2-ru"
    meta = tmp_path / "data" / "corpus_meta.json"

    metadata, action = fetch.fetch_corpus(str(upstream), dest, meta)

    assert action == "cloned"
    assert (dest / "progit.asc").is_file()
    saved = json.loads(meta.read_text(encoding="utf-8"))
    assert saved == metadata
    assert metadata["repository"] == str(upstream)
    assert metadata["branch"] == "main"
    assert metadata["commit"] == _git(upstream, "rev-parse", "HEAD")
    assert metadata["commit_date"]
    assert metadata["required"]["chapters"]["ch01"] == "ch01-chapter.asc"
    assert metadata["required"]["chapters"]["ch10"] == "ch10-chapter.asc"
    assert metadata["required"]["appendices"] == {
        "A": "A-app.asc",
        "B": "B-app.asc",
        "C": "C-app.asc",
    }
    assert metadata["required"]["index"] == "index.asc"
    assert metadata["required"]["progit"] == "progit.asc"
    assert metadata["stats"] == {
        "files": 16,
        "total_bytes": metadata["stats"]["total_bytes"],
        "asc_files": 16,
        "asc_bytes": metadata["stats"]["asc_bytes"],
    }
    assert metadata["stats"]["asc_bytes"] > 0


def test_fetch_updates_existing_clone(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    dest = tmp_path / "corpus"
    meta = tmp_path / "corpus_meta.json"
    _, action = fetch.fetch_corpus(str(upstream), dest, meta)
    assert action == "cloned"

    _write(upstream / "book" / "02-new" / "sections" / "new.asc", "== New\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-m", "add section")
    new_head = _git(upstream, "rev-parse", "HEAD")

    metadata, action = fetch.fetch_corpus(str(upstream), dest, meta)

    assert action == "updated"
    assert metadata["commit"] == new_head
    assert metadata["stats"]["asc_files"] == 17
    assert (dest / "book" / "02-new" / "sections" / "new.asc").is_file()


def test_fetch_without_metadata_file(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    dest = tmp_path / "corpus"

    metadata, action = fetch.fetch_corpus(str(upstream), dest, None)

    assert action == "cloned"
    assert "action" not in metadata
    assert "repository" in metadata


def test_missing_required_file_raises(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    (upstream / "progit.asc").unlink()
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-m", "drop progit")

    with pytest.raises(fetch.FetchError, match="progit.asc"):
        fetch.fetch_corpus(str(upstream), tmp_path / "corpus", None)


def test_missing_chapter_raises(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    (upstream / "ch05-chapter.asc").unlink()
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-m", "drop ch05")

    with pytest.raises(fetch.FetchError, match=r"ch05-\*\.asc"):
        fetch.fetch_corpus(str(upstream), tmp_path / "corpus", None)


def test_ambiguous_chapter_raises(tmp_path: Path) -> None:
    upstream = _make_upstream(tmp_path)
    _write(upstream / "ch01-duplicate.asc")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-m", "duplicate ch01")

    with pytest.raises(fetch.FetchError, match="ch01: несколько файлов"):
        fetch.fetch_corpus(str(upstream), tmp_path / "corpus", None)


def test_non_empty_non_git_dest_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "occupied"
    dest.mkdir()
    (dest / "file.txt").write_text("x", encoding="utf-8")

    with pytest.raises(fetch.FetchError, match="не является git-репозиторием"):
        fetch.fetch_corpus(str(tmp_path / "upstream"), dest, None)


def test_main_prints_summary_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = _make_upstream(tmp_path)
    dest = tmp_path / "corpus"
    meta = tmp_path / "corpus_meta.json"

    code = fetch.main(["--repo", str(upstream), "--dest", str(dest), "--meta", str(meta)])

    assert code == 0
    out = capsys.readouterr().out
    assert "Главы: 10/10" in out
    assert "Приложения: 3/3" in out
    assert "index.asc, progit.asc" in out
    assert meta.is_file()


def test_main_returns_error_for_missing_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = fetch.main(
        [
            "--repo",
            str(tmp_path / "missing-upstream"),
            "--dest",
            str(tmp_path / "corpus"),
            "--meta",
            str(tmp_path / "meta.json"),
        ]
    )

    assert code == 1
    assert "Ошибка:" in capsys.readouterr().err
