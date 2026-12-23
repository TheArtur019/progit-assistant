"""BM25-индекс для лексического поиска по русскому корпусу (этап M2.2).

Используется ``rank_bm25.BM25Okapi`` с простой детерминированной токенизацией:
нижний регистр, ``ё → е``, разбиение по не-алфавитно-цифровым символам. Без
стемминга и стоп-слов — корпус небольшой, а предсказуемость важнее агрессивной
нормализации. Индекс сериализуется в ``bm25.pkl`` вместе с версией токенизатора.
"""

from __future__ import annotations

import contextlib
import math
import pickle
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

__all__ = [
    "BM25_B",
    "BM25_K1",
    "TOKENIZER_VERSION",
    "BM25Error",
    "BM25Index",
    "tokenize",
]

BM25_K1 = 1.5
BM25_B = 0.75
TOKENIZER_VERSION = "ru-v1"

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class BM25Error(RuntimeError):
    """Ошибка построения, сохранения, загрузки или поиска BM25-индекса."""


class _LuceneBM25(BM25Okapi):
    """BM25Okapi с IDF как в Lucene: ``log(1 + (N - df + 0.5) / (df + 0.5))``.

    Формула Lucene всегда положительна, поэтому BM25 корректно ранжирует даже
    на корпусе из одного-двух документов, где классический IDF Окапи может быть
    нулевым или отрицательным. Остальная формула (k1, b) — из ``rank_bm25``.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        self.idf: dict[str, float] = {
            word: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for word, freq in nd.items()
        }
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


def tokenize(text: str) -> list[str]:
    """Простая токенизация для русского текста.

    Нижний регистр, замена ``ё`` на ``е`` (чтобы «перейдём» и «перейдем»
    совпадали), слова и числа — серии букв/цифр; пунктуация и дефисы служат
    разделителями. Латинские слова (``git``, ``commit``) сохраняются как есть.
    """
    if not isinstance(text, str):
        raise BM25Error(f"tokenize: ожидается строка, получено {type(text).__name__}")
    normalized = text.casefold().replace("ё", "е")
    return _TOKEN_RE.findall(normalized)


class BM25Index:
    """Лексический индекс BM25 над последовательностью текстовых документов."""

    def __init__(self, bm25: BM25Okapi) -> None:
        if not isinstance(bm25, BM25Okapi):
            raise BM25Error(f"Ожидался BM25Okapi, получено {type(bm25).__name__}")
        self._bm25 = bm25

    @classmethod
    def build(cls, texts: Sequence[str]) -> BM25Index:
        """Построить BM25-индекс по текстам документов (порядок сохраняется)."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise BM25Error("bm25.build: ожидается последовательность строк")
        if not texts:
            raise BM25Error("bm25.build: нужен хотя бы один документ")

        tokenized: list[list[str]] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise BM25Error(
                    f"bm25.build[{index}]: ожидается строка, получено {type(text).__name__}"
                )
            if not text.strip():
                raise BM25Error(f"bm25.build[{index}]: пустой текст")
            tokens = tokenize(text)
            if not tokens:
                raise BM25Error(f"bm25.build[{index}]: в тексте нет токенов")
            tokenized.append(tokens)

        try:
            bm25 = _LuceneBM25(tokenized, k1=BM25_K1, b=BM25_B)
        except Exception as exc:
            raise BM25Error(f"Не удалось построить BM25-индекс: {exc}") from exc
        return cls(bm25)

    @property
    def count(self) -> int:
        """Число документов в индексе."""
        return int(self._bm25.corpus_size)

    def get_scores(self, query: str) -> np.ndarray:
        """Оценки BM25 всех документов для запроса (float64, форма ``(count,)``)."""
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(self.count, dtype=np.float64)
        try:
            scores = self._bm25.get_scores(tokens)
        except Exception as exc:
            raise BM25Error(f"Ошибка расчёта BM25: {exc}") from exc
        return np.asarray(scores, dtype=np.float64)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Вернуть до ``k`` пар ``(индекс_документа, оценка)`` по убыванию оценки.

        Документы с нулевой/отрицательной оценкой (нет совпадений или
        вырожденный крошечный корпус) не включаются; при равных оценках порядок
        определяется индексом документа.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise BM25Error("bm25.search: k должно быть целым числом > 0")

        scores = self.get_scores(query)
        matches = [(index, float(score)) for index, score in enumerate(scores) if score > 0.0]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:k]

    def save(self, path: str | Path) -> None:
        """Сериализовать индекс (вместе с параметрами и версией токенизатора)."""
        target = Path(path)
        payload: dict[str, Any] = {
            "format": "progit-bm25",
            "format_version": 1,
            "tokenizer": TOKENIZER_VERSION,
            "k1": float(self._bm25.k1),
            "b": float(self._bm25.b),
            "bm25": self._bm25,
        }
        temp = target.with_name(f"{target.name}.tmp")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with temp.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temp.replace(target)
        except Exception as exc:
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
            raise BM25Error(f"Не удалось сохранить BM25-индекс {target}: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        """Загрузить индекс, сохранённый :meth:`save`."""
        source = Path(path)
        if not source.is_file():
            raise BM25Error(f"BM25-индекс не найден: {source}")
        try:
            with source.open("rb") as handle:
                payload = pickle.load(handle)  # локальный артефакт проекта
        except Exception as exc:
            raise BM25Error(f"Не удалось прочитать BM25-индекс {source}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "progit-bm25":
            raise BM25Error(f"{source}: файл не является BM25-индексом ProGit Assistant")
        if payload.get("tokenizer") != TOKENIZER_VERSION:
            raise BM25Error(
                f"{source}: индекс построен другой версией токенизатора "
                f"({payload.get('tokenizer')!r} вместо {TOKENIZER_VERSION!r}); "
                "пересоберите индекс командой `uv run rag index --config ...`"
            )
        bm25 = payload.get("bm25")
        if not isinstance(bm25, BM25Okapi):
            raise BM25Error(f"{source}: повреждённые данные BM25-индекса")
        return cls(bm25)
