# ProGit Assistant

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-fast-DE5FE9?style=for-the-badge)](https://docs.astral.sh/uv/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3.5%3A4b-111111?style=for-the-badge)](https://ollama.com/)
[![Qwen3](https://img.shields.io/badge/Qwen3-Embedding%20%2B%20Reranker-6B46C1?style=for-the-badge)](https://huggingface.co/Qwen)
[![FAISS](https://img.shields.io/badge/FAISS-dense%20search-0467DF?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![BM25](https://img.shields.io/badge/BM25-RRF-0F766E?style=for-the-badge)](https://github.com/dorianbrown/rank_bm25)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docs.docker.com/compose/)

ProGit Assistant — локальный RAG-ассистент по русскому переводу книги [Pro Git](https://git-scm.com/book/ru/v2). Он ищет ответ в исходниках AsciiDoc, отвечает только по найденным разделам и показывает источники. Доступен через CLI, веб-интерфейс Streamlit и Docker Compose; модели работают локально.

## Возможности

- **Гибридный поиск:** dense-поиск на FAISS + `Qwen3-Embedding-0.6B`, sparse-поиск BM25 и их объединение через Reciprocal Rank Fusion.
- **Реранжирование:** опциональный `Qwen3-Reranker-0.6B` для уточнения топ-выдачи.
- **Ответы по контексту:** локальная модель `qwen3.5:4b` через Ollama, ссылки на источники `[1]…[n]` и корректный отказ, если ответа в книге нет.
- **Кэширование:** готовые индексы, эмбеддинги и оценки judge переиспользуются между запусками.
- **Интерфейсы:** команда `rag` (`index`, `ask`, `eval`, `compare`) и Streamlit-демо с подсветкой источников.
- **Оценка качества:** датасет из 71 вопроса, section-level метрики поиска и LLM-judge ответов.

## Как это работает

```mermaid
flowchart LR
    A["progit2-ru (.asc)"] --> B["AsciiDoc parser"]
    B --> C["Chunking"]
    C --> D["Qwen3-Embedding-0.6B"]
    D --> E[("FAISS")]
    C --> F[("BM25")]
    Q["Вопрос"] --> G["Hybrid RRF"]
    E --> G
    F --> G
    G --> R["Qwen3-Reranker (опционально)"]
    R --> L["Ollama qwen3.5:4b"]
    L --> O["Ответ + источники [n]"]
```

## Быстрый старт

Нужны Python 3.12 (его установит `uv`) и локальная [Ollama](https://ollama.com/download).

### Локально

```bash
uv sync

# Ollama: запустите приложение или сервер и скачайте модель
ollama serve
ollama pull qwen3.5:4b

# Корпус, индекс и первый вопрос
uv run python scripts/fetch_corpus.py
uv run rag index --config configs/base.yaml
uv run rag ask --config configs/base.yaml --question "Как отменить изменения в файле, не трогая индекс?"

# Веб-интерфейс
uv run streamlit run app/streamlit_app.py
```

`configs/base.yaml` использует имена моделей Hugging Face — при первом запуске они скачаются автоматически. Ollama слушает `http://localhost:11434`; адрес можно переопределить переменной `OLLAMA_BASE_URL` (она имеет приоритет над `generation.base_url` из YAML).

### Docker

Ollama остаётся на хосте, контейнер обращается к ней через `http://host.docker.internal:11434`.

```bash
docker compose build
docker compose run --rm app python scripts/fetch_corpus.py
docker compose run --rm app rag index --config configs/base.yaml
docker compose up
```

Streamlit откроется на [http://localhost:8501](http://localhost:8501). Данные, индексы и отчёты сохраняются в `./data`, `./artifacts` и `./results`. Адрес Ollama можно переопределить переменной `PROGIT_DOCKER_OLLAMA_BASE_URL`. Первый `rag index` в контейнере скачает модель эмбеддингов в `./artifacts/huggingface`; на CPU индексация может занять заметное время.

## CLI

```bash
uv run rag index --config configs/base.yaml
uv run rag ask --config configs/base.yaml --question "Что такое ветка в Git?"
uv run rag eval --config configs/base.yaml --limit 10
uv run rag compare \
  --configs configs/experiments/01_fixed_dense.yaml configs/experiments/02_headings_dense.yaml \
  --limit 10
```

- `rag index` строит или берёт из кэша индекс для конфига.
- `rag ask` печатает ответ и пронумерованные источники; логи идут в stderr.
- `rag eval` сохраняет `metrics.json`, `predictions.jsonl` и `report.md` в `results/<run_id>/`.
- `rag compare` дополнительно создаёт сводные `comparison.md` и `comparison.json`.
- Коды возврата: `0` — успех (включая корректный отказ), `1` — ошибка конфига/данных/индекса/модели, `2` — Ollama недоступна.

## Конфигурация

Основные параметры задаются в `configs/base.yaml`: стратегия чанкинга, режим поиска, top-k, модели и промпт. Для локальных путей к уже скачанным моделям создайте `configs/local.yaml` (файл в `.gitignore`):

```yaml
embedding:
  model: ~/models/Qwen3-Embedding-0.6B

retrieval:
  rerank:
    enabled: true
    model: ~/models/Qwen3-Reranker-0.6B
```

На Windows укажите пути вида `E:/models/Qwen3-Embedding-0.6B`. Скачать модели заранее:

```bash
uv run hf download Qwen/Qwen3-Embedding-0.6B --local-dir ~/models/Qwen3-Embedding-0.6B
uv run hf download Qwen/Qwen3-Reranker-0.6B --local-dir ~/models/Qwen3-Reranker-0.6B
```

`embedding.device: auto` выбирает `cuda → mps → cpu`; на CPU всё работает без дополнительной настройки, но медленнее. CUDA-сборка PyTorch при необходимости ставится поверх окружения:

```bash
uv pip install --reinstall --torch-backend=auto "torch==2.16.0"
```

## Качество

Оценка проводится на 71 вопросе (55 answerable и 16 unanswerable) по разделам книги. Лучшая конфигурация — `06_hybrid_rerank_concise`:

| Конфигурация | Recall@5 | MRR | Refusal accuracy | Correctness |
|---|---:|---:|---:|---:|
| `02_headings_dense` (dense-бейзлайн) | 0.945 | 0.915 | 1.000 | 1.845 |
| `06_hybrid_rerank_concise` (лучшая) | **0.982** | **0.952** | **1.000** | **1.930** |

Ручная проверка 20% ответов показала согласие с LLM-judge **96.7%**. Полная таблица по 8 конфигурациям, примеры ошибок и выводы — в [отчёте](results/reference/report.md); машиночитаемые результаты — в [`summary.json`](results/reference/summary.json) и [`metrics.json`](results/reference/metrics.json), ручная разметка — в [`manual_check.jsonl`](results/reference/manual_check.jsonl).

Воспроизвести сравнение конфигураций:

```bash
uv run python scripts/run_experiments.py
```

## Структура проекта

```text
app/                    Streamlit-интерфейс
configs/                base.yaml, локальные конфиги, experiments/ (8 конфигураций)
data/                   eval-датасет и примеры чанков; корпус скачивается скриптом
scripts/                fetch_corpus, chunk_corpus, generate_questions, run_experiments, check_judge_agreement
src/progit_assistant/
  ingest/               загрузка корпуса и парсинг AsciiDoc
  chunking/             стратегии fixed, headings, recursive
  indexing/             эмбеддинги, FAISS, BM25, кэш индексов
  retrieval/            dense, sparse, hybrid RRF, реранкер
  generation/           Ollama-клиент, промпты, разбор ответа
  evaluation/           датасет, метрики, judge, отчёты
  cli.py                команды rag
tests/                  pytest и Streamlit AppTest
results/reference/      эталонный отчёт, метрики и ручная проверка judge
Dockerfile / compose.yaml / .dockerignore
```

## Разработка

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Опциональные тесты реальных моделей используют `configs/local.yaml`, если он есть, и пропускаются на чистом клоне.

## Ограничения

- Поддерживается только русский перевод Pro Git в формате AsciiDoc; PDF/HTML и другие корпуса не входят в v1.
- Генерация и judge требуют запущенной Ollama с моделью `qwen3.5:4b`; судья оценивает ответы той же модели, поэтому его согласие с человеком проверено вручную на 20% выборки.
- Датасет из 71 вопроса ограничивает статистическую точность оценки; dense-бейзлайн уже близок к потолку метрики (Recall@5 = 0.945).
- Нет авторизации, истории чатов и стриминга ответов.

## Лицензия корпуса и атрибуция

Текст книги Pro Git распространяется по лицензии
[Creative Commons Attribution-NonCommercial-ShareAlike 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Авторы оригинала — Scott Chacon и Ben Straub; русский перевод — участники проекта
[progit2-ru](https://github.com/progit/progit2-ru). Корпус в репозиторий не коммитится,
скачивается скриптом `scripts/fetch_corpus.py` и используется только в некоммерческих
целях.
