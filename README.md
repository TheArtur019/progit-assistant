# ProGit Assistant

CLI-инструмент и исследовательский стенд для поиска ответов по русскому переводу книги
[Pro Git](https://git-scm.com/book/ru/v2) (репозиторий корпуса: [progit/progit2-ru](https://github.com/progit/progit2-ru)).

Ассистент строит индекс по исходникам книги в AsciiDoc, отвечает на вопросы с опорой только
на найденные фрагменты и ссылками на разделы, измеряет качество поиска и ответов на
собственном eval-датасете и сравнивает конфигурации (чанкинг, поиск, реранкер, промпт).

Подробные требования — в [spec.md](spec.md). План работ ведётся локально (`plan.md` в `.gitignore`).

## Статус

Этап **M6**: подготовлены `Dockerfile`, `.dockerignore` и `compose.yaml` (Streamlit + CLI,
volumes для `artifacts/`, `data/` и `results/`, доступ к Ollama на хосте через
`host.docker.internal`), README дополнен схемой пайплайна, инструкциями для macOS/Windows
и Docker, ограничениями. Проверка «с нуля» (`uv sync --frozen` → `fetch_corpus` →
`index` → `ask` → `eval`) пройдена в чистой временной копии; сборка и запуск контейнера
выполняются пользователем.

Этап **M5** — section-level метрики поиска, LLM-judge, отчёты
`metrics.json`/`predictions.jsonl`/`report.md`, команды `rag eval`/`rag compare`, матрица
8 экспериментов `scripts/run_experiments.py` и ручная проверка judge — реализованы и
покрыты тестами. Эталонный отчёт по 8 конфигам лежит в
[`results/reference/report.md`](results/reference/report.md).

M4 (eval-датасет: 71 вопрос — 55 answerable и 16 unanswerable, генератор
`scripts/generate_questions.py` и валидатор схемы) и M3 (генерация ответов через Ollama,
`rag ask`, Streamlit-демо) готовы ранее.

## Схема пайплайна

```text
progit2-ru (.asc)
      │ ingest: loader + парсер AsciiDoc
      ▼
chunking (fixed / headings / recursive)
      │ эмбеддинги Qwen3-Embedding-0.6B
      ▼
FAISS + BM25 + metadata.jsonl ──► retrieval (dense / sparse / hybrid RRF)
                                        │
                                 Qwen3-Reranker-0.6B (опционально)
                                        ▼
                               Ollama qwen3.5:4b (strict / concise)
                                        ▼
                            ответ + источники [1]…[n] (или отказ)

eval: data/eval/questions.jsonl ──► retrieval-метрики Recall@k / Hit@k / MRR
                               └──► LLM-judge ответов (correctness, faithfulness,
                                    citation_ok, refusal_ok)
                                        │
                                        ▼
                     metrics.json / predictions.jsonl / report.md
```

## Быстрый старт

Требуется Python 3.12 (его установит `uv`) и [uv](https://docs.astral.sh/uv/).
Для генерации ответов также нужен локальный [Ollama](https://ollama.com/download) и
скачанная модель. Команды ниже одинаковы для macOS/Linux (bash/zsh) и Windows
(PowerShell).

```bash
# 1. Зависимости и проверки
uv sync
uv run rag --help
uv run pytest
uv run ruff check .

# 2. Ollama: приложение на macOS/Windows или сервер в терминале
ollama serve            # или запустите приложение Ollama
ollama pull qwen3.5:4b  # если тега нет в реестре — qwen3:4b, см. generation.model в конфиге

# 3. Корпус, индекс и первый вопрос
uv run python scripts/fetch_corpus.py
uv run rag index --config configs/base.yaml
uv run rag ask --config configs/base.yaml --question "Как отменить изменения в файле, не трогая индекс?"
```

Ollama слушает `http://localhost:11434`. Переменная `OLLAMA_BASE_URL` имеет приоритет над
`generation.base_url` из YAML и удобна для Docker (см. `.env.example`):

```bash
# macOS / Linux
export OLLAMA_BASE_URL=http://localhost:11434

# Windows PowerShell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
```

## Локальные модели и конфиг

`configs/base.yaml` переносимый: модели указаны именами Hugging Face, реранкер по умолчанию
выключен. Если модели уже скачаны локально, создайте `configs/local.yaml` (файл в `.gitignore`)
и укажите в нём свои пути:

```yaml
embedding:
  model: E:/models/Qwen3-Embedding-0.6B

retrieval:
  rerank:
    enabled: true
    model: E:/models/Qwen3-Reranker-0.6B
```

Остальные параметры берутся по умолчанию; в командах ниже используйте
`--config configs/local.yaml` вместо `configs/base.yaml` (для экспериментальных конфигов
`scripts/run_experiments.py` сам подхватывает пути моделей из `configs/local.yaml`, не
меняя флаги эксперимента вроде `rerank.enabled`). Скачать модели один раз:

```bash
uv run hf download Qwen/Qwen3-Embedding-0.6B --local-dir E:/models/Qwen3-Embedding-0.6B
uv run hf download Qwen/Qwen3-Reranker-0.6B --local-dir E:/models/Qwen3-Reranker-0.6B
```

## Корпус

```bash
uv run python scripts/fetch_corpus.py
```

Скрипт клонирует (или обновляет `git pull --ff-only`) репозиторий корпуса в
`data/raw/progit2-ru` (каталог в `.gitignore`), проверяет наличие глав `ch01…ch10`,
приложений `A/B/C`, `index.asc` и `progit.asc`, печатает статистику (файлы, размер)
и сохраняет метаданные — коммит, дату и размеры — в `data/corpus_meta.json`.

## Чанкинг

```bash
uv run python scripts/chunk_corpus.py --config configs/base.yaml
```

Скрипт читает конфиг, парсит корпус и режет разделы стратегией из `chunking.strategy`:
`fixed` (окно 400 токенов, overlap 80, по возможности по границам предложений),
`headings` (раздел = чанк, длинные разделы режутся рекурсивно с сохранением `section_id`)
или `recursive` (абзацы → предложения → токены, максимум 400 токенов, overlap 80).
По умолчанию в `data/processed/chunks/sample.jsonl` пишется детерминированная выборка
из 100 чанков (`--limit 0` — все чанки, `--strategy fixed` — другая стратегия).
Каждый чанк содержит `chunk_id`, `section_id`, `text`, `source_file`, `chapter`,
`section`, `subsection`, `anchor`, `chunk_index`, `n_chunks_in_section`.
Размер считается детерминированной оценкой токенов (слово ≈ 4 символа = 1 токен,
пунктуация = 1), чтобы лимит 400 токенов работал без загрузки модели эмбеддингов.

## Эмбеддинги

Модель по умолчанию — `Qwen/Qwen3-Embedding-0.6B` (имя Hugging Face в `configs/base.yaml`;
путь к локальной папке можно задать в `configs/local.yaml`). Модель подключается через
`indexing/embeddings.py` (`Embedder`):
`encode_documents` кодирует документы без префикса, `encode_query` / `encode_queries` —
вопросы с instruct-префиксом Qwen3. Векторы размерности 1024 приводятся к единичной
L2-норме, `max_seq_length=512`, батчи по 32, `device: auto` (cuda → mps → cpu).
Эмбеддинги кэшируются в `artifacts/cache/embeddings.sqlite3` по SHA-256 текста и модели,
поэтому при смене чанкинга совпавшие тексты не пересчитываются.

### Устройство вычислений (CUDA / MPS / CPU)

`device: auto` выбирает первое доступное устройство: `cuda` → `mps` → `cpu`; при
недоступности выбранного вручную устройства ошибка загрузки модели содержит подсказку.

- **macOS (Apple Silicon, в том числе M5):** стандартный `uv sync` ставит PyTorch с MPS;
  `device: auto` автоматически выберет `mps`.
- **NVIDIA (CUDA):** CUDA-сборка PyTorch не входит в lock-файл (на macOS таких колёс нет),
  поэтому её можно доустановить в `.venv` поверх стандартной сборки:
  `uv pip install --reinstall --torch-backend=auto "torch==2.16.0"` (если `auto` не угадал
  backend, укажите явно: `--torch-backend=cu132`). После этого `device: auto` выберет `cuda`,
  но запускать команды нужно с `--no-sync` (`uv run --no-sync rag index --config ...` или
  напрямую `.venv\Scripts\rag.exe` / `.venv/bin/rag`): обычный `uv run` или `uv sync` вернёт
  стандартную сборку из lock-файла.
- **Видеокарты без CUDA / только CPU:** `device: auto` сам переключится на `cpu` (или
  укажите `device: cpu` явно). Индексация и поиск работают на CPU без изменений кода.

## Индексы

```bash
uv run rag index --config configs/local.yaml   # или configs/base.yaml
```

Команда `rag index` строит по корпусу из конфига четыре артефакта в
`artifacts/indexes/<hash>/`:

- `faiss.index` — точный плотный индекс FAISS `IndexFlatIP` по нормализованным векторам
  эмбеддингов (косинусная близость);
- `bm25.pkl` — разреженный BM25-индекс (`rank_bm25.BM25Okapi` с IDF как в Lucene) с простой
  токенизацией русского текста (регистр, `ё → е`, слова из букв/цифр);
- `metadata.jsonl` — чанки в порядке векторов и документов BM25 (поля `Chunk`);
- `manifest.json` — `schema_version`, `key`, параметры конфига, хэш корпуса, модель и
  устройство эмбеддингов, размерность и счётчики.

Ключ кэша `<hash>` зависит от SHA-256 содержимого файлов корпуса, настроек чанкинга
(`strategy`, `size`, `overlap`) и имени модели эмбеддингов. Повторный `rag index` с готовым
индексом печатает «готовый индекс из кэша», не загружает модель и не пересчитывает
эмбеддинги. При изменении корпуса, чанкинга или модели создаётся новый каталог; сохранённые
эмбеддинги совпавших текстов переиспользуются из SQLite-кэша. Повреждённые или неполные
артефакты обнаруживаются при проверке и пересобираются с предупреждением в лог.

## Поиск

Модуль `progit_assistant.retrieval` ищет по загруженному индексу (`indexing.load_index`):

- `DenseRetriever` — top-k по косинусной близости через FAISS и `Embedder.encode_query`;
- `SparseRetriever` — top-k по BM25 (возвращаются только совпадения с оценкой > 0);
- `HybridRetriever` — Reciprocal Rank Fusion (`score = Σ 1 / (rrf_k + rank)`, по умолчанию
  `k=60`) по top-`candidate_k` dense- и sparse-выдачи;
- `Retriever` / `build_retriever(index, cfg)` — режим `retrieval.mode` (`dense` / `sparse` /
  `hybrid`), `top_k` (5), `candidate_k` (20) и `rrf_k` (60). Если включён
  `retrieval.rerank.enabled`, базовый поиск готовит до `candidate_k` кандидатов, а
  `Qwen3Reranker` (`Qwen/Qwen3-Reranker-0.6B`) переранжирует их в top-`top_k`.
  `Retriever.search(query, top_k=...)` позволяет разово запросить глубину больше
  `top_k` (например, top-10 для Recall@10 в eval), не меняя конфиг генерации.

Результат поиска — `SearchResult(chunk_id, score, section_id, source_file, text)` с методом
`to_dict()` в формате spec §5.5. Пустой индекс, отсутствие совпадений или пустая выдача
реранкера возвращают `[]`.

```python
from progit_assistant.config import load_config
from progit_assistant.indexing import Embedder, load_index
from progit_assistant.retrieval import build_retriever

cfg = load_config("configs/local.yaml")  # или configs/base.yaml
index = load_index("artifacts/indexes/<hash>")
embedder = Embedder.from_config(cfg.embedding)
retriever = build_retriever(index, cfg, embedder=embedder)
for hit in retriever.search("Как отменить изменения в файле, не трогая индекс?"):
    print(hit.score, hit.section_id, hit.source_file)
```

Реранкер опционален и загружается лениво при первом поиске; в репозиторий модель не входит.
В переносимом `configs/base.yaml` он выключен (`retrieval.rerank.enabled: false`); включить его
для локальной модели можно в `configs/local.yaml`, как показано выше.
Если `retrieval.rerank.enabled: true`, а модель не найдена или не скачана, выбрасывается
`RerankError` с подсказкой скачать её (`uv run hf download Qwen/Qwen3-Reranker-0.6B --local-dir <папка>`)
и указать путь в `retrieval.rerank.model` либо отключить реранкер — тихого fallback нет.
Для реранкера используется то же устройство, что и `embedding.device` (`auto`: cuda → mps → cpu).

## Генерация ответов (Ollama)

Модуль `progit_assistant.generation` отвечает за вызов локальной LLM и разбор ответа:

- `OllamaClient` (`generation/ollama_client.py`) обращается к Ollama HTTP API:
  `GET /api/tags` (health-check и проверка наличия модели) и `POST /api/chat` с
  `stream: false` и `format: "json"`. Таймауты чтения и ретраи с экспоненциальной
  задержкой отделены от короткого таймаута установки TCP-соединения; ошибки разделены
  на недоступность сервера (`OllamaUnavailableError`), отсутствие модели
  (`OllamaModelNotFoundError`) и некорректный ответ (`OllamaResponseError`).
- Параметры генерации по умолчанию из spec §5.6: модель `qwen3.5:4b`,
  `temperature=0.1`, `top_p=0.9`, `num_ctx=8192`, `seed` из конфига (`42`);
  `temperature`, `model`, `base_url`, `prompt` и `min_score` задаются в секции
  `generation` YAML-конфига.
- `generation/prompts.py` собирает нумерованный контекст `[1]…[n]` с `section_id`,
  `source_file` и текстом фрагмента. Промпт `strict` требует отвечать только по
  контексту, подкреплять утверждения ссылками `[1]`, `[2]` и при отсутствии ответа
  вернуть `found=false` и «В документации нет ответа на этот вопрос.»; промпт `concise` —
  короткая версия для сравнительных экспериментов (`generation.prompt`).
- `generation/answer.py`: `answer_question(question, retriever, client, cfg)` ищет
  фрагменты, при пустой выдаче или лучшем score ниже `generation.min_score` сразу
  возвращает канонический отказ без вызова LLM, иначе отправляет промпт в Ollama и
  парсит JSON `{answer, sources, found}` в `AnswerResult` с источниками
  (`number`, `chunk_id`, `section_id`, `source_file`, `score`, `text`). При невалидном
  JSON срабатывает fallback-парсинг текста и ссылок `[n]` с предупреждением в лог.
  `answer_with_results(question, results, client, cfg)` переиспользует уже найденные
  фрагменты (так eval-харнесс делает один поиск на вопрос). Генерация вызывается с
  `format: "json"` и `think=false`, чтобы Qwen3.5 не тратил время на reasoning.

```python
from progit_assistant.config import load_config
from progit_assistant.generation import OllamaClient, answer_question
from progit_assistant.indexing import load_index_for_config
from progit_assistant.retrieval import build_retriever

cfg = load_config("configs/local.yaml")
index = load_index_for_config(cfg)
retriever = build_retriever(index, cfg)
client = OllamaClient(cfg.generation.base_url)
result = answer_question(
    "Как отменить изменения в файле, не трогая индекс?", retriever, client, cfg
)
print(result.found, result.answer)
for source in result.sources:
    print(source.number, source.section_id, source.source_file)
```

`generation.min_score` по умолчанию `null` (без порога). Порог сравнивается с лучшим
score выдачи ретривера: у RRF и у реранкера разные шкалы, поэтому порог подбирается под
конкретный режим поиска.

## Eval-датасет

`data/eval/questions.jsonl` — 71 вопрос (55 answerable и 16 unanswerable) в формате
spec §5.7: `id`, `question`, `type`, `gold_sections` (ID разделов, а не чанков),
`gold_answer`, `gold_quote`, `notes`. У answerable-вопросов заполнены `gold_sections`,
`gold_answer` и `gold_quote`, у unanswerable — пустые, а в `notes` указано, почему
ответа в книге нет.

Покрытие answerable-вопросов: все 10 глав (ch01 — 5, ch02 — 6, ch03 — 5, ch04 — 6,
ch05 — 4, ch06 — 6, ch07 — 5, ch08 — 4, ch09 — 3, ch10 — 5) и все 3 приложения
(A — 2, B — 2, C — 2).

Как собран датасет:

- `scripts/generate_questions.py` детерминированно сэмплирует подходящие чанки по
  главам и приложениям (`--seed`, квоты; приложения получают по 2 вопроса) и просит
  Ollama (`qwen3.5:4b`, JSON-режим, `think=false`) составить по фрагменту вопрос,
  эталонный ответ и дословную цитату. Скрипт проверяет, что цитата — точная подстрока
  фрагмента, отбрасывает дубликаты и поддерживает `--append`.
- Живой прогон с `--n 72 --seed 42` и затем `--append --n 24 --seed 42` дал 75
  кандидатов (56 + 19).
- Все 75 кандидатов просмотрены вручную; 55 отобранных answerable-вопросов проверены
  (формулировки, `gold_sections`, `gold_quote`, `gold_answer`), у части исправлены
  формулировки и цитаты, 20 кандидатов не вошли в датасет. 16 unanswerable-вопросов
  составлены вручную; для каждого проверено поиском по `data/raw/progit2-ru/**/*.asc`,
  что ключевые понятия в книге не встречаются. Итого: 75 кандидатов сгенерировано LLM,
  55 из них проверено и включено, ещё 16 вопросов добавлено вручную.

Проверка схемы и DoD:

```bash
uv run python -m progit_assistant.evaluation.dataset
uv run pytest tests/test_evaluation_dataset.py
```

Валидатор проверяет JSONL-схему, уникальность `id` и нормализованных вопросов,
диапазоны (всего 60–80, answerable 45–60, unanswerable 15–20), покрытие всех 10 глав
и минимум 2 приложений. Тест дополнительно проверяет, что все unanswerable-вопросы
имеют пустые эталонные поля, а при наличии локального индекса — что каждый
`gold_quote` дословно входит в текст своего раздела.

## Eval-харнесс, judge и эксперименты (M5)

Модуль `progit_assistant.evaluation`:

- `retrieval_metrics.py` — section-level метрики `Recall@k`, `Hit@k` и `MRR` для
  `k = 1, 3, 5, 10`: ранжированный список `section_id` схлопывает повторные чанки одного
  раздела (порядок первого появления сохраняется), поэтому метрики не зависят от
  стратегии чанкинга. Учитываются только answerable-вопросы с непустыми
  `gold_sections`; unanswerable пропускаются (`n_skipped`), отсутствующая выдача или
  пустой эталон дают нули, `k` больше длины выдачи не падает.
- `judge.py` — LLM-judge (`qwen3.5:4b`, как в `eval.judge_model`) с `temperature=0`,
  `format=json`, `think=false`; рубрика: `correctness` 0/1/2 (для unanswerable 2 —
  корректный отказ, 0 — попытка ответить), `faithfulness` 0/1, `citation_ok` 0/1,
  `refusal_ok` 0/1 и краткий `reason`. Ответ разбирается устойчиво (JSON, markdown-блок,
  строки/булевы значения, regex-fallback и одна повторная попытка при неразбираемом
  ответе). Результаты judge кэшируются в SQLite `artifacts/cache/judge.sqlite3` по
  ключу «модель + сообщения + параметры».
- `report.py` — прогон по датасету и артефакты в `results/<run_id>/`:
  `metrics.json` (датасет, конфиг, индекс, retrieval- и answer-блоки, тайминги),
  `predictions.jsonl` (вопрос, эталон, найденные фрагменты и разделы, ответ,
  источники, оценки judge, тайминги) и `report.md` (таблица конфигурации, метрики,
  выводы и 5–10 примеров ошибок). Для сравнения конфигов — сводная таблица, выводы о
  вкладе компонентов, проверка целей spec §7 и примеры ошибок.

### Команды eval и compare

```bash
# один конфиг; --limit N ограничивает число вопросов для быстрой проверки
uv run rag eval --config configs/local.yaml --limit 10

# несколько конфигов подряд + сводный отчёт comparison.md/comparison.json
uv run rag compare --configs configs/experiments/01_fixed_dense.yaml \
    configs/experiments/02_headings_dense.yaml --limit 10
```

`rag eval` пишет `results/<timestamp>-<config>/` (имя можно задать `--run-id`), печатает
краткую сводку и возвращает `0` при успехе, `1` — при ошибке конфига/индекса/данных/
Ollama-ответа, `2` — если Ollama недоступен. `rag compare` запускает каждый конфиг и
дополнительно сохраняет `results/<timestamp>-compare/comparison.md` и `comparison.json`
со всеми метриками и путями прогонов.

### Матрица экспериментов (spec.md §6)

В `configs/experiments/` лежат 8 переносимых YAML-конфигов (модели указаны именами HF;
`rerank.enabled` задан самим экспериментом):

| # | Файл | Чанкинг | Поиск | Реранкер | Промпт |
|---|---|---|---|---|---|
| 1 | `01_fixed_dense.yaml` | fixed | dense | нет | strict |
| 2 | `02_headings_dense.yaml` | headings | dense | нет | strict |
| 3 | `03_recursive_dense.yaml` | recursive | dense | нет | strict |
| 4 | `04_hybrid.yaml` | лучший из 1–3 | hybrid | нет | strict |
| 5 | `05_hybrid_rerank_strict.yaml` | лучший из 1–3 | hybrid | да | strict |
| 6 | `06_hybrid_rerank_concise.yaml` | лучший из 1–3 | hybrid | да | concise |
| 7 | `07_dense_rerank_strict.yaml` | лучший из 1–3 | dense | да | strict |
| 8 | `08_fixed_hybrid.yaml` | fixed | hybrid | нет | strict |

```bash
uv run python scripts/run_experiments.py --limit 5   # быстрый smoke
uv run python scripts/run_experiments.py             # полный прогон 8 конфигов
```

Скрипт строит/берёт из кэша индексы, прогоняет конфиги по порядку, после 1–3 выбирает
лучший чанкинг по `Recall@5` и `MRR` (при равенстве — `Recall@10` и порядок матрицы) и
подставляет его в 4–7. Пути локальных моделей из `configs/local.yaml` применяются только
к `embedding.model`/`embedding.device`/`retrieval.rerank.model` (флаги эксперимента не
переопределяются); можно отключить `--no-local` или указать `--embedding-model`,
`--rerank-model`. Прогоны пишутся в `results/experiments/<конфиг>/`, сводные
`report.md` + `summary.json` — в `results/experiments/` и `results/reference/`
(`--no-reference` отключает копирование). Общий кэш judge переиспользуется между
прогонами.

### Ручная проверка judge (20% ответов)

```bash
# детерминированная выборка ceil(0.2 * N) ответов лучшего прогона (seed 42)
uv run python scripts/check_judge_agreement.py select \
    --predictions results/experiments/05_hybrid_rerank_strict/predictions.jsonl \
    --out results/reference/manual_check.jsonl

# после заполнения поля manual у каждой записи:
uv run python scripts/check_judge_agreement.py score \
    --manual-check results/reference/manual_check.jsonl \
    --out results/reference/judge_agreement.json \
    --report results/reference/report.md \
    --summary results/reference/summary.json
```

`select` сохраняет вопрос, эталон, ответ, источники, top-5 найденного контекста и оценки
judge, оставляя `manual: null`; `score` проверяет диапазоны оценок, считает согласие по
каждому полю, общее согласие и полное совпадение, дописывает раздел в `report.md` и
обновляет `quality_targets.judge_agreement_ge_80pct` в `summary.json`.

### Результаты 8 конфигов

Полный прогон на 71 вопросе (55 answerable + 16 unanswerable) с локальными
`Qwen3-Embedding-0.6B`, `Qwen3-Reranker-0.6B` и `qwen3.5:4b` в Ollama; лучший чанкинг
из 1–3 — `headings`. Сводный отчёт: [`results/reference/report.md`](results/reference/report.md),
машиночитаемые итоги — [`summary.json`](results/reference/summary.json) и
[`metrics.json`](results/reference/metrics.json) лучшего прогона.

| Конфиг | Чанкинг | Поиск | Реранкер | Промпт | Recall@5 | Recall@10 | MRR | Refusal acc | Correctness | Время, с |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 01_fixed_dense | fixed | dense | нет | strict | 0.927 | 0.927 | 0.888 | 1.000 | 1.789 | 192.0 |
| 02_headings_dense | headings | dense | нет | strict | 0.945 | 0.964 | 0.915 | 1.000 | 1.845 | 165.1 |
| 03_recursive_dense | recursive | dense | нет | strict | 0.945 | 0.964 | 0.915 | 1.000 | 1.845 | 85.4 |
| 04_hybrid | headings | hybrid | нет | strict | 0.964 | 0.982 | 0.916 | 1.000 | 1.845 | 169.0 |
| 05_hybrid_rerank_strict | headings | hybrid | да | strict | 0.982 | 0.982 | 0.952 | 1.000 | 1.901 | 239.4 |
| 06_hybrid_rerank_concise | headings | hybrid | да | concise | 0.982 | 0.982 | 0.952 | 1.000 | 1.930 | 204.7 |
| 07_dense_rerank_strict | headings | dense | да | strict | 0.982 | 0.982 | 0.937 | 1.000 | 1.873 | 247.6 |
| 08_fixed_hybrid | fixed | hybrid | нет | strict | 0.945 | 0.945 | 0.886 | 1.000 | 1.746 | 170.4 |

Лучший конфиг по Recall@5/MRR/correctness — **`06_hybrid_rerank_concise`**: Recall@5 = 0.982,
MRR = 0.952, refusal accuracy = 1.000, correctness = 1.930. Относительно лучшего dense-бейзлайна
`02_headings_dense` (Recall@5 = 0.945) прирост Recall@5 составил **+3.8%**; относительно
`01_fixed_dense` (0.927) — **+5.9%**. Цель spec §7 «≥ +10%» на этом датасете не достигнута:
всего 55 answerable-вопросов, а dense-бейзлайн уже близок к потолку (максимально возможный
прирост к 0.945 — +5.8%). Гибридный поиск и реранкер дали абсолютный прирост Recall@5
+0.055 (3 вопроса из 55) и MRR +0.037 к лучшему dense-бейзлайну (к `01_fixed_dense` —
MRR +0.064).

Ручная проверка judge: детерминированная выборка 15 из 71 ответов (21.1%, `seed=42`)
лучшего конфига, заполненные оценки — в [`manual_check.jsonl`](results/reference/manual_check.jsonl),
расчёт — в [`judge_agreement.json`](results/reference/judge_agreement.json). Общее согласие
по 4 полям — **96.7%** (цель ≥ 80% достигнута), полное совпадение всех полей — 86.7%;
correctness 93.3%, faithfulness 100%, citation_ok 93.3%, refusal_ok 100%. Расхождения:
судья снизил correctness для q006 из-за отсутствия слова «обычно» (оба способа названы),
и поставил citation_ok=1 для q038, хотя в ответе нет ссылки `[n]`.

## CLI

```bash
uv run rag index --config configs/local.yaml
uv run rag ask --config configs/local.yaml --question "Как отменить изменения в файле, не трогая индекс?"
uv run rag eval --config configs/local.yaml --limit 10
uv run rag compare --configs configs/experiments/01_fixed_dense.yaml configs/experiments/02_headings_dense.yaml --limit 10
```

`rag ask` печатает в stdout ответ и пронумерованные источники (раздел, файл, score и
фрагмент текста); логи уходят в stderr. Коды возврата: `0` — успех (включая корректный
отказ `found=false`), `1` — ошибка конфигурации, корпуса/индекса, модели или eval, `2` —
Ollama недоступен. Если индекс ещё не собран, команда подскажет выполнить `rag index`.

## Streamlit-демо

```bash
uv run streamlit run app/streamlit_app.py
```

- В боковой панели выбираются конфиг из `configs/*.yaml` (по умолчанию `local.yaml`,
  иначе `base.yaml`) и готовый индекс из `artifacts/indexes/*` (предпочитается индекс,
  совпадающий с конфигом по чанкингу и модели эмбеддингов).
- Поле вопроса → ответ, статус `found` и список процитированных источников с разделами,
  файлами, score и подсветкой слов вопроса в тексте фрагмента.
- При запуске проверяется доступность Ollama и наличие модели; без Ollama страница не
  падает, а показывает предупреждение с командами `ollama serve` / `ollama pull`.
- Панель «Последний eval-прогон» показывает самый свежий `results/<run>/metrics.json`
  (запуски `rag eval`/`rag compare` и `results/reference/metrics.json` при наличии).
- Тяжёлые модели эмбеддингов и реранкера загружаются один раз при первом вопросе и
  кэшируются в рамках процесса Streamlit.

## Docker

`Dockerfile` собирает образ Python 3.12 с `uv sync --frozen --no-dev` (CLI `rag` и
Streamlit). Ollama остаётся на хосте: контейнер обращается к нему по
`http://host.docker.internal:11434` (для Linux в `compose.yaml` добавлен
`extra_hosts: host.docker.internal:host-gateway`). Внутри образа есть `git`, поэтому корпус
можно скачать прямо из контейнера; модели эмбеддингов и реранкера при первом использовании
скачиваются в `HF_HOME=/app/artifacts/huggingface` (persist через volume `./artifacts`).

```bash
# Ollama и модель должны быть готовы на хосте
ollama serve
ollama pull qwen3.5:4b

# Сборка образа
docker compose build

# Корпус и индекс (данные и артефакты сохраняются в ./data и ./artifacts)
docker compose run --rm app python scripts/fetch_corpus.py
docker compose run --rm app rag index --config configs/base.yaml

# Streamlit на http://localhost:8501
docker compose up
```

CLI внутри контейнера:

```bash
docker compose run --rm app rag ask --config configs/base.yaml --question "Что такое ветка в Git?"
docker compose run --rm app rag eval --config configs/experiments/06_hybrid_rerank_concise.yaml --limit 10
```

- Volume `./data:/app/data` хранит корпус, eval-датасет и чанки; `./artifacts:/app/artifacts` —
  индексы, SQLite-кэши и HF-модели; `./results:/app/results` — отчёты eval-прогонов.
- `configs/` встроен в образ (не монтируется), чтобы локальный `configs/local.yaml` с путями
  вида `E:/models/...` не попал в контейнер. Для своих переносимых конфигов положите их в
  `configs/` и пересоберите образ.
- Адрес Ollama можно переопределить переменной `PROGIT_DOCKER_OLLAMA_BASE_URL` (например,
  в `.env` рядом с `compose.yaml`). Порт Streamlit — `8501`.
- Первый `rag index` в контейнере скачает `Qwen/Qwen3-Embedding-0.6B` (~1.2 ГБ) в
  `./artifacts/huggingface`; реранкер скачивается только для конфигов с
  `retrieval.rerank.enabled: true`. На CPU индексация идёт дольше, чем на CUDA/MPS.

## Структура проекта

```
Dockerfile          образ приложения (Python 3.12, uv sync --frozen --no-dev, CLI + Streamlit)
compose.yaml        сервис app: Streamlit :8501, volumes artifacts/data/results, Ollama на хосте
.dockerignore       исключает .venv, кэши, артефакты, тесты и локальные конфиги из контекста сборки
app/
  streamlit_app.py  Streamlit-демо: выбор конфига/индекса, вопрос, ответ, источники
configs/            base.yaml (переносимый конфиг); local.yaml — локальные пути (в .gitignore)
configs/experiments/  8 YAML-конфигов матрицы экспериментов spec.md §6
data/               корпус, чанки, eval-датасет; data/raw/ и corpus_meta.json не коммитятся
data/eval/questions.jsonl  eval-датасет: 71 вопрос (55 answerable + 16 unanswerable)
data/processed/chunks/sample.jsonl  детерминированная выборка 100 чанков (в репозитории)
artifacts/          построенные индексы и кэш эмбеддингов/judge (не коммитятся)
results/            отчёты eval-прогонов (не коммитятся, кроме results/reference/)
results/reference/  эталонный report.md, summary.json, ручная проверка judge
scripts/            fetch_corpus.py, chunk_corpus.py, generate_questions.py, run_experiments.py, check_judge_agreement.py
src/progit_assistant/
  config.py         загрузка и валидация YAML-конфигов
  ingest/           загрузка корпуса и парсер AsciiDoc
  chunking/         стратегии чанкинга fixed, headings, recursive
  indexing/         эмбеддинги Qwen3 (embeddings.py), FAISS (faiss_index.py), BM25 (bm25_index.py), хранилище (store.py)
  retrieval/        dense, sparse, hybrid (RRF), rerank (Qwen3-Reranker), пайплайн Retriever
  generation/       Ollama-клиент, промпты strict/concise, оркестрация и парсинг ответа
  evaluation/       dataset.py, retrieval_metrics.py, judge.py, report.py (M4–M5)
  cli.py            команды `rag index|ask|eval|compare`
tests/              pytest-тесты, включая Streamlit AppTest, eval-датасет, метрики, judge, отчёты и скрипты M5
```

## Ограничения

- Корпус — только русский перевод Pro Git (`progit2-ru`); другие корпуса и форматы
  (PDF/HTML) в v1 не поддерживаются.
- Оценка качества ограничена eval-датасетом из 71 вопроса (55 answerable + 16 unanswerable):
  dense-бейзлайн уже даёт Recall@5 = 0.945, поэтому цель «≥ +10%» математически недостижима
  (потолок +5.8%); фактический прирост лучшего конфига — +3.8% к лучшему dense-бейзлайну и
  +5.9% к `01_fixed_dense`.
- LLM-judge оценивает ответы той же модели (`qwen3.5:4b`), возможен self-preference;
  поэтому проведена ручная проверка 20% выборки (согласие 96.7% по 4 полям).
- Генерация и judge требуют запущенной Ollama с моделью `qwen3.5:4b`; при её отсутствии
  команды возвращают понятную ошибку (код 2 для Ollama), Streamlit показывает предупреждение.
- Эмбеддинги и реранкер по умолчанию работают на CPU, если CUDA/MPS недоступны; на CPU
  индексация и eval заметно медленнее. GPU-сборка PyTorch при необходимости ставится
  отдельно (см. раздел «Устройство вычислений»).
- Docker-образ собирается с зависимостями из `uv.lock`; при первом запуске модели
  скачиваются в `artifacts/huggingface`, поэтому нужен доступ в интернет и свободное место.
  Сам контейнер не содержит Ollama и не запускает её.
- В v1 нет авторизации, многопользовательского режима, истории чатов и стриминга ответов.

## Лицензия корпуса и атрибуция

Текст книги Pro Git распространяется по лицензии
[Creative Commons Attribution-NonCommercial-ShareAlike 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Авторы оригинала — Scott Chacon и Ben Straub; русский перевод — участники проекта
[progit2-ru](https://github.com/progit/progit2-ru). Корпус в репозиторий не коммитится,
а скачивается скриптом `scripts/fetch_corpus.py` и используется только в некоммерческих
исследовательских целях.
