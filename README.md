# ProGit Assistant

CLI-инструмент и исследовательский стенд для поиска ответов по русскому переводу книги
[Pro Git](https://git-scm.com/book/ru/v2) (репозиторий корпуса: [progit/progit2-ru](https://github.com/progit/progit2-ru)).

Ассистент строит индекс по исходникам книги в AsciiDoc, отвечает на вопросы с опорой только
на найденные фрагменты и ссылками на разделы, измеряет качество поиска и ответов на
собственном eval-датасете и сравнивает конфигурации (чанкинг, поиск, реранкер, промпт).

Подробные требования — в [spec.md](spec.md). План работ ведётся локально (`plan.md` в `.gitignore`).

## Статус

Этап **M4** — eval-датасет (71 вопрос: 55 answerable и 16 unanswerable), генератор
кандидатов `scripts/generate_questions.py` и валидатор схемы — реализованы и покрыты
тестами. M3 (генерация ответов через Ollama, `rag ask`, Streamlit-демо) закоммичен.
Следующий этап — M5: метрики, judge и эксперименты. Из CLI доступны `rag index` и
`rag ask`; `eval` и `compare` — заглушки с понятным сообщением до этапа M5.

## Быстрый старт

```bash
uv sync
uv run rag --help
uv run pytest
uv run ruff check .
```

Требуется Python 3.12 (его установит `uv`) и [uv](https://docs.astral.sh/uv/).
Для генерации ответов также нужен локальный [Ollama](https://ollama.com/download) и
скачанная модель:

```bash
ollama serve            # или запустите приложение Ollama
ollama pull qwen3.5:4b  # если тега нет в реестре — qwen3:4b, см. generation.model в конфиге
```

Ollama слушает `http://localhost:11434`; другой адрес можно указать в
`generation.base_url` или переменной `OLLAMA_BASE_URL` (см. `.env.example`).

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
`--config configs/local.yaml` вместо `configs/base.yaml`. Скачать модели один раз:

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

## CLI

```bash
uv run rag index --config configs/local.yaml
uv run rag ask --config configs/local.yaml --question "Как отменить изменения в файле, не трогая индекс?"
```

`rag ask` печатает в stdout ответ и пронумерованные источники (раздел, файл, score и
фрагмент текста); логи уходят в stderr. Коды возврата: `0` — успех (включая корректный
отказ `found=false`), `1` — ошибка конфигурации, корпуса/индекса или модели, `2` — Ollama
недоступен. Если индекс ещё не собран, команда подскажет выполнить `rag index`.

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
- Панель «Последний eval-прогон» показывает `results/<run>/metrics.json`, когда отчёты
  появятся (этап M5).
- Тяжёлые модели эмбеддингов и реранкера загружаются один раз при первом вопросе и
  кэшируются в рамках процесса Streamlit.

## Структура проекта

```
app/
  streamlit_app.py  Streamlit-демо: выбор конфига/индекса, вопрос, ответ, источники
configs/            base.yaml (переносимый конфиг); local.yaml — локальные пути (в .gitignore)
data/               корпус, чанки, eval-датасет; data/raw/ и corpus_meta.json не коммитятся
data/eval/questions.jsonl  eval-датасет: 71 вопрос (55 answerable + 16 unanswerable)
data/processed/chunks/sample.jsonl  детерминированная выборка 100 чанков (в репозитории)
artifacts/          построенные индексы и кэш эмбеддингов (не коммитятся)
results/            отчёты eval-прогонов (не коммитятся, кроме эталонных)
scripts/            fetch_corpus.py, chunk_corpus.py, generate_questions.py
src/progit_assistant/
  config.py         загрузка и валидация YAML-конфигов
  ingest/           загрузка корпуса и парсер AsciiDoc
  chunking/         стратегии чанкинга fixed, headings, recursive
  indexing/         эмбеддинги Qwen3 (embeddings.py), FAISS (faiss_index.py), BM25 (bm25_index.py), хранилище (store.py)
  retrieval/        dense, sparse, hybrid (RRF), rerank (Qwen3-Reranker), пайплайн Retriever
  generation/       Ollama-клиент, промпты strict/concise, оркестрация и парсинг ответа
  evaluation/       схема и валидатор eval-датасета (dataset.py)
  cli.py            команды `rag index|ask|eval|compare` (index и ask; eval/compare — заглушки)
tests/              pytest-тесты, включая Streamlit AppTest и проверки eval-датасета
```

## Лицензия корпуса и атрибуция

Текст книги Pro Git распространяется по лицензии
[Creative Commons Attribution-NonCommercial-ShareAlike 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Авторы оригинала — Scott Chacon и Ben Straub; русский перевод — участники проекта
[progit2-ru](https://github.com/progit/progit2-ru). Корпус в репозиторий не коммитится,
а скачивается скриптом `scripts/fetch_corpus.py` и используется только в некоммерческих
исследовательских целях.
