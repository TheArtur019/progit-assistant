# ProGit Assistant — спецификация

**Статус:** черновик v0.1
**Дата:** 22.12.2026
**Автор:** Артур Таланян

## 1. Цель

CLI-инструмент и исследовательский стенд для поиска ответов по русскому переводу книги Pro Git:

1. строит индекс по корпусу (AsciiDoc из `progit2-ru`);
2. отвечает на вопросы на русском с опорой только на найденные фрагменты и ссылками на разделы;
3. автоматически измеряет качество поиска и ответов на собственном eval-датасете;
4. сравнивает конфигурации (чанкинг, поиск, реранкер, промпт) и выдаёт отчёт с метриками.

Ядро проекта не должно быть завязано на Pro Git: корпус подключается адаптером, чтобы позже можно было прогнать тот же пайплайн на другой документации.

## 2. Зафиксированные решения

| Решение | Значение |
|---|---|
| Корпус | `github.com/progit/progit2-ru`, исходники `.asc` (AsciiDoc), лицензия CC BY-NC-SA 3.0 |
| LLM | Ollama, локально, `qwen3.5:4b` (Q4_K_M), температура 0.1, `num_ctx` 8192 |
| Эмбеддинги | `Qwen/Qwen3-Embedding-0.6B` через `sentence-transformers` |
| Реранкер | `Qwen/Qwen3-Reranker-0.6B` (опциональный этап, отдельные конфиги) |
| Векторный поиск | FAISS `IndexFlatIP`, нормализованные векторы (косинус) |
| Лексический поиск | BM25 (`rank_bm25`), гибрид через RRF |
| Интерфейс | CLI (`index` / `ask` / `eval` / `compare`) + Streamlit-демо |
| Eval | полуавтоматическая генерация вопросов LLM + ручная валидация и разметка разделов |
| Тулчейн | Python 3.12, `uv`, `pytest`, `ruff`, `git init` |
| Железо | Apple M5 16+ ГБ; Ryzen 5 7500F + RTX 5060 8 ГБ + 32 ГБ RAM (Windows) |

## 3. Пользовательские сценарии

1. **Индексация:** `uv run rag index --config configs/heading_hybrid.yaml` — скачивает/читает корпус, режет на чанки, считает эмбеддинги, сохраняет FAISS + BM25 + метаданные.
2. **Вопрос:** `uv run rag ask --config ... --question "Как отменить уже отправленный коммит?"` — ответ с цитатами и списком источников.
3. **Оценка:** `uv run rag eval --config ...` — прогон датасета вопросов, метрики, отчёт в `results/`.
4. **Сравнение:** `uv run rag compare --configs configs/*.yaml` — сводная таблица по всем конфигурациям.
5. **Демо:** `uv run streamlit run app/streamlit_app.py` — вопрос, ответ, найденные чанки с подсветкой источника.
6. **Пополнение eval-датасета:** `uv run python scripts/generate_questions.py --n 40` — LLM предлагает вопросы по случайным чанкам, человек проверяет и размечает.

## 4. Архитектура и структура репозитория

```
ProGit_Assistant/
├── pyproject.toml
├── uv.lock
├── README.md
├── spec.md
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── configs/
│   ├── base.yaml
│   ├── chunk_fixed_dense.yaml
│   ├── chunk_heading_dense.yaml
│   ├── chunk_recursive_dense.yaml
│   ├── heading_hybrid.yaml
│   ├── heading_hybrid_rerank.yaml
│   └── heading_hybrid_rerank_concise.yaml
├── data/
│   ├── raw/progit2-ru/          # клонируется скриптом, в git не коммитится
│   ├── processed/chunks/        # чанки в JSONL
│   └── eval/questions.jsonl     # eval-датасет (версионируется)
├── artifacts/indexes/<hash>/    # FAISS + BM25 + metadata, в git не коммитится
├── results/<run_id>/            # metrics.json, report.md, predictions.jsonl
├── scripts/
│   ├── fetch_corpus.py
│   ├── generate_questions.py
│   └── run_experiments.py
├── src/progit_assistant/
│   ├── config.py
│   ├── ingest/
│   │   ├── loader.py            # обход файлов, типы, метаданные
│   │   └── asciidoc.py          # парсер .asc: заголовки, include, разметка
│   ├── chunking/
│   │   ├── base.py
│   │   ├── fixed.py
│   │   ├── headings.py
│   │   └── recursive.py
│   ├── indexing/
│   │   ├── embeddings.py
│   │   ├── faiss_index.py
│   │   ├── bm25_index.py
│   │   └── store.py
│   ├── retrieval/
│   │   ├── dense.py
│   │   ├── sparse.py
│   │   ├── hybrid.py
│   │   └── rerank.py
│   ├── generation/
│   │   ├── ollama_client.py
│   │   ├── prompts.py
│   │   └── answer.py
│   ├── evaluation/
│   │   ├── dataset.py
│   │   ├── retrieval_metrics.py
│   │   ├── judge.py
│   │   └── report.py
│   └── cli.py
├── app/streamlit_app.py
└── tests/
    ├── test_asciidoc.py
    ├── test_chunking.py
    ├── test_embeddings.py
    ├── test_retrieval.py
    ├── test_metrics.py
    ├── test_prompts.py
    └── test_config.py
```

## 5. Функциональные требования

### 5.1. Корпус

- Скрипт `fetch_corpus.py` клонирует `progit2-ru` в `data/raw/progit2-ru` (или использует уже скачанный).
- Ожидаемые файлы: `ch01`…`ch10`, приложения `A`, `B`, `C`, `index.asc`, `progit.asc`.
- В git коммитится только скрипт и метаданные, сам корпус — нет (размер и лицензия).
- В README — атрибуция Pro Git (CC BY-NC-SA 3.0) и ссылка на оригинал.

### 5.2. Парсинг AsciiDoc

- Разбор заголовков `=`, `==`, `===`, `====` с якорями `[[...]]`; построение пути `глава → раздел → подраздел`.
- Раскрытие `include::` (если используется в книге), игнор атрибутов `:...:`.
- Удаление инлайн-разметки (`*bold*`, `_italic_`, `` `code` ``, ссылки `<<...>>`), сохранение текста код-блоков (`[source,...]` + `----`).
- Таблицы (`|===`) преобразуются в плоский текст, строки сохраняются.
- Каждому фрагменту — стабильный `section_id` (например, `ch02-git-basics-chapter#отмена-изменений`).
- Валидация: парсер должен отработать все файлы корпуса без потерь заголовков; тест на эталонном фрагменте.

### 5.3. Чанкинг (3 стратегии)

| Стратегия | Поведение |
|---|---|
| `fixed` | окно 400 токенов, overlap 80, границы по предложениям, если возможно |
| `headings` | один чанк = один раздел; слишком длинные разделы режутся рекурсивно с сохранением `section_id` |
| `recursive` | заголовки → абзацы → предложения, максимум 400 токенов, overlap 80 |

Требования к чанку: непустой текст, длина ≤ лимита, `chunk_id` = хэш(`section_id` + индекс), метаданные: `source_file`, `chapter`, `section`, `subsection`, `anchor`, `chunk_index`, `n_chunks_in_section`.

### 5.4. Эмбеддинги и индексы

- Модель `Qwen/Qwen3-Embedding-0.6B`, `normalize_embeddings=True`, `max_seq_length=512`.
- Запросы кодируются с instruct-префиксом Qwen3 (задача: «поиск фрагментов книги Pro Git, отвечающих на вопрос»), документы — без префикса.
- Батчи 32, устройство: `mps` на Mac, `cuda` на RTX 5060, иначе `cpu` (автоопределение + override в конфиге).
- FAISS `IndexFlatIP` + `metadata.jsonl`; BM25-индекс сериализуется рядом.
- Кэш: ключ = хэш корпуса + конфиг чанкинга + имя модели; повторный `index` не пересчитывает готовое.
- Артефакты: `artifacts/indexes/<hash>/{faiss.index, bm25.pkl, metadata.jsonl, manifest.json}`.

### 5.5. Поиск

- Режимы: `dense`, `sparse`, `hybrid`.
- `dense`: top-k по косинусу; `sparse`: top-k BM25.
- `hybrid`: Reciprocal Rank Fusion (k=60) по результатам dense и sparse.
- Реранкер (опция): `Qwen/Qwen3-Reranker-0.6B` переранжирует top-20 → top-5; при недоступности модели — понятная ошибка, не тихий fallback.
- Параметры `top_k` (по умолчанию 5) и `candidate_k` (20) — в конфиге.
- Возврат: список `{chunk_id, score, section_id, source_file, text}`.

### 5.6. Генерация ответа

- Ollama HTTP API (`/api/chat`), модель `qwen3.5:4b`, `temperature=0.1`, `top_p=0.9`, `num_ctx=8192`, `seed=42`.
- Промпт (strict): отвечать только по контексту; ссылаться на источники в формате `[1]`, `[2]`; если ответа нет — вернуть `found=false` и «В документации нет ответа на этот вопрос».
- Второй промпт (concise) — для сравнения в экспериментах.
- Ответ парсится в структуру `{answer, sources: [...], found: bool}`; при невалидном JSON — fallback-парсинг и запись в лог.
- Контекст собирается из top-k чанков с нумерацией и указанием раздела.
- Если лучший retrieval-score ниже порога (конфигурируемый), допускается досрочный отказ без вызова LLM.

### 5.7. Eval-харнесс

**Датасет** `data/eval/questions.jsonl`, 60–80 записей:

```json
{
  "id": "q001",
  "question": "Как отменить изменения в файле, не трогая индекс?",
  "type": "answerable",
  "gold_sections": ["ch02-git-basics-chapter#отмена-изменений"],
  "gold_answer": "Использовать git restore <file> ...",
  "gold_quote": "git restore ...",
  "notes": ""
}
```

- Разметка на уровне **разделов**, а не чанков: метрики не зависят от стратегии чанкинга.
- 45–60 answerable + 15–20 unanswerable (вопросов, ответа на которые в книге нет).
- Покрытие: все 10 глав + минимум 2 приложения.
- Полуавтомат: LLM генерирует кандидатов по чанкам, человек проверяет формулировку, тип и `gold_sections`; в README — сколько сгенерировано и сколько проверено вручную.

**Retrieval-метрики** (на уровне разделов):
- Recall@k, Hit@k, MRR для k = 1, 3, 5, 10.
- Чанк считается релевантным, если его `section_id` входит в `gold_sections`.

**Метрики ответа** (LLM-as-judge, та же модель, temperature=0):
- correctness: 0 — неверно, 1 — частично, 2 — верно (сверка с `gold_answer` и `gold_quote`);
- faithfulness: 0/1 — все ли утверждения подтверждаются найденным контекстом;
- citation_ok: 0/1 — ссылки указывают на реально использованные и релевантные источники;
- refusal_ok: для unanswerable — 1, если `found=false`; для answerable — 1, если ответ дан.
- 20% ответов проверяются вручную; в отчёте — согласие judge с человеком (цель ≥ 80%).

**Отчёт** `results/<run_id>/`:
- `metrics.json` — сырые метрики по конфигу;
- `predictions.jsonl` — вопрос, ответ, источники, оценки judge;
- `report.md` — таблица конфигураций, выводы, примеры ошибок.

### 5.8. CLI

| Команда | Назначение |
|---|---|
| `rag index --config PATH` | построить/обновить индекс |
| `rag ask --config PATH --question TEXT` | один вопрос, ответ + источники |
| `rag eval --config PATH [--limit N]` | прогон eval-датасета |
| `rag compare --configs PATH...` | сводная таблица по конфигам |

- Коды возврата: 0 — успех, 1 — ошибка конфигурации/данных, 2 — недоступен Ollama.
- Логирование в stderr, результаты — в stdout/файлы.

### 5.9. Streamlit-демо

- Выбор конфига/индекса из `artifacts/indexes`.
- Поле вопроса → ответ, `found`, список источников с разделами и подсветкой фрагмента.
- Опционально: панель с метриками последнего eval-прогона.
- Запуск без Ollama не падает: показывает предупреждение.

### 5.10. Конфигурация

Пример `configs/base.yaml`:

```yaml
seed: 42
corpus:
  path: data/raw/progit2-ru
  include: ["*.asc"]
chunking:
  strategy: headings      # fixed | headings | recursive
  size: 400
  overlap: 80
embedding:
  model: Qwen/Qwen3-Embedding-0.6B
  device: auto
  batch_size: 32
retrieval:
  mode: hybrid            # dense | sparse | hybrid
  top_k: 5
  candidate_k: 20
  rrf_k: 60
  rerank:
    enabled: false
    model: Qwen/Qwen3-Reranker-0.6B
generation:
  provider: ollama
  model: qwen3.5:4b
  base_url: http://localhost:11434
  temperature: 0.1
  prompt: strict          # strict | concise
eval:
  dataset: data/eval/questions.jsonl
  judge_model: qwen3.5:4b
  k_values: [1, 3, 5, 10]
```

- Все параметры прогона попадают в `manifest.json` и в отчёт.
- Секреты не нужны (Ollama локальный), но `.env.example` фиксирует `OLLAMA_BASE_URL`.

## 6. Экспериментальная матрица (минимум 8 конфигов)

| # | Чанкинг | Поиск | Реранкер | Промпт |
|---|---|---|---|---|
| 1 | fixed | dense | — | strict |
| 2 | headings | dense | — | strict |
| 3 | recursive | dense | — | strict |
| 4 | лучший из 1–3 | hybrid | — | strict |
| 5 | лучший | hybrid | Qwen3-Reranker | strict |
| 6 | лучший | hybrid | Qwen3-Reranker | concise |
| 7 | лучший | dense | Qwen3-Reranker | strict |
| 8 | fixed | hybrid | — | strict |

Цель экспериментов — не «лучшее число», а объяснимое сравнение: какой вклад даёт каждый компонент.

## 7. Метрики и критерии качества

- Основная метрика: **Recall@5** и **MRR** на уровне разделов.
- Целевой результат: лучший конфиг улучшает Recall@5 относительно dense-бейзлайна минимум на 10% (относительно).
- Refusal accuracy на unanswerable ≥ 80%.
- Согласие LLM-judge с ручной проверкой ≥ 80% на выборке 20%.
- Время: индексация ≤ 10 мин, eval 60 вопросов ≤ 20 мин на целевом железе.

## 8. Нефункциональные требования

- Python 3.12, `uv` для зависимостей, `pyproject.toml` + `uv.lock`.
- Типизация (аннотации в публичных функциях), `ruff` без ошибок, `pytest` зелёный.
- Детерминизм: фиксированные seed, стабильные `chunk_id`, воспроизводимые отчёты.
- Никаких сетевых вызовов, кроме Ollama и скачивания моделей/корпуса.
- Понятные ошибки: отсутствует корпус, модель, Ollama, индекс — сообщение с командой-подсказкой.
- Время холодного старта Streamlit ≤ 10 с после загрузки индекса.

## 9. Тестирование

- `test_asciidoc.py`: заголовки, якоря, код-блоки, include, таблицы.
- `test_chunking.py`: лимиты размера, overlap, сохранение `section_id`, отсутствие пустых чанков.
- `test_retrieval.py`: dense/sparse/hybrid на игрушечном корпусе, RRF, маскирование.
- `test_metrics.py`: Recall@k, MRR, Hit@k на известных ранжированиях; edge cases (нет позитивов, k > выдачи).
- `test_prompts.py`: сборка контекста, нумерация источников, парсинг ответа.
- `test_config.py`: валидация YAML, неизвестные поля, дефолты.
- Интеграционный smoke-тест: индекс на 3 документах + `ask` с замоканным Ollama.
- Минимум 25 тестов.

## 10. Docker и запуск

- `Dockerfile`: приложение (CLI + Streamlit), Python 3.12, `uv sync --frozen`.
- Ollama запускается **на хосте** (модели тяжёлые), контейнер обращается к `http://host.docker.internal:11434`.
- `compose.yaml`: сервис `app` (Streamlit, порт 8501), volume для `artifacts/` и `data/`.
- README: запуск локально (`uv sync`, `ollama pull qwen3.5:4b`) и через Docker.

## 11. Этапы работ

| Этап | Содержание | Оценка |
|---|---|---|
| M0 | `git init`, `uv init`, скелет пакета, конфиг, CI-минимум (ruff+pytest) | 0.5 дня |
| M1 | загрузка корпуса, парсер AsciiDoc, 3 чанкера + тесты | 1–1.5 дня |
| M2 | эмбеддинги Qwen, FAISS, BM25, гибрид, кэш индексов + тесты | 1–1.5 дня |
| M3 | Ollama-клиент, промпты, `ask`, Streamlit-демо | 1 день |
| M4 | генерация и ручная валидация 60–80 вопросов | 1–1.5 дня |
| M5 | eval-метрики, judge, 8 конфигов, отчёт | 1.5 дня |
| M6 | Docker, README с таблицей результатов, полировка | 1 день |

Итого: ~7–8 рабочих дней или 2–3 недели вечерами.

## 12. Критерии готовности

- [ ] Корпус скачивается одной командой, парсер отрабатывает все файлы.
- [ ] Три стратегии чанкинга реализованы и покрыты тестами.
- [ ] Индекс строится и кэшируется; dense/sparse/hybrid работают.
- [ ] `ask` даёт ответ с цитатами; при отсутствии ответа — корректный отказ.
- [ ] Eval-датасет 60–80 вопросов, размечен вручную/полуавтоматом.
- [ ] Прогнаны 8 конфигов, есть `report.md` с таблицей и выводами.
- [ ] Streamlit-демо работает на итоговом индексе.
- [ ] `pytest` и `ruff` зелёные, `docker build` проходит.
- [ ] README позволяет повторить результаты по шагам.

## 13. Вне рамок

- Авторизация, многопользовательский режим, история чатов, стриминг.
- Fine-tuning моделей, обучение своих эмбеддингов.
- Поддержка других корпусов в первой версии (архитектурно заложена, но не проверяется).
- Мобильный/сложный фронтенд, Kubernetes, очереди, мониторинг в проде.

## 14. Риски и допущения

| Риск | Митигация |
|---|---|
| Тег `qwen3.5:4b` может отличаться в реестре Ollama | Проверить `ollama pull`; fallback `qwen3:4b` или `qwen2.5:7b-instruct`, зафиксировать в README |
| Парсинг AsciiDoc сложнее ожидаемого | Начать с простого парсера, при необходимости — предконвертация `asciidoctor -b html5` (dev-зависимость) |
| Qwen3-Embedding требует instruct-префикс для запросов | Реализовать отдельно `encode_query` / `encode_documents`, проверить абляцией |
| Судья оценивает собственные ответы (self-preference) | Рубрика, temperature=0, ручная проверка 20%, отчёт о согласии |
| Разная скорость на M5 и RTX 5060 | `device` в конфиге, замеры времени в отчёте |
| Лицензия корпуса CC BY-NC-SA 3.0 | Атрибуция в README, корпус не коммитится, использование некоммерческое |
| Ручная разметка затягивается | Полуавтомат, старт с 40 вопросов, расширение до 80 |

## 15. Открытые вопросы

1. Точный тег модели Ollama (`qwen3.5:4b` или иной) — проверить при M0.
2. Нужен ли второй корпус для демонстрации переносимости в этой версии (сейчас — вне рамок).
3. Публиковать репозиторий на GitHub сразу или после M5.
