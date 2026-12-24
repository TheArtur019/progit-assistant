# Сравнение 8 конфигураций ProGit Assistant (spec.md §6)

## Сводная таблица

| Конфиг | Чанкинг | Поиск | Реранкер | Промпт | Recall@5 | Recall@10 | MRR | Hit@5 | Refusal acc | Correctness | Faithfulness | Citation OK | Время, с |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_fixed_dense | fixed | dense | нет | strict | 0.927 | 0.927 | 0.888 | 0.927 | 1.000 | 1.789 | 0.958 | 0.915 | 192.0 |
| 02_headings_dense | headings | dense | нет | strict | 0.945 | 0.964 | 0.915 | 0.945 | 1.000 | 1.845 | 0.972 | 0.887 | 165.1 |
| 03_recursive_dense | recursive | dense | нет | strict | 0.945 | 0.964 | 0.915 | 0.945 | 1.000 | 1.845 | 0.972 | 0.887 | 85.4 |
| 04_hybrid | headings | hybrid | нет | strict | 0.964 | 0.982 | 0.916 | 0.964 | 1.000 | 1.845 | 0.944 | 0.873 | 169.0 |
| 05_hybrid_rerank_strict | headings | hybrid | да | strict | 0.982 | 0.982 | 0.952 | 0.982 | 1.000 | 1.901 | 0.986 | 0.958 | 239.4 |
| 06_hybrid_rerank_concise | headings | hybrid | да | concise | 0.982 | 0.982 | 0.952 | 0.982 | 1.000 | 1.930 | 1.000 | 0.986 | 204.7 |
| 07_dense_rerank_strict | headings | dense | да | strict | 0.982 | 0.982 | 0.937 | 0.982 | 1.000 | 1.873 | 0.986 | 0.930 | 247.6 |
| 08_fixed_hybrid | fixed | hybrid | нет | strict | 0.945 | 0.945 | 0.886 | 0.945 | 1.000 | 1.746 | 0.944 | 0.901 | 170.4 |

## Выводы

- Лучший конфиг по Recall@5/MRR: **06_hybrid_rerank_concise** (Recall@5 = 0.982, MRR = 0.952).
- Dense-бейзлайн `02_headings_dense`: Recall@5 = 0.945; относительный прирост лучшего конфига: +3.8% (цель ≥ +10%).
- Refusal accuracy лучшего конфига: 1.000 (цель ≥ 0.80).
- Вклад чанкинга (dense, без реранкера): headings → Recall@5 0.945, recursive → Recall@5 0.945, fixed → Recall@5 0.927.
- Гибридный поиск на чанкинге `headings`: Recall@5 0.964 против 0.945 у dense.
- С реранкером: `05_hybrid_rerank_strict`: Recall@5 0.982, MRR 0.952; `06_hybrid_rerank_concise`: Recall@5 0.982, MRR 0.952; `07_dense_rerank_strict`: Recall@5 0.982, MRR 0.937.
- Влияние промпта (hybrid+rerank): strict correctness = 1.901, concise correctness = 1.930; Recall@5 одинаков, так как промпт влияет только на генерацию.

## Проверка целевых критериев (spec.md §7)

| Критерий | Факт | Цель | Достигнуто |
|---|---|---|---|
| Прирост Recall@5 к dense-бейзлайну `02_headings_dense` | +3.8% | ≥ +10% | нет |
| Refusal accuracy (unanswerable) | 1.000 | ≥ 0.80 | да |
| Согласие judge с ручной проверкой (20%) | 96.7% | ≥ 80% | да |

## Примеры ошибок

### 1. `q044` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Как с помощью git svn создать файлы .gitignore или получить строки для них при клонировании Subversion-репозитория?
- Эталон: Использовать `git svn create-ignore` (автоматически создаст соответствующие файлы `.gitignore`) или `git svn show-ignore` (выведет строки, которые следует включить в `.gitignore`).
- Ответ: Для создания файлов .gitignore используйте команду `git svn create-ignore`, которая автоматически создаст соответствующие файлы [1]. Для получения строк для включения в файл .gitignore выполните `git svn show-ignore` и перенаправьте вывод в файл исключений, например: `$ git svn show-ignore > .git/info/exclude` [1].
- `found`: true
- Источники: `ch09-git-and-other-systems#игнорирование-того-что-игнорирует-subversion`, `ch09-git-and-other-systems#команды-subversion`, `ch09-git-and-other-systems#начало-работы`, `ch02-git-basics-chapter#r_ignoring`, `ch09-git-and-other-systems#subversion`
- Judge: correctness=2, faithfulness=1, citation_ok=0, refusal_ok=1 — Ответ верный и полный, но цитирование неверное: обе команды указаны с одной ссылкой [1], хотя `git svn show-ignore` описывается во втором абзаце того же раздела (текст разделен на два абзаца в контексте).
- Почему в примерах ошибок: citation_ok=0
### 2. `q006` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Какими двумя способами обычно получают репозиторий Git?
- Эталон: Репозиторий Git обычно получают одним из двух способов: взяв локальный каталог, который ещё не находится под контролем версий, и превратив его в репозиторий Git, либо клонировав существующий репозиторий Git из любого места.
- Ответ: 1. Взять локальный каталог и превратить его в репозиторий Git [2]. 2. Клонировать существующий репозиторий Git из любого места [2].
- `found`: true
- Источники: `C-git-commands#клонирование-и-создание-репозиториев`, `ch02-git-basics-chapter#r_getting_a_repo`, `ch10-git-internals#протоколы-передачи-данных`, `ch07-git-tools#r_revision_selection`, `ch05-distributed-git#r_integration_manager`
- Judge: correctness=1, faithfulness=1, citation_ok=1, refusal_ok=1 — Ответ частично неполный (упущен термин 'обычно'), но верен по сути и полностью соответствует контексту.
- Почему в примерах ошибок: correctness=1 (частично)
### 3. `q016` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Как работает git pull и почему иногда предпочитают явно использовать fetch и merge?
- Эталон: `git pull` — это обычно `git fetch`, за которым сразу следует `git merge`: он определяет сервер и ветку слежения, получает данные и пытается слить удалённую ветку. Часто лучше явно использовать `fetch` и `merge`, потому что «магия» `git pul…
- Ответ: Команда git pull работает как комбинация git fetch и git merge: сначала забирает изменения из удалённого репозитория, а затем пытается слить их с текущей веткой [2]. Явно использовать fetch и merge предпочитают, потому что магия git pull может часто сбивать с толку [1].
- `found`: true
- Источники: `ch03-git-branching#получение-изменений`, `C-git-commands#git-pull`, `ch02-git-basics-chapter#r_fetching_and_pulling`, `ch05-distributed-git#r_checking_out_remotes`, `C-git-commands#git-fetch`
- Judge: correctness=1, faithfulness=1, citation_ok=1, refusal_ok=1 — Ответ корректный, полный и полностью соответствует эталону с правильными ссылками на источники.
- Почему в примерах ошибок: correctness=1 (частично)
### 4. `q025` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Какую роль играет ветка master в рабочем процессе с великодушным диктатором?
- Эталон: Ветка `master` — это ветка эталонного репозитория, доступ к которой есть только у диктатора; обычные разработчики перебазируют относительно неё свою работу.
- Ответ: Ветка master является эталонной (blessed), откуда все участники процесса должны получать изменения [3].
- `found`: true
- Источники: `ch05-distributed-git#диктатор-и-помощники`, `ch05-distributed-git#схемы-слияния`, `ch05-distributed-git#схема-с-большим-количеством-слияний`, `ch05-distributed-git#r_private_team`, `ch03-git-branching#_changing_master`
- Judge: correctness=1, faithfulness=1, citation_ok=1, refusal_ok=1 — Ответ верный, полный и полностью соответствует эталону с корректным цитированием.
- Почему в примерах ошибок: correctness=1 (частично)
### 5. `q046` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Как работает команда git branch и что она делает с файлом ветки?
- Эталон: При выполнении `git branch <branch>` Git запускает `update-ref`, которая добавляет SHA-1-хеш последнего коммита текущей ветки в файл с именем указанной ветки.
- Ответ: Команда git branch создаёт новый указатель для файла ветки, содержащий 40 символов контрольной суммы SHA-1 коммита [3]. Она не переключает текущую ветку (HEAD), а просто добавляет новый указатель; для переключения используется команда git checkout или git switch [5].
- `found`: true
- Источники: `C-git-commands#git-branch`, `ch03-git-branching#r_branch_management`, `ch03-git-branching#r_create_new_branch`, `ch07-git-tools#без-указания-пути`, `ch03-git-branching#r_switching_branches`
- Judge: correctness=1, faithfulness=1, citation_ok=1, refusal_ok=1 — Ответ частично верен: создание указателя описано верно (цитата [3]), но ключевое действие `update-ref` для добавления хеша в файл ветки не упомянуто, хотя контекст позволяет это сделать. Ссылки корректны.
- Почему в примерах ошибок: correctness=1 (частично), эталонный раздел не попал в top-5
### 6. `q049` (answerable) — 06_hybrid_rerank_concise

- Вопрос: Какую функцию выполняет параметр GIT_TRACE_PACKET?
- Эталон: GIT_TRACE_PACKET включает журналирование пакетов при сетевых операциях.
- Ответ: Параметр GIT_TRACE_PACKET задаёт журналирование пакетов при операциях с сетью [2].
- `found`: true
- Источники: `ch10-git-internals#отладка`, `ch10-git-internals#сравнение-файлов-и-слияния`, `ch10-git-internals#работа-с-сетью`, `ch07-git-tools#r_git_grep`, `ch10-git-internals#pack-файлы`
- Judge: correctness=1, faithfulness=1, citation_ok=1, refusal_ok=1 — Ответ точен и полностью соответствует эталону, ссылаясь на правильный раздел.
- Почему в примерах ошибок: correctness=1 (частично)
### 7. `q019` (answerable) — 01_fixed_dense

- Вопрос: Как при инициализации голого репозитория автоматически дать группе права на запись?
- Эталон: Запустить `git init --bare --shared`: Git автоматически добавит права на запись для группы, не удаляя существующие коммиты и ссылки.
- Ответ: В документации нет ответа на этот вопрос.
- `found`: false
- Источники: `ch04-git-on-the-server#r_gitlab_groups_section`, `ch04-git-on-the-server#ssh-доступ`, `ch04-git-on-the-server#r_setting_up_server`, `ch06-github#основы-организаций`, `ch04-git-on-the-server#git-протокол`
- Judge: correctness=0, faithfulness=1, citation_ok=0, refusal_ok=1 — Вопрос решаем (found=true), но ассистент отказался и не нашел информацию в контексте, хотя ответ есть в разделе ch04-git-on-the-server#r_bare_repo.
- Почему в примерах ошибок: неверный отказ на answerable-вопрос, correctness=0, citation_ok=0, эталонный раздел не попал в top-5
### 8. `q033` (answerable) — 01_fixed_dense

- Вопрос: Как философия Git относится к автоматическому разрешению конфликтов при слиянии?
- Эталон: Git не пытается быть слишком умным при разрешении конфликтов слияния: если возникает конфликт, он не пытается разрешить его автоматически.
- Ответ: В документации нет ответа на этот вопрос.
- `found`: false
- Источники: `ch07-git-tools#конфликты-слияния`, `ch03-git-branching#r_basic_merge_conflicts`, `ch07-git-tools#r_checking_out_conflicts`, `ch07-git-tools#r_merge_log`, `ch08-customizing-git#r_external_merge_tools`
- Judge: correctness=0, faithfulness=0, citation_ok=0, refusal_ok=1 — Ответ неверен: в контексте есть прямое утверждение о философии Git (раздел [5]), но ассистент его пропустил и отказался отвечать.
- Почему в примерах ошибок: неверный отказ на answerable-вопрос, correctness=0, faithfulness=0, citation_ok=0, эталонный раздел не попал в top-5
### 9. `q005` (answerable) — 01_fixed_dense

- Вопрос: Что такое область индексирования в Git?
- Эталон: Область индексирования (индекс) — это файл, обычно находящийся в каталоге Git, в котором содержится информация о том, что попадёт в следующий коммит.
- Ответ: Область индексирования (индекс) — это место, где Git хранит метаданные и базу объектов вашего проекта, а именно информацию о том, что попадёт в следующий коммит [1]. Технически это сжатый список (flattened manifest), реализованный как не древовидная структура [3].
- `found`: true
- Источники: `ch01-getting-started#три-состояния`, `ch07-git-tools#индексирование-по-частям`, `ch07-git-tools#r_the_index`, `ch10-git-internals#r_tree_objects`, `ch02-git-basics-chapter#r_git_diff_staged`
- Judge: correctness=0, faithfulness=0, citation_ok=0, refusal_ok=1 — Ответ неверен: ассистент смешал определение области индексирования с определением каталога Git (из цитаты [1]) и добавил информацию о структуре индекса из раздела про объекты дерева, что выходит за рамки вопроса и контекста.
- Почему в примерах ошибок: correctness=0, faithfulness=0, citation_ok=0
### 10. `q046` (answerable) — 01_fixed_dense

- Вопрос: Как работает команда git branch и что она делает с файлом ветки?
- Эталон: При выполнении `git branch <branch>` Git запускает `update-ref`, которая добавляет SHA-1-хеш последнего коммита текущей ветки в файл с именем указанной ветки.
- Ответ: Команда git branch является "менеджером веток", который умеет перечислять, создавать новые, удалять и переименовывать ветки [1]. Она делает больше, чем просто создаёт и удаляет ветки: при запуске без параметров вы получаете список имеющихся у вас веток [3]. Что касается файла ветки, то ветка в Git — это простой файл, содержащий 40 символов контрольной суммы…
- `found`: true
- Источники: `C-git-commands#git-branch`, `ch03-git-branching#r_switching_branches`, `ch03-git-branching#r_branch_management`, `ch03-git-branching#r_create_new_branch`, `ch03-git-branching#r_basic_branching`
- Judge: correctness=0, faithfulness=0, citation_ok=0, refusal_ok=1 — Ответ неверен: в книге не сказано, что команда git branch запускает update-ref (это делает checkout), и нет информации о том, что она добавляет SHA-хеш в файл с именем ветки. Ассистент выдумал детали работы команды.
- Почему в примерах ошибок: correctness=0, faithfulness=0, citation_ok=0, эталонный раздел не попал в top-5

## Ручная проверка judge

- Проверено ответов вручную: 15.
- Оценки judge сверялись с ручными по 4 полям: correctness, faithfulness, citation_ok, refusal_ok.

| Поле | Согласие |
|---|---:|
| correctness | 93.3% |
| faithfulness | 100.0% |
| citation_ok | 93.3% |
| refusal_ok | 100.0% |

- Общее согласие по всем оценкам: **96.7%** (цель ≥ 80%) — достигнуто.
- Полное совпадение всех 4 полей: 86.7%.
