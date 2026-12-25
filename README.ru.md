# ChatGPT Telegram Bot

> 🌐 **Язык / Language:** **Русский** · [English](README.md)

📚 **Подробная документация:**
- [Пошаговый туториал (17 глав)](/docs/tutorial)
- [Полная документация сайта](/ai_docs_site)

Самостоятельно разворачиваемая агентная рабочая среда в Telegram для
OpenAI-совместимых моделей, tools, субагентов, skills и долгоживущих
диалогов. Проект сохраняет классические сценарии ChatGPT-бота — чат,
изображения, аудио, транскрипцию, TTS и vision — но больше не позиционируется
как минимальная обёртка вокруг ChatGPT. Это рантайм ассистента поверх
LLMGateway-маршрутизации, управляемых tool calls, именованных SQLite-сессий,
опциональной долговременной памяти Hindsight, локальных skills, доставляемых
артефактов и интеграций Model Context Protocol (MCP).

> **Позиционирование.** Считай этот репозиторий платформой для продвинутого
> персонального ассистента, а не простым шаблоном публичного чат-бота. Кодовая
> база значительно разошлась с upstream-проектом `chatgpt-telegram-bot`:
> дефолтные модели, маршрутизация изображений/аудио, неймспейсинг плагинов,
> реестр чат-режимов, рантайм агентов/skills и расположение хранилища —
> всё это специфично для этого репозитория. README описывает текущее
> поведение. Если возникают сомнения — авторитетным источником считай код
> (`bot/`) и `.env.example`.

## Ключевые возможности

- **Агентная рабочая среда в Telegram**: OpenAI-совместимый chat runtime с
  неймспейсингом инструментов плагинов, JSON-Schema-валидацией аргументов,
  allow-list’ами инструментов на уровне чат-режимов, plan-aware исполнением и
  прямой доставкой артефактов обратно в Telegram.
- **Агенты и сабагенты**: `agent_tools` умеет запускать ограниченных сабагентов,
  задавать пользователю уточняющие вопросы в Telegram, вести план,
  координировать работу tools и доставлять сгенерированные файлы, изображения,
  аудио или текстовые артефакты.
- **Рантайм skills**: локальные Codex-style папки с `SKILL.md` экспонируются
  как tools, с опциональным запуском скриптов, allow-list’ами операторов,
  progress-апдейтами и маршрутизацией через terminal / code-interpreter
  исполнение.
- **Файлы и медиа**: генерация и редактирование изображений, vision,
  транскрипция аудио/видео, TTS, Q&A по документам и reply-to-file сценарии,
  где Telegram-документы скачиваются заново для tool-based правок.
- **MCP и внешние интеграции**: удалённые MCP-серверы можно регистрировать и
  пробрасывать модели как tools вместе со встроенными плагинами для web,
  research, search, translation, документов и утилит.
- **Память и сессии**: именованные SQLite-сессии, чат-режимы,
  пер-разговорная сериализация, бюджеты использования и опциональная
  долговременная память Hindsight с recall / retention.

---

## Оглавление

1. [Возможности](#возможности)
2. [Архитектура](#архитектура)
3. [Требования](#требования)
4. [Быстрый старт](#быстрый-старт)
5. [Конфигурация](#конфигурация)
   - [Обязательные переменные](#обязательные-переменные)
   - [Telegram core](#telegram-core)
   - [LLMGateway / OpenAI core](#llmgateway--openai-core)
   - [Изображения, vision, TTS, транскрипция](#изображения-vision-tts-транскрипция)
   - [Сессии, разговоры, поведение](#сессии-разговоры-поведение)
   - [Бюджеты и тарификация](#бюджеты-и-тарификация)
   - [Плагины и хранилище](#плагины-и-хранилище)
   - [Agent tools / субагенты](#agent-tools--субагенты)
   - [Плагин Skills](#плагин-skills)
   - [Плагин MCP](#плагин-mcp)
   - [Hindsight (долговременная память)](#hindsight-долговременная-память)
   - [Ключи отдельных плагинов](#ключи-отдельных-плагинов)
   - [Настройка БД](#настройка-бд)
   - [Терминальный плагин](#терминальный-плагин)
   - [Устаревшие переменные](#устаревшие-переменные)
6. [Telegram UX](#telegram-ux)
   - [Слэш-команды](#слэш-команды)
   - [Inline-меню](#inline-меню)
   - [Обработчики медиа](#обработчики-медиа)
   - [Inline-режим](#inline-режим)
   - [Известные ограничения](#известные-ограничения)
7. [Сессии и чат-режимы](#сессии-и-чат-режимы)
8. [Каталог плагинов](#каталог-плагинов)
9. [Рантайм агентов / субагентов](#рантайм-агентов--субагентов)
10. [Рантайм skills](#рантайм-skills)
11. [Интеграция с MCP](#интеграция-с-mcp)
12. [Память Hindsight](#память-hindsight)
13. [Расположение хранилища](#расположение-хранилища)
14. [Разработка](#разработка)
15. [Диагностика](#диагностика)
16. [Авторы и зависимости](#авторы-и-зависимости)

---

## Возможности

- **Чат с именованными SQLite-сессиями**: история на пользователя, настраиваемые
  `MAX_HISTORY_SIZE` / `MAX_CONVERSATION_AGE_MINUTES`, автонейминг сессий,
  inline-меню управления сессиями, опциональное автопредложение чат-режимов.
- **Трёхуровневая маршрутизация моделей** через LLMGateway:
  - `llmgateway/high` — основной ассистент.
  - `llmgateway/light_model` — маршрутизация, классификация, нейминг,
    распознавание намерений.
  - `llmgateway/big_context` — задачи с большим контекстом и фолбэк для vision.
- **Изображения**: генерация через `llmgateway/ai-klein-generation`,
  редактирование через `llmgateway/ai-klein-edit`, intent-routing
  ответов/подписей либо в генерацию, либо в редактирование, либо в vision.
- **Vision**: описание изображений выбранной моделью `VISION_MODEL`,
  опциональные follow-up-вопросы.
- **Аудио**: транскрипция голосовых / видео / видеосообщений / аудиодокументов
  через выбранную модель транскрипции; опциональные голосовые ответы;
  по умолчанию TTS Silero через LLMGateway (голос `kseniya`, формат `wav`).
- **Веб и исследования**: gateway-поиск, чтение страниц, обычный research,
  deep-research; путь YouTube-транскриптов; web-research автоматически выбирает
  обычный или deep-режим через light-модель.
- **Система плагинов** с пространствами имён инструментов
  (`<plugin_id>.<function>`), JSON-Schema-валидацией аргументов, allow-list’ом
  на уровне чат-режима, плагинными слэш-командами и inline-меню, фоновыми
  тасками.
- **Reply-to-file сценарии**: когда пользователь отвечает текстом на
  Telegram-документ, не являющийся изображением, бот скачивает этот файл на
  текущий ход и передаёт модели временный локальный путь, чтобы инструменты
  могли отредактировать, конвертировать или проанализировать файл и вернуть
  новый артефакт. Reply на изображения остаётся в отдельной маршрутизации
  image-edit / vision.
- **Рантайм агентов**: плагин `agent_tools` экспонирует `run_subagents`,
  `ask_telegram_user`, `deliver_to_user`, `update_working_checkpoint`,
  `manage_goal_runs` и единый инструмент `manage_plan_tasks` для трекинга
  плана; есть жёсткие лимиты на количество раундов, скоуп и размер артефактов.
- **Рантайм skills**: тот же плагин `agent_tools` (бывший плагин `skills`,
  теперь влитый в пакет `bot/plugins/agent_tools/`) сканирует локальные папки
  скилов в стиле Codex, экспонирует их как инструменты и (по согласию
  оператора) выполняет их скрипты с allowlist’ом операторов,
  watchdog-индикатором typing и потоковым прогрессом.
- **Интеграция с MCP**: встроенный MCP-клиент-плагин подключается к удалённым
  MCP-серверам и пробрасывает их инструменты модели.
- **Hindsight (долговременная память)**: опциональный авто-recall на первом
  запросе сессии и авто-save при удалении сессии.
- **Бюджеты на пользователя** с периодами monthly / daily / weekly и отдельной
  тарификацией для токенов, изображений, TTS, vision, транскрипции.
- **Telegram local-mode** включён по умолчанию (`http://localhost:8081/bot`);
  хостируемое API Telegram включается переключением `TELEGRAM_LOCAL_MODE=false`.

---

## Архитектура

Точка входа процесса: [`bot/__main__.py`](bot/__main__.py).

Порядок старта:

1. Загрузить `.env` через `python-dotenv`.
2. Проверить `TELEGRAM_BOT_TOKEN` и `OPENAI_API_KEY` (если хоть одна
   отсутствует — процесс завершается).
3. Собрать конфиги (OpenAI, Telegram, плагины).
4. Создать `PluginManager` (находит `bot/plugins/*.py` и пакеты плагинов —
   каталоги с `__init__.py`, например `agent_tools/` и `hindsight_memory/`;
   если `PLUGINS` не задан или пуст, грузятся все плагины, иначе применяется
   allow-list через запятую).
5. Создать `Database` (singleton, SQLite, по умолчанию WAL, thread-local
   соединения, foreign keys включены).
6. Создать `OpenAIHelper` (OpenAI-совместимый / LLMGateway-клиент, vision-
   и TTS-хелперы, реестр чат-режимов, опциональный Hindsight-клиент).
7. Создать `ChatGPTTelegramBot` и вызвать `run()` — собирается
   PTB-`Application` (concurrent-updates включены, по умолчанию local-mode).

| Путь | Ответственность |
|---|---|
| `bot/__main__.py` | Загрузка env, сборка конфига, dependency wiring, точка входа процесса |
| `bot/telegram_bot.py` | Telegram-хендлеры, UI сессий, плагинные команды, маршрутизация медиа, пагинация плагин-меню, потоковая выдача |
| `bot/openai_helper.py` | Хелперы chat / vision / image / audio, выбор модели, scheduling Hindsight auto-recall и auto-save, применение чат-режима |
| `bot/openai_tool_handler.py` | Извлечение и выполнение tool-call’ов, батчинг через `asyncio.gather`, deferred / direct-result short-circuit |
| `bot/llm_gateway_client.py` | Эндпоинты gateway (web search/read/research, image edit) |
| `bot/plugin_manager.py` | Discovery плагинов, неймспейсинг, JSON-Schema-валидация, агрегация команд / меню, gating субагентов, инициализация storage root |
| `bot/plugins/plugin.py` | Базовый класс `Plugin` (`get_source_name`, `get_spec`, async `execute`, опциональные команды/хендлеры/`on_startup`) |
| `bot/plugins/*.py` | Встроенные плагины (см. [Каталог плагинов](#каталог-плагинов)) |
| `bot/chat_modes_registry.py` | Загружает `bot/chat_modes.yml`, валидирует ссылки на плагины |
| `bot/chat_modes.yml` | Чат-режимы для пользователя, allow-list плагинов на режим |
| `bot/database.py` | Singleton SQLite, сессии, контекст разговора, image-references, учёт использования |
| `bot/usage_tracker.py` | Учёт стоимости токенов / изображений / TTS / транскрипции и окна бюджетов |
| `bot/pricing.py` | Цены токенов чата по моделям и `price_source` (`model_split` / `model_blended` / `legacy_fallback`), по которому посчитана стоимость одного completion |
| `bot/plugins/agent_tools/` | Пакет плагина `agent_tools`: агенты / субагенты / планы (`__init__.py`) плюс слой skills (`skills_mixin.py`, `skills_registry.py`, `skills_runner.py`, `skills_storage.py`) |
| `bot/plugins/hindsight_memory/` | Пакет Hindsight-плагина (`__init__.py`, `client.py` — HTTP-клиент, `storage.py`, `workers.py`, `consolidation.py`, `ui.py`) |
| `bot/session_files.py` | Реестр файлов сессии: файлы получают короткие id `F#`, на которые могут ссылаться модель и инструменты |
| `bot/request_context.py` | Frozen-dataclass `RequestContext`, передаётся в инструменты при выполнении |
| `bot/skill_script_routing.py` | Роутер, нацеливающий запуск скилов на `terminal` или `codeinterpreter` |
| `bot/utils.py` | `BusyStatusMessage`, `compute_scope_key`, разбиение сообщений, отдача файлов, утилиты |
| `bot/validation.py` | JSON-Schema-подобная валидация аргументов плагинов |
| `bot/conversation_key.py` | Ключ разговора (в группах ID чата, иначе ID пользователя; темы форумов не различаются) для сессий и пер-чатовой сериализации |
| `bot/i18n.py` | Локализация UI |
| `bot/html_utils.py` | Конвертация Markdown / HTML |
| `bot/model_constants.py` | Константы отдельных имён моделей (алиасы LLMGateway) и запасной `MAX_OUTPUT_TOKENS` |
| `bot/session_logger.py` | Структурная диагностика по каждому turn'у: события сессии в JSONL, summary по сессии, ротация и retention |
| `bot/session_otel.py` | Опциональный мост в OpenTelemetry, экспортирующий те же события сессии как span'ы; no-op, пока не задан `SESSION_LOG_OTEL_ENDPOINT` |
| `bot/prompts/subagent_system.md` | Системный промпт для субагентов |
| `examples/` | Пример MCP-сервера / клиента (`mcp_server_example.py`, `mcp_stdio_*.py`) |
| `tests/` | Основной набор pytest |
| `bot/tests/` | MCP-специфичные тесты |
| `evals/` | LLM-as-judge проверки качества; намеренно вне детерминированных наборов (см. [`evals/README.md`](evals/README.md)) |
| `data/` | Дефолтный storage root для плагинов (создаётся при старте, в git не коммитится) |

---

## Требования

- **Python 3.11+** (текущая разработка идёт на 3.12).
- **Telegram-токен** от @BotFather.
- **LLMGateway-совместимый эндпоинт** (или любой другой OpenAI-совместимый —
  имена `OPENAI_API_KEY` / `OPENAI_BASE_URL` остались по совместимости).
- **`ffmpeg`** для аудио / видео.
- **Java runtime + Graphviz `dot`** (только если включён плагин `show_me_diagrams` —
  он вызывает отслеживаемый `bot/plugins/plantuml.jar`).
- **`bubblewrap` (`bwrap`)** (опционально, рекомендуется) — плагин
  `codeinterpreter` выполняет написанный моделью Python внутри песочницы
  bubblewrap (без сети, без доступа к файлам бота), если `bwrap` доступен.
  Установить на хосте, например `apt-get install bubblewrap`. Без него код всё
  равно выполняется, но **без какой-либо изоляции**, а плагин пишет один
  WARNING при старте / первом запуске. Штатный `Dockerfile` ставит `bubblewrap`,
  но стандартные профили seccomp/AppArmor в Docker запрещают создавать
  namespaces, поэтому в контейнере песочница может заработать только после того, как
  раскомментировать `security_opt` в `docker-compose.yml` (это ослабляет
  изоляцию самого контейнера; хватит ли этого, зависит от хоста — проверь, нет ли
  в логе при старте WARNING об отсутствии изоляции); иначе код выполняется без
  изоляции.
- Рекомендуется **локальный Telegram Bot API** (бот по умолчанию идёт на
  `TELEGRAM_LOCAL_MODE=true`, base URL `http://localhost:8081/bot`).
  Для хостируемого Telegram API — `TELEGRAM_LOCAL_MODE=false`.

---

## Быстрый старт

```bash
git clone <repo>
cd chatgpt-telegram-bot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# отредактируй .env: задай TELEGRAM_BOT_TOKEN, OPENAI_API_KEY, OPENAI_BASE_URL
python -m bot
```

Также есть Docker Compose:

```bash
docker compose up
```

Compose читает `.env`, запускает бота от непривилегированного пользователя
в контейнере и хранит runtime-состояние в named Docker volumes, смонтированных
в `/app/data`, `/app/output`, `/app/plots`, `/app/usage_logs`, `/app/log` и `/app/uploads`.
Временные media-файлы пишутся в tmpfs. Image healthcheck проверяет процесс
бота и доступность runtime-каталогов на запись. Compose-дефолт для `DB_PATH` —
`/app/data/user_data.db`; `SKILLS_DIR` и `SKILLS_WORKDIR` закреплены внутри
`/app/data`, чтобы состояние skills было контейнерным. Если раньше
использовался старый bind-mount всего репозитория, перед переходом скопируй
существующие `bot/user_data.db*` в новый data-volume. По умолчанию `docker-compose.yml`
задаёт `TELEGRAM_LOCAL_MODE=false` (в Compose нет своего сервиса local Bot API), поэтому
`docker compose up` из коробки идёт на хостируемое Telegram API без дополнительной
настройки; включай `TELEGRAM_LOCAL_MODE=true` в `.env`, только если параллельно поднимаешь
свой достижимый local Bot API сервер. Если локальный Telegram
Bot API сервер недоступен из контейнера, задай `TELEGRAM_LOCAL_MODE=false` или
укажи достижимый `TELEGRAM_BASE_URL`.

`OPENAI_BASE_URL` по умолчанию пустой и должен указывать на твой gateway,
например `http://gateway.example/v1`.

Одновременно на одном `TELEGRAM_BOT_TOKEN`/базе может работать только один процесс бота —
`main()` берёт файловую блокировку на уровне ОС перед стартом. Путь лок-файла по умолчанию —
`<каталог DB_PATH>/bot.instance.lock`, переопределяется через `INSTANCE_LOCK_PATH`. Второй
запуск с тем же лок-файлом пишет ERROR в лог и завершается с ненулевым кодом. После
падения или `docker restart` блокировка снимается автоматически силами ОС — вручную
ничего чистить не нужно.

---

## Конфигурация

Вся конфигурация — через переменные окружения (обычно файл `.env` в корне,
загружается через `python-dotenv`). Таблицы ниже покрывают основные переменные,
которые читает рантайм (`.env.example` перечисляет ещё несколько настроек тюнинга).
**Жирные** строки — обязательные.

### Обязательные переменные

| Переменная | Тип | Назначение |
|---|---|---|
| **`TELEGRAM_BOT_TOKEN`** | string | Telegram-токен от @BotFather. Без него процесс не стартует. Не нужен, если `MESSENGER` не `telegram`. |
| **`OPENAI_API_KEY`** | string | Ключ LLMGateway / OpenAI-совместимого API. Без него процесс не стартует. |

### Интерфейс (Telegram, веб, другие мессенджеры)

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `MESSENGER` | `telegram` | string | `telegram`, `web` или имя своего модуля в `bot/messengers/`. |
| `WEB_USERS` | `` | csv | Обязательна для `web`: пары `<числовой id>:<пароль>`. Пароли разные, от 16 символов, без запятых. |
| `WEB_HOST` | `127.0.0.1` | string | Адрес, на котором открывается веб-чат. |
| `WEB_PORT` | `8080` | int | Порт веб-чата. |

Один процесс обслуживает один интерфейс. История, настройки, бюджеты и списки доступа привязаны к числовому
id, поэтому человек, вошедший в веб-чат под своим Telegram ID, продолжает те же диалоги.

В веб-чате нет групп и inline-режима. На странице видны сообщения с последнего запуска бота (не больше 500 на
человека), но сам бот диалог помнит. Отправленные и полученные файлы лежат в
`BOT_DATA_DIR/messenger_files` и сами не удаляются.

Веб-сервер работает по обычному HTTP: открывай его наружу только через прокси с HTTPS. В Docker задай
`WEB_HOST=0.0.0.0` и опубликуй порт, например `ports: ["127.0.0.1:8080:8080"]`.

**Как добавить мессенджер** (eXpress, Slack, ...): создай `bot/messengers/<имя>.py` с наследником `SimpleMessenger`
(`bot/messengers/simple.py`) и функцией `create_messenger(config)`, затем задай `MESSENGER=<имя>`. Обязательны
только `start`, `stop`, `show` и `update`. Адаптер должен давать каждому человеку постоянный целочисленный id и
помнить его после перезапуска. Ядро и плагины менять не нужно; рабочий пример — `bot/messengers/web.py`.
Мессенджер с полноценным API ботов может сразу реализовать `Messenger` (`bot/messengers/base.py`), как
`bot/messengers/telegram.py`.

**Свои плагины** должны брать типы мессенджера из `bot.messengers`, а не из `telegram` / `telegram.ext`
(`Button`, `Keyboard`, `ForceReply`, `UploadFile`, `filters`, обработчики). `ConversationHandler` не поддерживается.

### Telegram core

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `TELEGRAM_LOCAL_MODE` | `true` | bool | Использовать локальный Telegram Bot API. При `false` бот идёт на хостируемое Telegram API и игнорирует `TELEGRAM_BASE_URL`. |
| `TELEGRAM_BASE_URL` | `http://localhost:8081/bot` (в local-mode) | url | Base URL Bot API. Валидируется как абсолютный http(s). |
| `ADMIN_USER_IDS` | `-` | csv | Telegram user ID администраторов через запятую. `-` — без админов. |
| `ALLOWED_TELEGRAM_USER_IDS` | `*` | csv | Allow-list user ID через запятую. `*` — разрешить всем. |
| `ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER` | `true` | bool | В групповых чатах считать разрешённым любого участника, если в группе также состоит allowed/admin пользователь. `false` — решает только сам отправитель (нужен его ID в `ALLOWED_TELEGRAM_USER_IDS`/`ADMIN_USER_IDS`). |
| `ENABLE_QUOTING` | `true` | bool | Отвечать через reply на исходное сообщение в личных чатах (в группах reply всегда). |
| `GROUP_TRIGGER_KEYWORD` | `` | string | Если задано — групповое сообщение должно содержать ключевое слово, чтобы бот среагировал. |
| `IGNORE_GROUP_TRANSCRIPTIONS` | `true` | bool | Не делать авто-транскрипцию в группах. |
| `IGNORE_GROUP_VISION` | `true` | bool | Не делать vision в группах. |
| `TELEGRAM_DOWNLOAD_BOT_ID` | `` | string | Опциональный ID второго бота-загрузчика для крупных файлов. |
| `TELEGRAM_DOWNLOAD_DIR` | `media` | path | Папка, куда скачиваются медиа. |
| `PROXY` / `TELEGRAM_PROXY` | `` | url | HTTP(S)-прокси для трафика Telegram. |

### LLMGateway / OpenAI core

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `OPENAI_BASE_URL` | `` | url | Base URL gateway / OpenAI-совместимого API (например, `http://gateway.example/v1`). |
| `OPENAI_MODEL` | `llmgateway/high` | csv strings | Список основных моделей ассистента. Первая запись используется по умолчанию; выбор модели сессии ограничен этим списком. |
| `LIGHT_MODEL` | `llmgateway/light_model` | csv strings | Список быстрых моделей для классификации, маршрутизации, нейминга, распознавания намерений. Используется первая запись. |
| `BIG_MODEL_TO_USE` | `llmgateway/big_context` | csv strings | Список моделей для большого контекста (используется при компактизации истории и как фолбэк для vision). Используется первая запись. |
| `LLMGATEWAY_TIMEOUT_WEB_RESEARCH` | `` | float | Сколько секунд ждать ответа `web-research`. По умолчанию бот предела не ставит; число секунд его возвращает. |
| `LLMGATEWAY_TIMEOUT_WEB_DEEP_RESEARCH` | `` | float | Сколько секунд ждать ответа `web-deep-research`. По умолчанию бот предела не ставит; число секунд его возвращает. |
| `MAX_TOKENS` | зависит от модели | int | Лимит выходных токенов на ответ. |
| `MODEL_CONTEXT_WINDOWS` | `` | csv `model=tokens` | Переопределение размера контекстного окна для конкретных моделей, например `custom/model=128000,large/model=1000000`. Некорректные и неположительные записи пропускаются с warning'ом. |
| `MAX_HISTORY_SIZE` | `15` | int | Сколько сообщений истории держать в памяти до суммаризации. |
| `MAX_CONVERSATION_AGE_MINUTES` | `180` | int | Возраст разговора, после которого он сбрасывается. |
| `MAX_CHAT_STATES` | `1000` | int | Максимум состояний чатов в памяти (LRU-вытеснение сверх лимита). |
| `SUMMARY_ENABLED` | `true` | bool | Сжимать старую историю в резюме с помощью модели. При `false` история обрезается без вызова модели. |
| `SUMMARY_MAX_TOKENS` | `1500` | int | Максимум выходных токенов резюме истории. |
| `SUMMARY_TIMEOUT_SECONDS` | `45` | float | Таймаут запроса резюме, сделанного во время хода; у фоновой подготовки он постоянный, 90 с. |
| `SUMMARY_BACKGROUND_ENABLED` | `true` | bool | Готовить резюме после ответа, ещё до предела истории, чтобы сжатие обычно не задерживало следующий ответ. История заменяется только когда предел действительно достигнут. |
| `SUMMARY_BACKGROUND_THRESHOLD` | `0.8` | float | Доля предела по сообщениям или токенам (от `0` до `1`, `0` не допускается), с которой начинается фоновая подготовка. |
| `TEMPERATURE` | `1.0` | float | Sampling temperature. |
| `PRESENCE_PENALTY` | `0.0` | float | OpenAI presence penalty. |
| `FREQUENCY_PENALTY` | `0.0` | float | OpenAI frequency penalty. |
| `N_CHOICES` | `1` | int | Сколько completion-ов запрашивать. |
| `STREAM` | `true` | bool | Стримить ответы в Telegram. |
| `STREAM_INCLUDE_USAGE` | `false` | bool | Передавать `stream_options={'include_usage': true}`, чтобы стриминговый ответ заканчивался реальной разбивкой prompt/completion токенов вместо локальной оценки. По умолчанию выключено: не всякий OpenAI-совместимый gateway принимает этот параметр, а неподдерживаемый параметр роняет весь запрос. |
| `SHOW_USAGE` | `false` | bool | Дописывать в ответ футер с использованием токенов. |
| `SHOW_PLUGINS_USED` | `false` | bool | Дописывать список вызванных плагинов / инструментов. |
| `ASSISTANT_PROMPT` | `You are a helpful assistant.` | string | Дефолтный системный промпт до применения чат-режима. |
| `WHISPER_PROMPT` | `` | string | Опциональный промпт для модели транскрипции. |
| `PROXY` / `OPENAI_PROXY` | `` | url | HTTP(S)-прокси для трафика OpenAI/LLMGateway. |
| `PROXY_WEB` | `` | url | Прокси для разовых веб-запросов. |
| `ENABLE_FUNCTIONS` | автодетект | bool | Включить tool-calling. Автоопределяется по выбранной модели. |
| `FUNCTIONS_MAX_CONSECUTIVE_CALLS` | `10` | int | Лимит последовательных раундов tool-call’ов в основном цикле (на один ответ ассистента). |
| `TOOL_CALL_PARALLELISM` | `5` | int | Параллельные вызовы инструментов внутри одного батча модели, то есть на один чат. |
| `TOOL_CALL_GLOBAL_PARALLELISM` | `20` | int | Общий потолок параллельного выполнения инструментов на весь процесс. Не даёт одному активному чату забрать все слоты и одновременно ограничивает суммарную нагрузку. |

### Изображения, vision, TTS, транскрипция

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `ENABLE_IMAGE_GENERATION` | `true` | bool | Включить генерацию изображений и команду `/image`. |
| `IMAGE_MODEL` | `llmgateway/ai-klein-generation` | csv strings | Список моделей генерации. Используется первая запись. |
| `IMAGE_QUALITY` | `standard` | string | `standard` или `hd`. |
| `IMAGE_STYLE` | `vivid` | string | `vivid` или `natural`. |
| `IMAGE_SIZE` | `512x512` | string | Размер, например `1024x1024`. |
| `IMAGE_FORMAT` | `photo` | string | `photo` или `document`. |
| `ENABLE_VISION` | `true` | bool | Включить vision над фото / image-документами. |
| `VISION_MODEL` | `llmgateway/big_context` | csv strings | Список vision-моделей. Используется первая запись. |
| `VISION_PROMPT` | `What is in this image` | string | Дефолтная инструкция для vision. |
| `VISION_DETAIL` | `auto` | string | `low`, `high` или `auto`. |
| `VISION_MAX_TOKENS` | `1000` | int | Лимит токенов для vision-ответа. |
| `ENABLE_VISION_FOLLOW_UP_QUESTIONS` | `true` | bool | Разрешить follow-up-вопросы по последнему изображению. |
| `ENABLE_TRANSCRIPTION` | `true` | bool | Включить транскрипцию голосовых / аудио / видео. |
| `TRANSCRIPTION_MODEL` | `llmgateway/whisper-large-v3` | csv strings | Список моделей транскрипции. Используется первая запись. |
| `ENABLE_TTS_GENERATION` | `true` | bool | Включить команду `/tts` и TTS-плагины. |
| `TTS_MODEL` | `llmgateway/silero-tts` | csv strings | Список TTS-моделей. Используется первая запись. |
| `TTS_VOICE` | `kseniya` | string | Голос. |
| `TTS_RESPONSE_FORMAT` | `wav` | string | Формат аудио на выходе (`wav`, `mp3`, …). |
| `VOICE_REPLY_WITH_TRANSCRIPT_ONLY` | `false` | bool | Отвечать на голосовое только транскриптом. |
| `VOICE_REPLY_PROMPTS` | `` | список через `;` | Триггер-фразы, форсирующие путь голосового ответа. |
| `ASSEMBLYAI_API_KEY` | `` | string | Опциональный AssemblyAI-ключ для путей транскрипции. |

### Сессии, разговоры, поведение

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `MAX_SESSIONS` | `5` | int | Максимум именованных сессий на пользователя. Старые удаляются inline при создании новой сессии. |
| `BOT_LANGUAGE` | `en` | string | Язык UI бота (`en`, `ru`, …). |
| `AUTO_CHAT_MODES` | `false` | bool | Выбирать режим по первому сообщению, если пользователь ещё не выбрал его вручную. |
| `SESSION_LOG_ENABLED` | `false` | bool | Писать на диск подробные события каждого запроса, включая промпты и данные инструментов. По умолчанию выключено. |
| `SESSION_LOG_DIR` | `./log` | path | Базовый каталог логов сессий; по подкаталогу на `user_id`, события сессии в JSONL плюс `<session_id>.summary.json`. |
| `SESSION_LOG_MAX_BYTES` | `10485760` | int | Ротировать JSONL-файл сессии перед записью, если новая строка превысит этот размер. `0` отключает ротацию. |
| `SESSION_LOG_RETENTION_DAYS` | `30` | int | Удалять JSONL/summary-файлы сессий старше указанного числа дней. `0` отключает очистку. |
| `SESSION_LOG_OTEL_ENDPOINT` | `` | url | Endpoint OTLP/gRPC-коллектора для экспорта тех же трасс сессий поверх JSONL-файлов, например `http://localhost:4317`. Пустое значение (по умолчанию) означает, что пакеты `opentelemetry-*` вообще не импортируются. Требует `SESSION_LOG_ENABLED=true` и пакетов `opentelemetry-*`, которые `requirements.txt` намеренно не ставит (команда установки указана там же). |
| `SESSION_LOG_OTEL_SERVICE_NAME` | `chatgpt-telegram-bot` | string | Атрибут ресурса `service.name` у экспортируемых span'ов. |
| `SESSION_LOG_OTEL_INSECURE` | `true` | bool | Использовать незашифрованный gRPC-канал до коллектора. Для TLS-endpoint'а поставьте `false`. |
| `BOT_DATA_DIR` | `<repo>/data` | path | Runtime-корень данных для HTML/file delivery и data-файлов code-interpreter (лежат в подпапке `codeinterpreter/`, старые удаляются). Относительные значения резолвятся от корня репозитория. |
| `BOT_OUTPUT_DIR` | `<repo>/output` | path | Runtime-корень output для сгенерированных HTML-отчётов. Относительные значения резолвятся от корня репозитория. |
| `BOT_PLOTS_DIR` | `<BOT_OUTPUT_DIR>/plots` | path | Runtime-корень plot/artifact файлов, которые сканирует HTML-генерация. Относительные значения резолвятся от корня репозитория. |

### Бюджеты и тарификация

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `BUDGET_PERIOD` | `monthly` | string | `daily`, `weekly`, `monthly` или `total`. |
| `USER_BUDGETS` | `*` | csv / `*` | Лимит на пользователя. `*` снимает лимит. |
| `GUEST_BUDGET` | `100.0` | float | Общий бюджет для участников группы, допущенных только через `ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER` (сами не входят в `ALLOWED_TELEGRAM_USER_IDS`). Не используется при `false`. |
| `TOKEN_PRICE` | `0.002` | float | USD за 1K токенов. Применяется к любой модели, которой нет в `MODEL_TOKEN_PRICES`. |
| `MODEL_TOKEN_PRICES` | `` | csv `model=in:out` | Цены по моделям в USD за 1K токенов, prompt и completion тарифицируются отдельно, например `llmgateway/high=0.005:0.015`. Некорректные и отрицательные записи пропускаются с warning'ом. По умолчанию пусто: модели в репозитории — алиасы gateway, их реальные цены зависят от конкретной установки. |
| `IMAGE_PRICES` | `0.016,0.018,0.02` | csv float | Стоимость для разных размеров (small / medium / large). |
| `TTS_PRICES` | `0.015,0.030` | csv float | Тарифы TTS. |
| `TRANSCRIPTION_PRICE` | `0.006` | float | USD за минуту. |
| `VISION_TOKEN_PRICE` | `0.01` | float | USD за 1K vision-токенов. |

### Плагины и хранилище

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `PLUGINS` | `` | csv | Опциональный allow-list имён плагинов (имя файла без `.py` или имя каталога пакета, например `agent_tools`). Пустой / не задан — грузятся все плагины из `bot/plugins`. Старое имя `skills` по-прежнему принимается как устаревший синоним `agent_tools`: оно включает весь плагин `agent_tools` и пишет WARNING (`LEGACY_PLUGIN_ALIASES` в `bot/plugin_manager.py`). Тот же синоним действует и в `tools:` файла `bot/chat_modes.yml`. |
| `PLUGIN_STRICT_VALIDATION` | `false` | bool | Если `true`, дублирующиеся имена функций между плагинами роняют старт; если `false` — лог + пропуск второй регистрации. |
| `PLUGIN_STORAGE_ROOT` | `<repo>/data` | path | Корень состояния плагинов (skills workdir, висящие вопросы агента, MCP-конфиг, …). Создаётся при старте. |
| `PLUGIN_MENU_PAGE_SIZE` | `8` | int | Размер страницы для меню `/plugins`. |

### Agent tools / субагенты

Плагин `agent_tools` хранит ряд жёстких лимитов прямо в коде; они не
конфигурируются через env, кроме указанных ниже. См.
[`bot/plugins/agent_tools/__init__.py`](bot/plugins/agent_tools/__init__.py).

| Параметр | Значение | Тип | Источник |
|---|---|---|---|
| `SUBAGENT_DEFAULT_TOOL_ROUNDS` | `20` | int (env) | Число tool-раундов на субагента по умолчанию, если `max_rounds` не передан; кламп в диапазон `10`–`50`. |
| `MAX_SUBAGENTS` | `50` | константа | Максимум субагентов на один `run_subagents`; лишние ждут в очереди. |
| `SUBAGENT_GROUP_PARALLELISM` | `5` | int (env) | Сколько субагентов одного вызова работает одновременно (`1`–`50`). |
| `SUBAGENT_GLOBAL_PARALLELISM` | `10` | int (env) | Сколько субагентов из очереди работает одновременно во всём плагине (`1`–`100`). |
| `MAX_PENDING_SUBAGENTS` | `200` | константа | Максимум незаконченных субагентов во всём плагине. |
| `MIN_SUBAGENT_TOOL_ROUNDS` / `MAX_SUBAGENT_TOOL_ROUNDS` | `10` / `50` | константа | Лимит tool-раундов на субагента, кламп в этот диапазон. |
| `DELIVERY_DEDUP_WINDOW_SECONDS` | `60` | константа | Окно идемпотентности для `deliver_to_user`. |
| `DELIVERY_MAX_ARTIFACT_BYTES` | `49 МиБ` | константа | Жёсткий потолок на артефакты в `deliver_to_user`. |
| `TASKS_TTL_SECONDS` | `2 дня` | константа | TTL, после которого задачи плана удаляются. |
| `SUBAGENT_BLOCKED_FUNCTIONS` | self-protection-инструменты | константа | Какие инструменты субагент вызвать не может: управление планом / чекпоинтом / goal runs, `agent_tools.run_subagents`, `…ask_telegram_user`, `…cancel_pending_question`, `…deliver_to_user`, а также инструменты установки/создания скилов, `run_skill_agent` и прогресса скилов (полный набор — в `bot/plugins/agent_tools/__init__.py`). |

### Плагин Skills

Скилы — часть плагина `agent_tools` (`bot/plugins/agent_tools/skills_*.py`);
инструменты называются `agent_tools.<tool>`.

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `SKILLS_DIR` | `<storage_root>/skills` | path | Папка, в которой ищутся `SKILL.md`. |
| `SKILLS_WORKDIR` | `<storage_root>/skill_workdir` | path | Рабочая директория для скриптов скилов. |
| `SKILLS_ALLOW_SCRIPTS` | `false` | bool | Включить `agent_tools.run_skill_script`. |
| `SKILLS_ALLOW_INSTALLS` | `true` | bool | Включить `agent_tools.create_skill`. На установку больше не влияет: бот не умеет устанавливать скилы. |
| `SKILLS_INSTALL_ADMIN_USER_IDS` | `*` | csv | User ID, которым разрешено создавать новые скилы. `*` — всем пользователям. |
| `SKILLS_SCRIPT_OUTPUT_MAX_CHARS` | `12000` | int | Максимум символов вывода скрипта. |
| `SKILLS_SCRIPT_INTERIM_AFTER_SECONDS` | `20` | int | После скольких секунд бот шлёт «всё ещё работаю». |
| `SKILLS_WORKDIR_TTL_DAYS` | `7` | int | Возраст в днях, после которого старые рабочие каталоги скилов очищаются. |
| `SKILLS_AUDIT_MAX_BYTES` | `5000000` | int | Ротировать журнал аудита скилов (`skills_audit.jsonl`), когда он превысит этот размер. |
| `SKILLS_AUDIT_BACKUP_COUNT` | `2` | int | Сколько ротированных копий журнала аудита хранить. |
| `SKILLS_SCRIPT_ADMIN_USER_IDS` | `*` | csv | User ID, которым разрешено запускать скрипты. `*` (по умолчанию) — всем, поэтому при включении `SKILLS_ALLOW_SCRIPTS` задай явные ID. |

> **Безопасность.** Скрипты скилов запускаются с правами процесса бота.
> Включай `SKILLS_ALLOW_SCRIPTS=true` только с доверенными скилами и
> доверенными операторами.
> У бота нет инструментов для поиска и установки скилов, и настройкой их не
> включить; он может только создать свой скил после подтверждения в Telegram.
> Готовый скил добавляй вручную: проверь его файлы и скопируй папку с
> `SKILL.md` в `SKILLS_DIR` на сервере. Это не песочница: при включённом плагине
> `terminal` модель всё ещё может записать туда файлы.

### Плагин MCP

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `MCP_SERVERS_ALLOWED_USERS` | `*` | csv | User ID, которым разрешено пользоваться MCP-серверами. |
| `DEFAULT_MCP_SERVERS` | `` | csv | Пары `name:url` через запятую, регистрируются при старте. |
| `MCP_REQUEST_TIMEOUT` | `30` | int | Таймаут одного запроса в секундах. |

> Плагин гейтится через `PLUGINS=mcp_server`, отдельного enable-флага нет.

### Hindsight (долговременная память)

Hindsight включается автоматически, когда заданы оба
`HINDSIGHT_BASE_URL` и `HINDSIGHT_API_TOKEN`.

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `HINDSIGHT_BASE_URL` | `` | url | Base URL сервиса Hindsight. |
| `HINDSIGHT_API_TOKEN` | `` | string | API-токен Hindsight. |
| `HINDSIGHT_NAMESPACE` | `default` | string | Namespace в Hindsight. |
| `HINDSIGHT_BANK_PREFIX` | `telegram-` | string | Префикс для имени банка памяти `telegram-<user_id>`. |
| `HINDSIGHT_AUTO_RECALL` | `true` | bool | Recall на первом сообщении сессии. |
| `HINDSIGHT_AUTO_SAVE` | `true` | bool | Запускать извлечение фактов + retain при удалении сессии. |
| `HINDSIGHT_RECALL_BUDGET` | `mid` | string | `low`, `mid` или `high`. |
| `HINDSIGHT_RECALL_MAX_TOKENS` | `4096` | int | Максимум токенов, которые подмешиваются из recall. |
| `HINDSIGHT_MEMORY_TYPES` | `world,experience` | csv | Типы памяти, которые надо recall’ить. |
| `HINDSIGHT_ASYNC_STORE` | `true` | bool | Запускать retain в фоне. |
| `HINDSIGHT_TIMEOUT` | `30` | float | Таймаут одного запроса в секундах. |
| `HINDSIGHT_MAX_AUTO_SAVE_ITEMS` | `5` | int | Максимум фактов, сохраняемых на удаление сессии. |
| `HINDSIGHT_DREAM_ENABLED` | `false` | bool | Включить локальный журнал событий памяти и фоновый dream-воркер, извлекающий из него кандидатов в память. |
| `HINDSIGHT_DREAM_INTERVAL_SECONDS` | `600` | int | Интервал фонового dream-воркера. |
| `HINDSIGHT_DREAM_MAX_EVENTS` | `50` | int | Максимум новых локальных событий памяти за один прогон dream. |
| `HINDSIGHT_DREAM_MAX_EVENT_CHARS` | `1000` | int | Максимум символов превью, сохраняемых на одно событие памяти. |
| `HINDSIGHT_DREAM_MAX_DOCUMENTS` | `5` | int | Максимум документов-кандидатов, создаваемых за один прогон dream. |
| `HINDSIGHT_DYNAMIC_RECALL` | `false` | bool | Добавлять эфемерный recall под конкретный запрос — после того, как базовая память в сессии уже есть. |
| `HINDSIGHT_DYNAMIC_RECALL_MAX_TOKENS` | `1024` | int | Максимум токенов для динамического recall. |
| `HINDSIGHT_RETRIEVAL_GATE_ENABLED` | `true` | bool | Спрашивать лёгкую модель, нужна ли долговременная память на этом ходу, пропуская recall для приветствий, благодарностей и вопросов, на которые отвечает текущий чат. Fail-open: любая ошибка гейта трактуется как «делать recall». Задайте `LIGHT_MODEL`, иначе гейт падает на `OPENAI_MODEL` и тратит больше, чем экономит. |
| `HINDSIGHT_RETRIEVAL_GATE_TIMEOUT_SECONDS` | `5.0` | float | Таймаут вызова гейта; по истечении recall выполняется. |
| `HINDSIGHT_RETRIEVAL_GATE_MAX_TOKENS` | `600` | int | Лимит выходных токенов для JSON-вердикта гейта. |
| `HINDSIGHT_BURST_ENABLED` | `true` | bool | Сбрасывать накопленные ходы в retain-задачу посреди сессии, не дожидаясь удаления сессии. |
| `HINDSIGHT_BURST_MAX_TURNS` | `10` | int | Число ходов, при котором срабатывает burst-сброс. |
| `HINDSIGHT_BURST_QUIET_SECONDS` | `180` | float | Время тишины после последнего хода, при котором срабатывает burst-сброс. |
| `HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED` | `false` | bool | Пускать ходы по расписанию (`agent_cron`) в memory-хуки (извлекаются отдельно от живых ходов). По умолчанию выключено: cron-ходы в память не попадают. |

### Ключи отдельных плагинов

Используются конкретными плагинами и нужны только если соответствующий
плагин включён в `PLUGINS`.

| Переменная | Плагин | Назначение |
|---|---|---|
| `WOLFRAM_APP_ID` | `wolfram_alpha` | App ID WolframAlpha. |
| `TMDB_API_KEY` | `movie_info` | Ключ TMDb. |
| `EDAMAM_APP_ID`, `EDAMAM_APP_KEY` | `chief` | Edamam (рецепты). |
| `ANYTHINGLLM_BASE_URL`, `ANYTHINGLLM_API_KEY` | `text_document_qa` | API workspace AnythingLLM. |
| `ANYTHINGLLM_TIMEOUT` (`120`) | `text_document_qa` | Таймаут запроса в секундах. |
| `ANYTHINGLLM_CHAT_MODE` (`query`) | `text_document_qa` | Chat-mode, передаваемый в AnythingLLM. |
| `ANYTHINGLLM_TOP_N` (`6`) | `text_document_qa` | Top-N результатов поиска. |
| `ANYTHINGLLM_SIMILARITY_THRESHOLD` (`0.25`) | `text_document_qa` | Порог сходства. |
| `ANYTHINGLLM_VECTOR_SEARCH_MODE` (`rerank`) | `text_document_qa` | Режим поиска. |
| `ANYTHINGLLM_WORKSPACE_PREFIX` (`telegram-chat`) | `text_document_qa` | Один workspace на чат, имя начинается с этого префикса. |
| `CODEINTERPRETER_MAX_DOWNLOAD_BYTES` (`50000000`) | `codeinterpreter` | Максимальный размер файла с данными, скачиваемого для песочницы. |
| `CODEINTERPRETER_SUBPROCESS_OUTPUT_BYTES` (`65536`) | `codeinterpreter` | Максимум байт stdout/stderr, захватываемых у подпроцесса с кодом. |
| `CODEINTERPRETER_MAX_RESULT_CHARS` (`16000`) | `codeinterpreter` | Максимум символов результата, возвращаемого модели. |
| `CODEINTERPRETER_ARTIFACT_TTL_SECONDS` (`86400`) | `codeinterpreter` | Сколько хранятся сгенерированные артефакты. |

### Настройка БД

SQLite-слой настраивается через env. См.
[`bot/database.py`](bot/database.py).

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `DB_PATH` | `bot/user_data.db` | path | Файл SQLite. |
| `SQLITE_TIMEOUT` | `5.0` | float | Таймаут открытия соединения в секундах. |
| `SQLITE_JOURNAL_MODE` | `WAL` | string | Журнальный режим, выставляется на каждое новое соединение. |
| `SQLITE_BUSY_TIMEOUT_MS` | `5000` | int | Значение `PRAGMA busy_timeout`. |
| `DB_OP_LOCK_TIMEOUT_SECONDS` | `15.0` | float | Сколько секунд ждать внутреннюю блокировку `Database._op_lock`, прежде чем выбросить `DatabaseLockTimeoutError` — например, если её держит зависший `DbHandle.transaction()`. |

### Терминальный плагин

| Переменная | По умолчанию | Тип | Назначение |
|---|---|---|---|
| `TERMINAL_APPROVAL_MODE` | `block` | string | Что делать, если команда попала под правило `require_approval`: `block` отказывает (ручное подтверждение ещё не реализовано), `allow` разрешает выполнение. Нераспознанное значение откатывается к `block` с предупреждением в лог. |
| `TERMINAL_OUTPUT_BYTE_LIMIT` | `102400` | int | Максимум байт stdout+stderr команды, сохраняемых за один вызов; минимум — `1024`. |
| `TERMINAL_COMMAND_POLICY` | `` | JSON | Дополнительные правила allow/deny/require_approval поверх встроенных по умолчанию. Формат JSON — см. закомментированный пример в [`.env.example`](.env.example); при невалидном JSON/регулярке/значении решения используются встроенные правила, в лог пишется предупреждение. |
| `TERMINAL_VENV` | `` | path | Отдельное окружение Python для терминала (таблицы, документы, PDF, картинки, графики, разбор HTML; список — [`requirements-terminal.txt`](requirements-terminal.txt)). Его `bin` ставится первым в `PATH` команды, поэтому `pip install` не трогает окружение бота. Пусто: команды работают с `PATH` бота. Относительный путь считается от корня репозитория. В Docker-образе уже задано. |

> Плагин загружается по умолчанию, если `PLUGINS` не задан. Если `PLUGINS`
> используется как allow-list, добавьте туда `terminal`.

Чтобы включить `TERMINAL_VENV`, соблюдайте порядок (нужен `uv`; для `pdf2image`
ещё системный пакет `poppler-utils`):

1. От пользователя, под которым работает служба бота, выполните
   `sh scripts/setup-terminal-venv.sh [каталог]` (по умолчанию `.venv-terminal`
   в репозитории).
2. Только после этого задайте в `TERMINAL_VENV` путь, который напечатал скрипт, и
   перезапустите бота. Если переменная указывает на каталог без `bin/python`,
   терминал отвечает ошибкой на любую команду.

**Правило путей.** Команда терминала может читать, запускать и изменять файлы в
каталоге репозитория бота и в `/tmp`; системные каталоги (`/usr`, `/bin`, `/lib`
и подобные) доступны только для чтения и запуска; `.env`, `.env.*` (кроме
`.env.example`) и база бота закрыты везде. На остальные пути приходит отказ со
списком доступного, в том числе на каталоги, вынесенные настройками за пределы
репозитория (например, `SKILLS_DIR` или `PLUGIN_STORAGE_ROOT`). Это защита от
случайностей, а **не песочница**; подробности в
[`docs/agents/security.md`](docs/agents/security.md).

### Устаревшие переменные

| Переменная | Замена |
|---|---|
| `MONTHLY_USER_BUDGETS` | `USER_BUDGETS` + `BUDGET_PERIOD=monthly`. |
| `MONTHLY_GUEST_BUDGET` | `GUEST_BUDGET` + `BUDGET_PERIOD=monthly`. |

Обе всё ещё работают (читаются как fallback), но при старте логируется
deprecation warning.

---

## Telegram UX

### Слэш-команды

Регистрируются в [`bot/telegram_bot.py`](bot/telegram_bot.py)
`post_init()`. Финальный список команд, видимый в клиентах Telegram,
выставляется через `Bot.set_my_commands()`.

| Команда | Скоуп | Назначение |
|---|---|---|
| `/start`, `/help` | приват + группы | Показать справку. |
| `/sessions`, `/reset` | приват + группы | Открыть меню диалогов. Если после запроса на удаление история изменилась, бот заново попросит подтвердить удаление. |
| `/tasks` | приват + группы | Показать ваши задачи и напоминания в этом чате. Можно отдельно посмотреть выполняющиеся, ожидающие, запланированные и требующие ответа задачи. |
| `/stats` | приват + группы | В личке — сводка расходов с кнопками подробной статистики и параметров диалога. В группе — только сведения о текущем групповом диалоге. |
| `/resend` | приват + группы | Повторить свой последний запрос в текущем диалоге. Это новый запрос к модели. Если готовый ответ не дошёл, кнопка «Повторить отправку» отправляет сохранённый текст без новой генерации, пока он доступен в памяти бота. |
| `/plugins` | приват + группы | Открыть пагинированное меню плагинов (команды + кнопки). |
| `/settings` | приват + группы | Открыть пользовательские настройки: язык, TTS-модель/голос, переключатели плагинов и скилов. |
| `/image <prompt>` | приват + группы | Сгенерировать изображение (только при `ENABLE_IMAGE_GENERATION=true`). |
| `/tts <text>` | приват + группы | Синтезировать речь (только при `ENABLE_TTS_GENERATION=true`). |
| `/chat <prompt>` | только группы | Явно адресовать бота в групповом чате. |

Плагины могут регистрировать слэш-команды, обработчики кнопок, message-фильтры,
pre-chat prompt handlers и секции `/help` через plugin contract. Команды с
`add_to_menu=True` также показываются в меню `/plugins`. Плагин
`text_document_qa`, если включён, добавляет `/rag` как единственную UX-команду
RAG.

### Inline-меню

| Меню | Pattern | Назначение |
|---|---|---|
| Меню сессий | `^session` | Кнопки: preview активной, новая сессия, switch, delete, change mode, export, close. |
| Picker режима | `^prompt`, `^promptgroup`, `^promptback` | Двухуровневый выбор (группа → режим), запускается из меню сессий. |
| Меню плагинов | `^pluginmenu:` | Пагинированный список плагинов → их команд. Команда либо запускается сразу, либо запрашивает аргументы через force-reply, который ловит `handle_plugin_menu_args_reply()`. |
| Меню настроек | `^settings` | Пользовательские настройки. TTS-модель и голос загружаются из API; переключатели плагинов и скилов отключают доступ только для этого пользователя. |
| Inline-query response | `^gpt:` | Одна кнопка в результате inline-query, асинхронно подтягивает ответ. |

### Обработчики медиа

Бот регистрирует встроенные tail-фильтры и позволяет включённым плагинам
регистрировать свои message-фильтры до catch-all текстового обработчика:

| Фильтр | Хендлер | Поведение |
|---|---|---|
| `filters.PHOTO`, `filters.Document.IMAGE` | `vision()` | Vision над изображением или роутинг в image-edit, если намерение совпадает. |
| `filters.AUDIO`, `filters.VOICE`, `filters.Document.AUDIO`, `filters.VIDEO`, `filters.VIDEO_NOTE`, `filters.Document.VIDEO` | `transcribe()` | Транскрипция (для видео извлекается аудио). Учитывает `IGNORE_GROUP_TRANSCRIPTIONS`. |
| `filters.Document.*` (txt, doc, docx, pdf, rtf, odt, md) | handler, зарегистрированный плагином | `text_document_qa` регистрирует загрузку документов, когда плагин включён. |
| `filters.REPLY & filters.TEXT` | `handle_plugin_menu_args_reply()` | Ловит ответы на force-reply-промпты плагинов; остальные reply передаёт в `prompt()`. Reply на non-image документы скачивает файл во временный локальный путь для tool-based редактирования / анализа. |
| `filters.TEXT & ~filters.COMMAND & ~filters.REPLY` | `prompt()` | Catch-all обработчик нереплайного текста. |

### Inline-режим

Введите `@<bot> вопрос` и нажмите кнопку ответа. Бот обрабатывает вопрос отдельно от личной переписки, файлов и долгосрочной памяти. Если ответ не помещается в сообщение, бот помечает его как обрезанный. Если кнопка устарела, исходный вопрос остаётся на месте.

### Известные ограничения

- Если самый первый чанк ответа при стриминге длиннее 4096 символов, хвостовое сообщение
  отправляется без `reply_to_message_id`..
- Ветка потоковой отправки rich-drafts (`sendRichMessage`/`sendRichMessageDraft`,
  `bot/telegram_rich.py`) — это **режим по умолчанию** для приватных чатов
  (`TELEGRAM_RICH_MESSAGES=auto` вместе с `TELEGRAM_RICH_DRAFTS=true`), и переработка стриминга
  её не касалась: это другой транспорт со своим лимитом (32768 байт,
  `MAX_RICH_MARKDOWN_BYTES`) и своей обработкой ошибок. При сбое отправки режим
  `TELEGRAM_RICH_MESSAGES=required` пробрасывает исключение и обрывает ответ; режим `auto`
  ошибку поглощает и переключается на легаси-редактирование, но повторно публикует текст только
  если черновик ещё не был отправлен — уже отправленный черновик может остаться с устаревшим
  содержимым (`bot/telegram_bot.py`). Учтите также, что большинство тестов стриминга
  настроены на легаси-режим, поэтому эта ветка покрыта слабо.

---

## Сессии и чат-режимы

Состояние разговора хранится в SQLite. Пользователь может держать до
`MAX_SESSIONS` именованных сессий; в каждой:

- активный системный промпт,
- сообщения user / assistant,
- любой Hindsight-контекст, подмешанный в эту сессию,
- счётчик user-сообщений (`message_count`).

Жизненный цикл сессии:

1. Новые сессии создаются автоматически на первом промпте или из меню
   сессий.
2. При достижении лимита самые старые сессии удаляются inline до создания
   новой.
3. Сессии можно переименовывать; долгие сессии получают авто-имя через
   light-модель.
4. Удаление сессии триггерит Hindsight auto-save (если настроен) — меню
   закрывается сразу, а извлечение и retain бегут в фоне.

**Чат-режимы** определены в [`bot/chat_modes.yml`](bot/chat_modes.yml) и
загружаются через [`bot/chat_modes_registry.py`](bot/chat_modes_registry.py).
В каждом режиме указаны:

- отображаемое имя (с эмодзи),
- системный промпт,
- список `tools` (plugin ID или `["All"]`),
- температура,
- опциональная группа для пикера.

`OpenAIHelper` валидирует `tools` против набора загруженных плагинов
при инициализации; отсутствующие имена логируются. Когда готовится запрос,
активный режим ограничивает `allowed_plugins` (по умолчанию `["All"]`,
если режим не задаёт `tools`). Wiring — в `OpenAIHelper.resolve_allowed_plugins()` в `bot/openai_helper.py`.
Если системный промпт сессии указывает на чат-режим, которого реестр больше не
знает (например, режим удалён из `chat_modes.yml`), бот один раз за сессию пишет
WARNING и отключает для этой сессии все плагины, объявляющие `dangerous_tools`
(`terminal`, `codeinterpreter`, `agent_cron`, `mcp_server`, `agent_tools`, …);
остальные остаются доступны, пока пользователь не выберет допустимый режим.
Пользовательские отключения плагинов из `/settings` применяются после allow-list
чат-режима, то есть могут только сузить набор доступных tools.

Текущий каталог чат-режимов сгруппирован так:

- **1. Основные**: `assistant`, `skills_agent` (агент skills; заменил прежний
  режим улучшения текста).
- **2. Диалог и обучение**: `school_tutor`, `english_tutor`, `psychologist`.

Имена в `tools` должны совпадать с **plugin ID** (имена файлов без `.py` или
имена каталогов пакетов), а не с человекочитаемыми именами из `get_source_name()`.
Устаревшее имя `skills` в `tools:` режима по-прежнему работает как синоним
`agent_tools` (включает весь плагин и пишет WARNING).

---

## Каталог плагинов

Плагины живут в `bot/plugins/` и наследуются от
[`bot.plugins.plugin.Plugin`](bot/plugins/plugin.py). Каждый объявляет:

- `plugin_id` (стабильный ID; по умолчанию — имя файла без `.py`),
- `function_prefix` (неймспейс инструментов; по умолчанию равен `plugin_id`),
- `get_source_name()` (отображаемое имя),
- `get_spec()` (список OpenAI-совместимых function-спеков),
- async `execute(function_name, helper, **kwargs)`.

`PluginManager.get_functions_specs()` пробрасывает каждый спек в
`<function_prefix>.<name>`. Аргументы tool-call’ов валидируются по
JSON-Schema до выполнения; чат-режимы могут дополнительно сужать набор.

Включи плагины через allow-list `PLUGINS`:

```env
PLUGINS=ddg_web_search,ddg_image_search,auto_tts,\
website_content,stable_diffusion,\
reminders,show_me_diagrams,chief,vkusvill,codeinterpreter,\
mcp_server,text_document_qa,hindsight_memory,terminal,agent_tools,\
agent_cron,web_research,file_recognition
```

### Веб и поиск

| Плагин | Инструменты | Заметки |
|---|---|---|
| `ddg_web_search` | `web_search` | Gateway-поиск (`llmgateway/web-search`), поддержка hint’а языка. |
| `ddg_image_search` | `search_images` | Gateway image-search. |
| `website_content` | `website_content` | Gateway-ридер страниц (`llmgateway/web-read`); YouTube тоже идёт через gateway. |
| `web_research` | `research_articles` | Многошаговое исследование; light-модель выбирает `web-research` или `web-deep-research`. |
| `webshot` | `screenshot_website` | Скриншоты через thum.io. |

### Изображения, видео, речь

| Плагин | Инструменты | Заметки |
|---|---|---|
| `stable_diffusion` | `stable_diffusion`, `edit_image`, `inspect_image` | Gateway-генерация, edit и осмотр изображений (Klein). |
| `auto_tts` | `text_to_speech` | Авто-TTS для ответов (через OpenAI-совместимое audio API). |

### Знания и данные

| Плагин | Инструменты | Заметки |
|---|---|---|
| `wolfram_alpha` | `answer_with_wolfram_alpha` | Нужен `WOLFRAM_APP_ID`; без него инструментов не экспонирует. |
| `weather` | `get_current_weather`, `get_forecast_weather` | Open Meteo. |
| `pravo_gov_ru_api` | `search_documents` | Поиск правовых актов на publication.pravo.gov.ru; API-ключ не нужен. |
| `movie_info` | `get_new_movies`, `get_movie_recommendations` | TMDb; нужен `TMDB_API_KEY`; без него инструментов не экспонирует. |

### Документы

| Плагин | Инструменты | Заметки |
|---|---|---|
| `text_document_qa` | `upload_document`, `ask_question`, `ask_workspace`, `list_documents`, `delete_document`, `set_rag_mode`, `get_rag_status` | Один workspace AnythingLLM на чат; `/rag` открывает UX RAG-режима. |
| `file_recognition` | `transcribe_audio`, `recognize_pdf` | Речь из аудио- и видеофайлов (`TRANSCRIPTION_MODEL`, нужен `ffmpeg`) и распознавание сканов PDF (`llmgateway/pdf-converter`). |

`/rag` открывает меню RAG-режима для текущего чата: статус, количество
документов, кнопку списка документов и переключатель включить/выключить.
Переключатель хранится в SQLite как настройка чата. Когда режим включён,
обычные текстовые сообщения в этом Telegram-чате отвечаются через AnythingLLM
workspace этого чата вместо стандартного assistant flow. Загрузка
поддерживаемого документа всегда добавляет его в тот же workspace; выключение
RAG в меню `/rag` возвращает текстовые сообщения к обычному режиму. RAG никогда не
«проглатывает» сообщение, на которое не может ответить: если AnythingLLM не настроен,
в чате нет загруженных документов или запрос к workspace упал / выбросил исключение,
текст уходит в обычный assistant flow (а включение RAG при ненастроенном AnythingLLM
отклоняется).

### Агент / автоматизация / система

| Плагин | Инструменты | Заметки |
|---|---|---|
| `agent_tools` | `manage_plan_tasks`, `update_working_checkpoint`, `ask_telegram_user`, `cancel_pending_question`, `deliver_to_user`, `run_subagents`, `manage_subagents`, `manage_goal_runs`, а также инструменты skills: `list_skills`, `get_skill`, `get_skill_reference`, `get_skill_resource`, `create_skill`, `get_skill_status`, `list_active_skills`, `activate_skill`, `deactivate_skill`, `update_skill_progress`, `record_skill_reflection`, `run_skill_script`, `run_skill_agent` | Один плагин (бывшие `agent_tools` + `skills`). См. [Рантайм агентов](#рантайм-агентов--субагентов) и [Рантайм skills](#рантайм-skills); `/background` запускает фоновые agent jobs с доставкой в тот же чат. |
| `agent_cron` | `create_cron_job`, `suggest_cron_job` | Отдельные scheduled agent tasks через `/cron add <schedule> \| <prompt>`, list/pause/resume/run/remove и предложения задач (`/cron suggestions on\|off`). |
| `mcp_server` | `register_mcp_server`, `list_mcp_servers`, `remove_mcp_server`, а также динамические инструменты зарегистрированных серверов | См. [Интеграция с MCP](#интеграция-с-mcp). |
| `hindsight_memory` | `recall`, `list_memories`, `stats` | Ручная инспекция Hindsight; `/memory` показывает статус, поиск, отчёт, экспорт и очистку, когда Hindsight настроен. |
| `terminal` | `terminal` | Прямой shell; пара к `agent_tools.run_skill_script`. |
| `codeinterpreter` | `deep_analysis` | Python с pandas / numpy / matplotlib / plotly. Выполняется в песочнице bubblewrap (`bwrap`) — без сети и без доступа к файлам бота, — если `bwrap` установлен и работает; иначе выполняется **без изоляции** и пишет WARNING (см. [Требования](#требования)). |
| `show_me_diagrams` | `generate_diagram` | Диаграммы PlantUML; нужны Java, Graphviz `dot` и `bot/plugins/plantuml.jar`. |
| `chief` | `get_recipe`, `plan_menu` | Рецепты и меню Edamam; нужны `EDAMAM_APP_ID` + `EDAMAM_APP_KEY`, без них инструментов не экспонирует. |
| `vkusvill` | `shops`, `products_search`, `product_details`, `product_analogs`, `products_discount`, `cart_link_create`, `recipes` | Интеграция с ВкусВиллом. |
| `reminders` | `set_reminder`, `list_reminders`, `delete_reminder` | Одноразовые и повторяющиеся напоминания в SQLite. |

Для `reminders` можно написать, например: «Напоминай каждый день в 09:00 выпить воду,
всего 10 раз» или «Напоминай раз в месяц 31 числа до 31 декабря 2030 года».
`set_reminder` принимает `repeat_frequency`: `daily`, `weekly` или `monthly`,
необязательное общее число отправок `repeat_count` (включая первую) и конечную дату
`repeat_until` в формате `YYYY-MM-DD` (включительно). Если указаны оба ограничения,
действует то, которое наступит раньше; без ограничений повторы продолжаются до удаления.
В коротком месяце используется последний день месяца, затем исходное число восстанавливается.
После простоя отправляется одно просроченное уведомление, затем выбирается ближайшая
будущая дата; после конечной даты уведомления не отправляются. В списке видны периодичность
и оставшееся число отправок. После успешной отправки одноразовая запись удаляется;
при сбое удаления она остаётся с отметкой «отправлено» и очищается позже без повторной отправки.

> **Замечание.** Имена tool-функций неймспейснутые: `ddg_web_search` объявляет
> спеку с именем `web_search`, внутри она получает каноническое имя
> `ddg_web_search.web_search`, а до модели доходит как `ddg_web_search_web_search`:
> имя для модели обязано соответствовать `^[A-Za-z0-9_-]+$`, поэтому точка
> заменяется. Два плагина с одинаковым коротким именем не сталкиваются.

---

## Рантайм агентов / субагентов

Плагин `agent_tools` накладывает на обычный function-calling-цикл петлю
субагентов, трекинг плана, идемпотентную доставку артефактов и структурный
механизм «спросить пользователя».

Ключевые инструменты:

- **`run_subagents`** — принимает до 50 задач за вызов. Они встают в очередь, и
  одновременно работает лишь несколько (см. настройки параллельности выше).
  Каждый субагент идёт по собственному tool-циклу с `max_rounds`, заклампленным в
  `[10, 50]`, и использует `bot/prompts/subagent_system.md` как системный
  промпт. Субагенты наследуют `allowed_plugins` родителя и не могут вызывать
  self-protection-инструменты из `SUBAGENT_BLOCKED_FUNCTIONS` (например,
  `run_subagents`, `ask_telegram_user`, `deliver_to_user`,
  `cancel_pending_question`, `manage_plan_tasks`, `manage_goal_runs`,
  установку/создание скилов). Финальный вывод субагента должен кратко возвращать родителю выводы, проверенные evidence, изменённые
  файлы, артефакты и оставшиеся риски. Один вызов — одна группа:
  - `token_budget` (необязательный, не меньше 10000) ограничивает токены всей группы;
  - `stop_on_error` — `critical` (по умолчанию: исчерпан бюджет токенов или провайдер
    отказал в доступе или оплате), `any` или `never`; готовые результаты сохраняются;
  - повтор такого же вызова в том же запросе присоединяется к ещё работающей группе,
    а не запускает новую;
  - токены субагентов входят в лимит токенов goal run, а отмена goal run отменяет
    его фоновые группы;
  - в каждом результате есть `executed_checks`: команды, коды завершения и итоги,
    записанные кодом, а не пересказанные субагентом;
  - фоновая группа, запущенная из хода в чате, присылает одно сообщение о завершении,
    если её не отменили и агент ещё не прочитал результаты.
- **`manage_subagents`** — `action ∈ {list, status, message, result, wait, cancel, resume}`.
  `status`, `result`, `wait` и `cancel` принимают `run_id` или `group_id` всей группы.
  `resume` продолжает законченный запуск под тем же `run_id` из сохранённой истории,
  в фоне; успешно завершённому нужно новое указание в `text`.
  Запуски хранятся в SQLite: прочитанные результаты 2 дня, непрочитанные 7. После
  перезапуска бота незаконченные запуски получают статус `interrupted`; сами они не
  перезапускаются.
- **`ask_telegram_user`** — посылает пользователю вопрос (опционально с
  вариантами в inline-кнопках, свободным текстом и мультивыбором) и приостанавливает
  текущий ход до ответа. Висящие вопросы персистятся в таблице SQLite
  `agent_pending_questions`, поэтому рестарт не теряет промпт.
- **`cancel_pending_question`** — программно закрывает висящий вопрос.
- **`deliver_to_user`** — публикует артефакт в чат пользователя
  (текст, файл, изображение, аудио, …). Плагин обеспечивает:
  - окно идемпотентности 60 секунд, ключ — scope;
  - потолок размера 49 МиБ;
  - whitelist допустимых типов артефактов и MIME.
  При `defer=true` model loop выходит коротко, артефакт доставляется без
  повторного входа в модель.
- **`manage_plan_tasks`** — единый инструмент трекинга плана для текущего
  scope с `action ∈ {add, update, list, clear}`, опциональным Definition of
  Done-контрактом (`goal`, `success_criteria`, `verification`, `constraints`)
  и DAG задач. У каждой задачи есть `id` вида `T1`, свободный `content`,
  `status` и опциональные зависимости `depends_on`. Статусы: `pending`,
  `in_progress`, `completed`, `cancelled`, `blocked`. Runtime-состояние хранится только в
  SQLite (`agent_plan_tasks` и `agent_plan_contracts`). Задачи старше
  `TASKS_TTL_SECONDS` (2 дня) удаляются при загрузке.
- **`update_working_checkpoint`** — сохраняет, показывает или очищает короткий
  рабочий чекпоинт (оперативное «черновое» состояние) текущей agent-задачи.
- **`manage_goal_runs`** — `action ∈ {start, list, status, cancel, clear}`:
  долгие фоновые goal runs для чата, запускаются с Definition of Done и явными
  лимитами по времени / токенам.

Файлы, созданные фоновой работой (`/background` jobs, goal runs и задачи
`agent_cron`), регистрируются в списке файлов сессии и получают id `F#` ровно как
файлы из обычного ответа, так что последующие ходы могут на них ссылаться. Сессия
фиксируется при старте фоновой задачи, поэтому инструменты и доставка файлов видят
одну и ту же сессию.

Telegram UX:

- `/background <prompt>` запускает фоновую задачу и присылает результат в тот же чат.
  Если бюджет исчерпан, запуск недоступен. Просматривать и отменять задачи по-прежнему можно.
- `/background list`, `/background status <job_id>`,
  `/background cancel <job_id>` и `/background clear` управляют такими jobs.

Отдельный плагин `agent_cron` отвечает за scheduled agent tasks:
`/cron add daily at 09:00 | пришли утренний бриф`, `/cron list`,
`/cron pause <job_id>`, `/cron resume <job_id>`, `/cron run <job_id>` и
`/cron remove <job_id>`. При удалении задания бот отменяет и его текущий запуск.
Модель может и сама предложить регулярную задачу: она присылает карточку с
кнопками, а задача создаётся только после нажатия пользователем кнопки создания.
`/cron suggestions off` (или кнопка на карточке) отключает предложения для вас,
`/cron suggestions on` включает снова; `AGENT_CRON_SUGGESTIONS_ENABLED=false`
отключает их для всего бота (по умолчанию `true`).

При создании задания из меню ответьте на приглашение бота или отмените ввод кнопкой. Обычные сообщения не создают заданий. Лимит расходов действует и при ручном запуске, и при запуске по расписанию.

Каждый вызов plugin tool также записывается в SQLite `tool_call_events`:
function name, owning plugin, chat/user/request id при наличии, status,
duration, текст ошибки и direct-result flag. Это операционная telemetry; она
не меняет tool result, который видит модель.

Субагентам также доступен инструмент `agent_tools.internal_publish`
(вкладывается автоматически), через который они отдают находки или
локальные файловые пути в список `published` родительского агента,
ничего не показывая пользователю.

План также рендерится в реальном времени внутри сообщения «Готовлю ответ…»,
которое бот поддерживает на всё время обработки запроса. См.
[`bot/utils.py`](bot/utils.py) — `BusyStatusMessage` принимает callable
`plan_provider`, который проксируется в
[`bot/telegram_bot.py`](bot/telegram_bot.py)
`_build_plan_status_provider()` и тянет задачи активного плагина
`agent_tools` каждые 5 секунд.

---

## Рантайм skills

Слой skills плагина `agent_tools` (`bot/plugins/agent_tools/skills_*.py`;
отдельного плагина `skills` больше нет) экспонирует локальные скилы в стиле Codex
(одна папка на скил с файлом `SKILL.md`, описывающим намерение, опциональными
скриптами и опциональными specialist-профилями `agents/*.yaml`) как инструменты,
которые модель может вызывать. Имена инструментов — `agent_tools.<tool>`. Старое имя
плагина `skills` в `PLUGINS` или в `tools:` режима — устаревший синоним `agent_tools`.

Инструменты:

- `list_skills` — посмотреть доступные скиллы или обновить каталог с диска.
  Для выбора скилла режим `skills_agent` уже получает краткий каталог.
- `get_skill` — полное содержимое `SKILL.md` одного скила.
- `get_skill_reference` / `get_skill_resource` — прочитать один markdown-референс
  или один другой ресурсный файл (шаблоны, ассеты) скила.
- `create_skill` — создание локального скилла после подтверждения пользователя в Telegram.
- `get_skill_status` / `list_active_skills` — посмотреть, какие скилы
  активны в текущей сессии.
- `activate_skill` / `deactivate_skill` — пометить скил как in-context
  для текущей сессии (используется в чат-режиме `skills_agent`).
  При активации по умолчанию возвращаются инструкции. Если вы уже прочли их
  через `get_skill`, передайте `include_instructions: false`, чтобы не получать их снова.
- `run_skill_script` — выполнить скрипт `skills/<skill>/scripts/*.py`
  (гейтится через `SKILLS_ALLOW_SCRIPTS=true` и allow-list
  `SKILLS_SCRIPT_ADMIN_USER_IDS`).
- `run_skill_agent` — лениво создать сабагента из профиля `agents/*.yaml`
  внутри скила и запустить его через раннер субагентов только тогда,
  когда модель явно решила использовать этого специалиста.
- `update_skill_progress` — записать прогресс по скилу для будущих сессий.
- `record_skill_reflection` — сохраняет предложение по улучшению после
  сбоя скила; если проверка моделью его одобрит, оно добавляется в `SKILL.md`
  как learned clarification, а в чат приходит сообщение об этом.

Watchdog обновляет typing-индикатор каждые 4 секунды, пока крутится
скрипт; через `SKILLS_SCRIPT_INTERIM_AFTER_SECONDS` (по умолчанию 20 с)
бот шлёт «всё ещё работаю».

Если включён плагин `terminal`, `terminal.terminal` — предпочтительный путь
для скриптов скилов, которым нужен реальный shell; `codeinterpreter`
оставлен под аналитические / численные задачи.

В `bot/chat_modes.yml` есть готовый чат-режим `skills_agent`, доводящий
этот сценарий до пользователя.

---

## Интеграция с MCP

Плагин `mcp_server` действует как MCP-**клиент**: подключается к одному или
нескольким удалённым MCP-серверам, забирает их каталог инструментов и
пробрасывает каждый удалённый инструмент модели под неймспейснутым ID:
удалённый инструмент называется `<server>_<tool>` и неймспейсится как любой плагинный
(`mcp_server.<server>_<tool>`).

- Авторегистрация серверов: `DEFAULT_MCP_SERVERS=name1:url1,name2:url2`.
- Доступ ограничивается `MCP_SERVERS_ALLOWED_USERS`.
- Таймаут запроса: `MCP_REQUEST_TIMEOUT`.

Примеры MCP-серверов лежат в [`examples/`](examples/) (`mcp_server_example.py`
и `mcp_stdio_server.py`) — хороший старт. Полный контракт плагина — в
[`bot/README_MCP.md`](bot/README_MCP.md).

---

## Память Hindsight

Когда настроен, Hindsight используется в двух местах:

1. **Auto-recall**: на первом сообщении сессии бот тянет релевантные
   воспоминания из банка `telegram-<user_id>` и кладёт их в контекст
   сессии так, чтобы они пережили компактизации истории.
2. **Auto-save**: при удалении сессии бот делает снапшот удаляемой сессии,
   возвращает управление Telegram и в фоне запускает извлечение фактов и
   retain (с учётом `HINDSIGHT_MAX_AUTO_SAVE_ITEMS`).

Бот накапливает сообщения отдельно для каждого автора, чата и исходной сессии.
Пока сессия ещё идёт, фоновая задача `burst_sweep` тоже сбрасывает накопленные ходы
в retain-задачу, как только набирается `HINDSIGHT_BURST_MAX_TURNS` ходов или чат
молчит `HINDSIGHT_BURST_QUIET_SECONDS` (`HINDSIGHT_BURST_ENABLED`). Ходы по расписанию
`agent_cron` попадают в память только при `HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED=true` и
извлекаются отдельно.

Извлечение фактов сознательно строгое: оно сохраняет долгоиграющие
предпочтения, текущие проекты, долгосрочные ограничения и явные «запомни это»,
но пропускает разовые edit’ы изображений, отдельные технические вопросы,
случайный поиск и секреты.

Когда `HINDSIGHT_DREAM_ENABLED=true`, плагин дополнительно ведёт локальный
журнал событий с вычищенными персональными данными и запускает фоновый
dream-воркер. Его результат сохраняется в Hindsight автоматически, без
подтверждения; если сервис недоступен, попытка повторится при следующем прогоне.

Когда `HINDSIGHT_DYNAMIC_RECALL=true`, плагин может добавить дополнительный
эфемерный блок памяти под последний запрос — но только после того, как базовая
память сессии уже есть. Динамические блоки не сохраняются в контекст сессии.

Сначала выполняется дешёвый вызов лёгкой модели, который решает, нужна ли
долговременная память на этом ходу вообще, — приветствия, благодарности и
вопросы, на которые отвечает текущий чат, полностью пропускают поход за
recall'ом. Этот гейт включён по умолчанию; чтобы делать recall безусловно,
задайте `HINDSIGHT_RETRIEVAL_GATE_ENABLED=false`. Выгоду он приносит только
при настроенном `LIGHT_MODEL` — иначе гейт падает на `OPENAI_MODEL` и тратит
дорогую модель ради экономии на дорогой модели. Гейт намеренно fail-open:
таймаут, ошибка транспорта или некорректный вердикт трактуются как «делать
recall», поэтому он не может подавить recall, который случился бы без него.

`/memory report` показывает те же воспоминания в читаемом Markdown,
сгруппированные по типам, и присылается файлом, если не помещается в одно
сообщение. Это не то же самое, что `/memory export`, который отдаёт сырой
JSON-дамп: report прогоняет каждый элемент через второй PII-фильтр и
придерживает всё, что всё ещё выглядит чувствительным, — именно его безопасно
читать и пересылать.

Плагин `hindsight_memory` (`recall`, `list_memories`, `stats`) доступен
как обычный инструмент, когда нужна ручная инспекция памяти. Когда плагин
включён и Hindsight настроен, `/memory` и Settings показывают статус,
количество воспоминаний, ручной поиск, отчёт,
экспорт и очистку.

---

## Расположение хранилища

```
.
├── bot/
│   ├── chat_modes.yml          # Каталог чат-режимов
│   ├── plugins/                # Встроенные плагины (модули и пакеты)
│   ├── prompts/
│   │   └── subagent_system.md  # Системный промпт субагентов
│   ├── user_data.db            # SQLite (сессии, история, image-refs, usage)
│   ├── …
├── data/                       # Дефолтный PLUGIN_STORAGE_ROOT
│   ├── skills/                 # Определения скилов (если не переопределён SKILLS_DIR)
│   ├── skill_workdir/          # Workdir для скриптов скилов
│   ├── session_files/          # Файлы из списка файлов сессии (id F#)
│   ├── artifacts/              # Сгенерированные артефакты по scope
│   ├── mcp_servers.json        # Зарегистрированные MCP-серверы
│   ├── reminders.json
│   ├── agent_cron_jobs.json
│   ├── agent_background_jobs.json
│   ├── document_metadata/      # Метаданные text_document_qa
│   ├── anythingllm_workspaces.json
│   └── …
├── examples/                   # Пример MCP-сервера / клиента
├── tests/                      # Основной набор pytest
├── requirements.txt
├── README.md                   # Английская версия
└── README.ru.md                # Русская версия (этот файл)
```

Оба `bot/user_data.db*` и `data/` исключены через `.gitignore`. Плагины,
которым нужно состояние, должны всегда использовать `self.storage_root`
(выдаётся `PluginManager`), а не писать прямо в `bot/plugins/`.

---

## Разработка

В `pytest.ini` выставлен `asyncio_mode = auto`. Основные тесты лежат в
`tests/`, MCP-специфичные — в `bot/tests/`.

Запустить всё:

```bash
python -m pytest -q tests/
python -m pytest -q bot/tests/
```

Полезные узкие наборы:

| Область | Тесты |
|---|---|
| Реестр плагинов / специ | `tests/test_plugin_manager.py`, `tests/test_plugin_arg_validation.py`, `tests/test_plugin_commands.py` |
| Direct-results плагинов | `tests/test_plugin_direct_results.py` |
| Контракт chat-id плагинов | `tests/test_plugin_chat_id_contract.py` |
| Регистрация хендлеров плагинов | `tests/test_plugin_handlers_registration.py`, `tests/test_plugin_menu_force_reply.py` |
| Маршрутизация tool-call’ов | `tests/test_openai_helper_tool_calls.py`, `tests/test_concurrent_tool_state.py` |
| Pre-conversation сериализация | `tests/test_per_conversation_serialization.py` |
| Стриминг | `tests/test_telegram_streaming.py` |
| Группы и сессии | `tests/test_group_session_flow.py` |
| Авторизация callback’ов | `tests/test_callback_authorization.py` |
| Конфиг Telegram-builder | `tests/test_telegram_builder_config.py` |
| Реестр чат-режимов | `tests/test_chat_modes_registry.py` |
| SQLite-сессии и контекст | `tests/test_database.py` |
| Маршрутизация LLMGateway | `tests/test_llm_gateway_routing.py`, `tests/test_llm_gateway_client.py` |
| Hindsight | `tests/test_hindsight_memory.py`, `tests/test_hindsight_client.py` |
| Async-плагины | `tests/test_async_plugins.py` |
| Контракт `RequestContext` | `tests/test_request_context.py`, `tests/test_conversation_key.py` |
| Agent tools | `tests/test_agent_tools_plugin.py` |
| Skills | `tests/test_skills_plugin.py` |
| `text_document_qa` (AnythingLLM) | `tests/test_text_document_qa_anythingllm.py` |
| `vkusvill` | `tests/test_vkusvill_plugin.py` |
| `codeinterpreter` | `tests/test_codeinterpreter_plugin.py` |
| MCP | `bot/tests/test_mcp_server.py` |

`evals/` — отдельная категория, намеренно не входящая в наборы выше: те
детерминированы (прошёл/не прошёл) и полностью замоканы, а `evals/judge` шлёт
реальные запросы в реальную модель, и вторая модель оценивает ответ по рубрике
от 0 до 10. Это недетерминированно, требует сети и стоит денег, поэтому в
`pytest.ini` выставлен `testpaths = tests bot/tests` (голый `pytest` никогда не
соберёт `evals/`), и каждый eval дополнительно закрыт гейтом
`RUN_LLM_JUDGE_EVALS=1` плюс `OPENAI_API_KEY`. Не подключайте это к CI и
pre-commit — запускайте вручную:

```bash
RUN_LLM_JUDGE_EVALS=1 OPENAI_API_KEY=... python -m pytest evals/judge -q
```

Стоимость одного прогона и остальные обоснования — в [`evals/README.md`](evals/README.md).

Быстрая синтаксическая проверка крупных модулей:

```bash
python -m py_compile bot/openai_helper.py bot/telegram_bot.py
```

Общие правила для агентов и кодбазный граф — в [`AGENTS.md`](AGENTS.md)
(на него ссылается `CLAUDE.md`).

---

## Диагностика

### Процесс сразу падает на старте

Задай `TELEGRAM_BOT_TOKEN` и `OPENAI_API_KEY`. Обе обязательны, без них
процесс выходит с понятным сообщением в лог.

### Запросы в gateway падают

- Проверь, что `OPENAI_BASE_URL` указывает на `/v1`-base твоего gateway.
- Проверь, что `OPENAI_API_KEY` — это ключ gateway.
- Проверь, что выбранный model id начинается с `llmgateway/` (или того
  префикса, который требует твой gateway).

### Бот шлёт «Готовлю ответ…», но не отвечает

- Убедись, что локальный Telegram Bot API запущен, или поставь
  `TELEGRAM_LOCAL_MODE=false`, чтобы пойти на хостируемое API.
- Проверь логи на ошибки tool-call’ов. С `SHOW_PLUGINS_USED=true`
  бот сам пишет, какой плагин упал.

### Reply на изображение генерирует новое вместо edit’а

Бот определяет намерение в reply через light-модель. Делай reply прямо
на сообщение Telegram с картинкой, чтобы классификатор увидел
`replied_message_kind="image"` и выбрал между `image_edit` и
`image_describe`.

### Reply на файл говорит, что файл удалён из `/tmp`

Делай reply прямо на Telegram-сообщение с документом. Для reply на non-image
документы бот скачивает файл через Telegram, добавляет временный `local_path`
в запрос к модели и удаляет эту исходную копию после хода. В активном
чат-режиме всё равно должны быть включены инструменты, умеющие работать с
файлами, например `terminal`, `agent_tools` или форматный плагин,
чтобы изменить файл и отправить обновлённый артефакт.

### Hindsight видит документы, но без memory

Hindsight хранит сырые документы и сам гонит экстракшн-пайплайн.
Смотри банковские эндпоинты `documents`, `memories/list`, `operations`,
`stats` напрямую. Бот шлёт только извлечённые факты, document→memory
он не контролирует.

### Коллизия схем плагинов

При `PLUGIN_STRICT_VALIDATION=true` регистрация двух плагинов с одинаковым
полным именем функции роняет старт с `ValueError: Duplicate function name …`.
Либо переименуй конфликтующую функцию, либо поставь переменную в `false` —
тогда поведение скатывается к log-and-skip.

### Скрипты скилов не запускаются

- Проверь, что `SKILLS_ALLOW_SCRIPTS=true` и, если ты ограничивал
  `SKILLS_SCRIPT_ADMIN_USER_IDS` (по умолчанию `*` — все), user id вызывающего
  лежит в нём.
- Убедись, что `agent_tools` загружен: при allow-list `PLUGINS` включи
  `agent_tools` (старое имя `skills` ещё работает, но пишет WARNING об устаревании).
- Проверь, что `SKILLS_DIR` существует и содержит `SKILL.md`.

### Code interpreter выполняется без изоляции

Если в логе есть `Код deep_analysis выполняется БЕЗ изоляции файловой системы и сети`,
`bwrap` не найден или не прошёл стартовую пробу, и `codeinterpreter` выполняет код
без песочницы. Установи `bubblewrap` на хосте (в Docker-образе он уже есть; в Docker
раскомментируй `security_opt` в `docker-compose.yml`) и убедись, что
непривилегированные user namespaces разрешены, затем перезапусти бота:
окончательный провал пробы кэшируется на всё время жизни процесса (проба, завершившаяся по
таймауту или ошибкой запуска, повторяется через 5 минут).

---

## Авторы и зависимости

Этот проект — сильно модифицированный потомок оригинальной линейки
[`chatgpt-telegram-bot`](https://github.com/n3d1117/chatgpt-telegram-bot).
В числе прочего использует:

- [python-telegram-bot](https://python-telegram-bot.org)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [LLMGateway-compatible OpenAI-style APIs](https://github.com/LKosoj/LLMApiGateway)
- [Hindsight](#память-hindsight) (сервис долговременной памяти)
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) (Q&A по документам)
- [PlantUML](https://plantuml.com/) (диаграммы)
- Экосистему [Model Context Protocol](https://modelcontextprotocol.io/)
