# ChatGPT Telegram Bot

> 🌐 **Language / Язык:** **English** · [Русский](README.ru.md)

📚 **Documentation:**
- [Step by step tutorial (17 chapters)](/docs/tutorial)
- [Full documentation](/ai_docs_site)

An agentic Telegram workspace for running OpenAI-compatible models, tools,
subagents, skills, and long-lived conversations inside Telegram. The project
still supports the classic ChatGPT bot workflows — chat, images, audio,
transcription, TTS, and vision — but it is no longer positioned as a minimal
ChatGPT wrapper. It is a self-hosted assistant runtime built around
LLMGateway-routed models, governed tool calls, named SQLite sessions, optional
Hindsight long-term memory, local skills, deliverable artifacts, and Model
Context Protocol (MCP) integrations.

> **Positioning.** Treat this repository as a power-user assistant platform,
> not a simple public chatbot template. The codebase has diverged significantly
> from the upstream `chatgpt-telegram-bot` project: default models,
> image/audio routing, plugin namespacing, the chat-mode registry, the
> agent/skills runtime, and the storage layout are all repo-specific. This
> README documents the current behaviour. Treat the source (`bot/`) and
> `.env.example` as authoritative when in doubt.

## Key Capabilities

- **Agentic Telegram workspace**: OpenAI-compatible chat runtime with
  namespaced plugin tools, JSON-schema argument validation, per-chat-mode tool
  allow-lists, plan-aware execution, and direct artifact delivery back to
  Telegram.
- **Agents and subagents**: `agent_tools` can run bounded subagents, ask the
  Telegram user follow-up questions, track plans, coordinate tool work, and
  deliver generated files, images, audio, or text artifacts.
- **Skills runtime**: local Codex-style `SKILL.md` folders are exposed as tools,
  with optional script execution, operator allow-lists, progress updates, and
  routing through terminal / code-interpreter style execution.
- **Files and media workflows**: image generation/editing, vision, audio/video
  transcription, TTS, document Q&A, and reply-to-file editing where Telegram
  document replies are re-downloaded for tool-based changes.
- **MCP and external integrations**: remote MCP servers can be registered and
  re-exposed as model tools alongside built-in web, research, search,
  translation, document, and utility plugins.
- **Long-running memory and sessions**: named SQLite sessions, chat modes,
  per-conversation locks, usage budgets, and optional Hindsight long-term
  memory recall / retention.

---

## Table Of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Requirements](#requirements)
4. [Quick Start](#quick-start)
5. [Configuration](#configuration)
   - [Required Variables](#required-variables)
   - [Telegram Core](#telegram-core)
   - [LLMGateway / OpenAI Core](#llmgateway--openai-core)
   - [Image, Vision, TTS, Transcription](#image-vision-tts-transcription)
   - [Sessions, Conversations, Behaviour](#sessions-conversations-behaviour)
   - [Budgets And Pricing](#budgets-and-pricing)
   - [Plugins And Storage](#plugins-and-storage)
   - [Agent Tools / Subagents](#agent-tools--subagents)
   - [Skills Plugin](#skills-plugin)
   - [MCP Plugin](#mcp-plugin)
   - [Hindsight Long-Term Memory](#hindsight-long-term-memory)
   - [Plugin-Specific Keys](#plugin-specific-keys)
   - [Database Tuning](#database-tuning)
   - [Terminal Plugin](#terminal-plugin)
   - [Deprecated Variables](#deprecated-variables)
6. [Telegram UX](#telegram-ux)
   - [Slash Commands](#slash-commands)
   - [Inline Menus](#inline-menus)
   - [Media Handlers](#media-handlers)
   - [Inline Mode](#inline-mode)
   - [Known limitations](#known-limitations)
7. [Sessions And Chat Modes](#sessions-and-chat-modes)
8. [Plugins Catalogue](#plugins-catalogue)
9. [Agent / Subagent Runtime](#agent--subagent-runtime)
10. [Skills Runtime](#skills-runtime)
11. [MCP Integration](#mcp-integration)
12. [Hindsight Memory](#hindsight-memory)
13. [Storage Layout](#storage-layout)
14. [Development](#development)
15. [Troubleshooting](#troubleshooting)
16. [Credits](#credits)

---

## Features

- **Chat with named SQLite sessions**, per-user history, configurable
  `MAX_HISTORY_SIZE` / `MAX_CONVERSATION_AGE_MINUTES`, automatic session naming,
  inline session-management menus, optional auto-suggested chat modes.
- **Three-tier model routing** through LLMGateway:
  - `llmgateway/high` — main assistant.
  - `llmgateway/light_model` — routing, classification, naming, intent detection.
  - `llmgateway/big_context` — large-context tasks and vision fallbacks.
- **Images**: generation via `llmgateway/ai-klein-generation`, edits via
  `llmgateway/ai-klein-edit`, intent-routing of replies/captions to either
  generate, edit, or run vision over the referenced image.
- **Vision**: image description via the configured `VISION_MODEL` with optional
  follow-up Q&A.
- **Audio**: voice / video / video-note / audio-document transcription through
  the configured transcription model; optional voice replies; LLMGateway Silero
  TTS by default (voice `kseniya`, format `wav`).
- **Web & research**: gateway-backed search, page reads, regular research, deep
  research; YouTube transcript path; web research auto-picks regular vs. deep
  using the light model.
- **Plugin system** with namespaced tools (`<plugin_id>.<function>`), JSON-schema
  argument validation, per-mode allow-lists, plugin-contributed slash commands
  and inline menus, and automatic background task plumbing.
- **Reply-to-file workflows**: when the user replies with text to a Telegram
  non-image document, the bot downloads that file for the current turn and gives
  the model a temporary local path so file-capable tools can edit, convert, or
  analyze it and return a new artifact. Image replies keep the dedicated
  image-edit / vision routing.
- **Agent runtime**: `agent_tools` plugin exposes `run_subagents`,
  `ask_telegram_user`, `deliver_to_user`, `update_working_checkpoint`,
  `manage_goal_runs`, and a unified `manage_plan_tasks` tool for plan tracking,
  with safety caps on rounds, scope, and artifact size.
- **Skills runtime**: the same `agent_tools` plugin (the former `skills` plugin,
  now merged into the `bot/plugins/agent_tools/` package) scans local
  Codex-style skill folders, exposes them as tools, and (opt-in) executes their
  scripts under operator allowlists, with watchdog typing indicators and
  progress streaming.
- **MCP integration**: built-in MCP client plugin connects to remote MCP servers
  and re-exposes their tools to the model.
- **Hindsight long-term memory**: optional auto-recall on first request of a
  session and auto-save on session deletion.
- **Per-user budgets** with monthly/daily/weekly periods and granular pricing
  for tokens, images, TTS, vision, transcription.
- **Telegram local-mode** is the default (`http://localhost:8081/bot`); hosted
  Telegram API is supported by toggling `TELEGRAM_LOCAL_MODE=false`.

---

## Architecture

Process entrypoint: [`bot/__main__.py`](bot/__main__.py).

Startup order:

1. Load `.env` via `python-dotenv`.
2. Validate `TELEGRAM_BOT_TOKEN` and `OPENAI_API_KEY` (exits if either is
   missing).
3. Build configuration dictionaries (OpenAI, Telegram, plugins).
4. Instantiate `PluginManager` (discovers `bot/plugins/*.py` and plugin
   packages — directories with an `__init__.py`, e.g. `agent_tools/` and
   `hindsight_memory/`; when `PLUGINS` is unset or empty it loads all plugins,
   otherwise it applies the comma-separated allow-list).
5. Instantiate `Database` (singleton SQLite, WAL by default, thread-local
   connections, foreign keys).
6. Instantiate `OpenAIHelper` (LLMGateway/OpenAI-compatible client, vision and
   TTS helpers, chat-mode registry, optional Hindsight client).
7. Instantiate `ChatGPTTelegramBot` and call `run()`, which builds the PTB
   `Application` (concurrent updates enabled, local Telegram mode by default).

| Path | Responsibility |
|---|---|
| `bot/__main__.py` | Env loading, config wiring, dependency assembly, process entry |
| `bot/telegram_bot.py` | Telegram handlers, sessions UI, plugin commands, media routing, plugin/menu pagination, streaming output |
| `bot/openai_helper.py` | Chat / vision / image / audio helpers, model selection, Hindsight auto-recall and auto-save scheduling, chat-mode application |
| `bot/openai_tool_handler.py` | Tool-call extraction and execution loop, batched `asyncio.gather`, deferred / direct-result short-circuits |
| `bot/llm_gateway_client.py` | Gateway-specific endpoints (web search/read/research, image edit) |
| `bot/plugin_manager.py` | Plugin discovery, namespacing, JSON-schema validation, command/menu aggregation, subagent gating, storage root provisioning |
| `bot/plugins/plugin.py` | Base `Plugin` class (`get_source_name`, `get_spec`, async `execute`, optional commands/handlers/on_startup) |
| `bot/plugins/*.py` | Built-in plugins (see [Plugins Catalogue](#plugins-catalogue)) |
| `bot/chat_modes_registry.py` | Loads `bot/chat_modes.yml`, validates plugin tool references |
| `bot/chat_modes.yml` | User-facing chat modes, per-mode allowed plugin IDs |
| `bot/database.py` | SQLite singleton, sessions, conversation context, image refs, usage tracking |
| `bot/usage_tracker.py` | Token / image / TTS / transcription cost tracking and budget windows |
| `bot/pricing.py` | Per-model chat token prices and the `price_source` (`model_split` / `model_blended` / `legacy_fallback`) behind one completion's cost |
| `bot/plugins/agent_tools/` | `agent_tools` plugin package: agents / subagents / plans (`__init__.py`) plus the skills layer (`skills_mixin.py`, `skills_registry.py`, `skills_runner.py`, `skills_storage.py`) |
| `bot/plugins/hindsight_memory/` | Hindsight plugin package (`__init__.py`, `client.py` HTTP client, `storage.py`, `workers.py`, `consolidation.py`, `ui.py`) |
| `bot/session_files.py` | Session file registry: files get short `F#` ids that the model and tools can refer to |
| `bot/request_context.py` | Frozen `RequestContext` dataclass passed through tool execution |
| `bot/skill_script_routing.py` | Router that nudges skill scripts toward `terminal` vs. `codeinterpreter` |
| `bot/utils.py` | `BusyStatusMessage`, `compute_scope_key`, message splitting, file delivery, helpers |
| `bot/validation.py` | Generic JSON-schema-style argument validation for plugin specs |
| `bot/conversation_key.py` | Conversation key (chat ID in groups, user ID otherwise; forum topics are not separated) for sessions and per-conversation locking |
| `bot/i18n.py` | Bot localization helper |
| `bot/html_utils.py` | Markdown / HTML conversion utilities |
| `bot/model_constants.py` | Individual model-name constants (LLMGateway aliases) and the fallback `MAX_OUTPUT_TOKENS` |
| `bot/session_logger.py` | Structured per-turn diagnostics: JSONL session events, per-session summaries, rotation and retention |
| `bot/session_otel.py` | Optional OpenTelemetry bridge exporting the same session events as spans; a no-op unless `SESSION_LOG_OTEL_ENDPOINT` is set |
| `bot/prompts/subagent_system.md` | System prompt for spawned subagents |
| `examples/` | Sample MCP server / client (`mcp_server_example.py`, `mcp_stdio_*.py`) |
| `tests/` | Top-level pytest suite |
| `bot/tests/` | MCP-specific tests |
| `evals/` | LLM-as-judge quality evals; deliberately outside the deterministic suites (see [`evals/README.md`](evals/README.md)) |
| `data/` | Default plugin storage root (created on startup; ignored by git) |

---

## Requirements

- **Python 3.11+** (3.12 is what the project is currently developed against).
- **Telegram bot token** from @BotFather.
- **LLMGateway-compatible API endpoint** (or any OpenAI-compatible endpoint —
  the bot still uses `OPENAI_API_KEY` / `OPENAI_BASE_URL` env names).
- **`ffmpeg`** for audio / video processing.
- **Java runtime + Graphviz `dot`** (only if the `show_me_diagrams` plugin is
  enabled — it invokes the tracked `bot/plugins/plantuml.jar`).
- **`bubblewrap` (`bwrap`)** (optional, recommended) — the `codeinterpreter`
  plugin runs model-written Python inside a bubblewrap sandbox (no network, no
  access to the bot's files) when `bwrap` is available. Install it on the host,
  e.g. `apt-get install bubblewrap`. Without it the code still runs, but
  **without any isolation**, and the plugin logs a single WARNING at startup /
  first run. The bundled `Dockerfile` installs `bubblewrap`, but Docker's default
  seccomp/AppArmor profiles forbid creating namespaces, so the sandbox can work in
  the container only after uncommenting `security_opt` in `docker-compose.yml`
  (this loosens container confinement; whether it suffices depends on the host —
  check the startup log for the no-isolation WARNING); otherwise code runs
  without isolation.
- A **local Telegram Bot API server** is recommended (the bot defaults to
  `TELEGRAM_LOCAL_MODE=true`, base URL `http://localhost:8081/bot`). To use
  Telegram's hosted API, set `TELEGRAM_LOCAL_MODE=false`.

---

## Quick Start

```bash
git clone <repo>
cd chatgpt-telegram-bot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: set TELEGRAM_BOT_TOKEN, OPENAI_API_KEY, OPENAI_BASE_URL
python -m bot
```

Docker Compose is also available:

```bash
docker compose up
```

Compose reads `.env`, runs the bot as a non-root container user, and persists
runtime state in named Docker volumes mounted at `/app/data`, `/app/output`,
`/app/plots`, `/app/usage_logs`, `/app/log`, and `/app/uploads`; temporary media goes to tmpfs.
The image healthcheck verifies the bot process and writable runtime paths. The
Compose default `DB_PATH` is `/app/data/user_data.db`; `SKILLS_DIR` and
`SKILLS_WORKDIR` are pinned under `/app/data` for container-local skill state.
If you used the old full-repository bind mount, copy any existing
`bot/user_data.db*` files into the new data volume before switching. By default,
`docker-compose.yml` sets `TELEGRAM_LOCAL_MODE=false` (there is no bundled local Bot API
service in Compose), so a fresh `docker compose up` talks to Telegram's hosted API without
extra setup; set `TELEGRAM_LOCAL_MODE=true` in `.env` only if you also run your own reachable
local Bot API server. If a local
Telegram Bot API server is not reachable from inside the container, set
`TELEGRAM_LOCAL_MODE=false` or point `TELEGRAM_BASE_URL` at a reachable host.

The default `OPENAI_BASE_URL` is empty and must point at your gateway, e.g.
`http://gateway.example/v1`.

Only one bot process may run against the same `TELEGRAM_BOT_TOKEN`/database at a time —
`main()` takes an OS-level file lock before starting up. The lock file defaults to
`<dir(DB_PATH)>/bot.instance.lock` and can be relocated with `INSTANCE_LOCK_PATH`. A second
process started against the same lock file logs an ERROR and exits with a non-zero code.
After a crash or `docker restart`, the lock is released automatically by the OS — no manual
cleanup needed.

---

## Configuration

All configuration is environment-driven (typically a `.env` file at the repo
root, loaded via `python-dotenv`). The tables below cover the main variables
read by the runtime (`.env.example` lists a few more tuning knobs). **Bold**
rows are required.

### Required Variables

| Variable | Type | Purpose |
|---|---|---|
| **`TELEGRAM_BOT_TOKEN`** | string | Telegram Bot API token from @BotFather. The process exits at startup if missing. Not needed when `MESSENGER` is not `telegram`. |
| **`OPENAI_API_KEY`** | string | LLMGateway / OpenAI-compatible API key. The process exits at startup if missing. |

### Interface (Telegram, Web, Other Messengers)

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `MESSENGER` | `telegram` | string | `telegram`, `web`, or the name of your own module in `bot/messengers/`. |
| `WEB_USERS` | `` | csv | Required for `web`: `<numeric user id>:<password>` pairs. Passwords must be unique, at least 16 characters, without commas. |
| `WEB_HOST` | `127.0.0.1` | string | Address the web chat listens on. |
| `WEB_PORT` | `8080` | int | Port of the web chat. |

One process serves one interface. The history, settings, budgets and access lists are keyed by the numeric
user ID, so a person who logs in to the web chat with their Telegram ID continues the same dialogs.

In the web chat, group chats and inline mode are not available. The page shows messages since the last bot
restart (at most 500 per user); the bot itself still remembers the dialog. Sent and received files stay in
`BOT_DATA_DIR/messenger_files` and are not cleaned up automatically.

The web server speaks plain HTTP: expose it only behind an HTTPS reverse proxy. In Docker set
`WEB_HOST=0.0.0.0` and publish the port, e.g. `ports: ["127.0.0.1:8080:8080"]`.

**Adding a messenger** (eXpress, Slack, ...): create `bot/messengers/<name>.py` with a `SimpleMessenger` subclass
(`bot/messengers/simple.py`) and a `create_messenger(config)` function, then set `MESSENGER=<name>`. Only
`start`, `stop`, `show` and `update` are mandatory. The adapter must give every person a stable integer ID and
remember it across restarts. Core code and plugins do not change; `bot/messengers/web.py` is a working example.
A messenger with a full bot API of its own can implement `Messenger` (`bot/messengers/base.py`) directly, as
`bot/messengers/telegram.py` does.

**Your own plugins** must import messenger types from `bot.messengers` instead of `telegram` / `telegram.ext`
(`Button`, `Keyboard`, `ForceReply`, `UploadFile`, `filters`, handlers). `ConversationHandler` is not supported.

### Telegram Core

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `TELEGRAM_LOCAL_MODE` | `true` | bool | Use the local Telegram Bot API server. When `false`, the bot speaks to Telegram's hosted API and ignores `TELEGRAM_BASE_URL`. |
| `TELEGRAM_BASE_URL` | `http://localhost:8081/bot` (in local mode) | url | Bot API base URL. Validated as absolute http(s). |
| `ADMIN_USER_IDS` | `-` | csv | Comma-separated Telegram user IDs with admin privileges. Use `-` for none. |
| `ALLOWED_TELEGRAM_USER_IDS` | `*` | csv | Comma-separated allow-list of user IDs. `*` allows everyone. |
| `ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER` | `true` | bool | In group chats, treat any member as allowed when the group also contains an allowed/admin user. Set `false` to require the sender's own ID in `ALLOWED_TELEGRAM_USER_IDS`/`ADMIN_USER_IDS`. |
| `ENABLE_QUOTING` | `true` | bool | Reply to the original message in private chats (group chats always quote). |
| `GROUP_TRIGGER_KEYWORD` | `` | string | If set, group messages must contain this keyword to address the bot. |
| `IGNORE_GROUP_TRANSCRIPTIONS` | `true` | bool | Skip auto-transcription in groups. |
| `IGNORE_GROUP_VISION` | `true` | bool | Skip vision in groups. |
| `TELEGRAM_DOWNLOAD_BOT_ID` | `` | string | Optional secondary download-bot ID for large files. |
| `TELEGRAM_DOWNLOAD_DIR` | `media` | path | Directory where downloaded media is stored. |
| `PROXY` / `TELEGRAM_PROXY` | `` | url | HTTP(S) proxy for Telegram traffic. |

### LLMGateway / OpenAI Core

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `OPENAI_BASE_URL` | `` | url | Gateway / OpenAI-compatible base URL (e.g. `http://gateway.example/v1`). |
| `OPENAI_MODEL` | `llmgateway/high` | csv strings | Main assistant model list. The first entry is the default; session model selection is limited to this list. |
| `LIGHT_MODEL` | `llmgateway/light_model` | csv strings | Fast model list for classification, routing, naming, intent detection. The first entry is used. |
| `BIG_MODEL_TO_USE` | `llmgateway/big_context` | csv strings | Large-context model list (used for big history compactions and as a vision fallback). The first entry is used. |
| `LLMGATEWAY_TIMEOUT_WEB_RESEARCH` | `` | float | Seconds to wait for a `web-research` answer. By default the bot sets no limit; a number of seconds brings it back. |
| `LLMGATEWAY_TIMEOUT_WEB_DEEP_RESEARCH` | `` | float | Seconds to wait for a `web-deep-research` answer. By default the bot sets no limit; a number of seconds brings it back. |
| `MAX_TOKENS` | model-dependent | int | Max output tokens per response. |
| `MODEL_CONTEXT_WINDOWS` | `` | csv `model=tokens` | Optional context-window overrides, e.g. `custom/model=128000,large/model=1000000`. |
| `MAX_HISTORY_SIZE` | `15` | int | Max chat-history messages kept in memory before summarisation. |
| `MAX_CONVERSATION_AGE_MINUTES` | `180` | int | Age window after which conversations are reset. |
| `MAX_CHAT_STATES` | `1000` | int | Max per-chat conversation states kept in memory (LRU-evicted beyond this cap). |
| `SUMMARY_ENABLED` | `true` | bool | Summarise old history with a model. When `false`, history is trimmed without a model call. |
| `SUMMARY_MAX_TOKENS` | `1500` | int | Max output tokens of a history summary. |
| `SUMMARY_TIMEOUT_SECONDS` | `45` | float | Timeout of a summary request made during a turn; background preparation has a fixed 90 s. |
| `SUMMARY_BACKGROUND_ENABLED` | `true` | bool | Prepare the summary after a reply, before a history limit is hit, so compaction usually does not delay the next answer. It replaces history only once the limit is actually reached. |
| `SUMMARY_BACKGROUND_THRESHOLD` | `0.8` | float | Share of the message or token limit (`0`–`1`, `0` excluded) at which background preparation starts. |
| `TEMPERATURE` | `1.0` | float | Sampling temperature. |
| `PRESENCE_PENALTY` | `0.0` | float | OpenAI presence penalty. |
| `FREQUENCY_PENALTY` | `0.0` | float | OpenAI frequency penalty. |
| `N_CHOICES` | `1` | int | Number of completions returned. |
| `STREAM` | `true` | bool | Stream chat responses to Telegram. |
| `STREAM_INCLUDE_USAGE` | `false` | bool | Send `stream_options={'include_usage': true}` so streaming turns end with a real prompt/completion token split instead of a local estimate. Off by default: not every OpenAI-compatible gateway accepts the parameter, and an unsupported one fails the whole request. |
| `SHOW_USAGE` | `false` | bool | Append token-usage footer to responses. |
| `SHOW_PLUGINS_USED` | `false` | bool | Append a list of plugins/tools that were called. |
| `ASSISTANT_PROMPT` | `You are a helpful assistant.` | string | Default system prompt before chat-mode application. |
| `WHISPER_PROMPT` | `` | string | Optional prompt forwarded to the transcription model. |
| `PROXY` / `OPENAI_PROXY` | `` | url | HTTP(S) proxy for OpenAI/LLMGateway traffic. |
| `PROXY_WEB` | `` | url | Proxy for ad-hoc web fetches. |
| `ENABLE_FUNCTIONS` | derived | bool | Enable tool-calling. Auto-detected from the chosen model. |
| `FUNCTIONS_MAX_CONSECUTIVE_CALLS` | `10` | int | Cap on consecutive tool-call rounds in the main loop (per assistant turn). |
| `TOOL_CALL_PARALLELISM` | `5` | int | Parallel tool calls within one model batch, i.e. per chat. |
| `TOOL_CALL_GLOBAL_PARALLELISM` | `20` | int | Process-wide ceiling on parallel tool execution across all chats. Keeps one busy chat from starving the others while still bounding total load. |

### Image, Vision, TTS, Transcription

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `ENABLE_IMAGE_GENERATION` | `true` | bool | Toggle image generation and the `/image` command. |
| `IMAGE_MODEL` | `llmgateway/ai-klein-generation` | csv strings | Image generation model list. The first entry is used. |
| `IMAGE_QUALITY` | `standard` | string | `standard` or `hd`. |
| `IMAGE_STYLE` | `vivid` | string | `vivid` or `natural`. |
| `IMAGE_SIZE` | `512x512` | string | Output size, e.g. `1024x1024`. |
| `IMAGE_FORMAT` | `photo` | string | `photo` or `document`. |
| `ENABLE_VISION` | `true` | bool | Toggle vision over photos / image documents. |
| `VISION_MODEL` | `llmgateway/big_context` | csv strings | Vision model list. The first entry is used. |
| `VISION_PROMPT` | `What is in this image` | string | Default vision instruction. |
| `VISION_DETAIL` | `auto` | string | `low`, `high`, or `auto`. |
| `VISION_MAX_TOKENS` | `1000` | int | Max tokens for vision answers. |
| `ENABLE_VISION_FOLLOW_UP_QUESTIONS` | `true` | bool | Allow follow-up Q&A on the most recent image. |
| `ENABLE_TRANSCRIPTION` | `true` | bool | Toggle voice / audio / video transcription. |
| `TRANSCRIPTION_MODEL` | `llmgateway/whisper-large-v3` | csv strings | Transcription model list. The first entry is used. |
| `ENABLE_TTS_GENERATION` | `true` | bool | Toggle the `/tts` command and TTS plugins. |
| `TTS_MODEL` | `llmgateway/silero-tts` | csv strings | TTS model list. The first entry is used. |
| `TTS_VOICE` | `kseniya` | string | TTS voice. |
| `TTS_RESPONSE_FORMAT` | `wav` | string | TTS output format (`wav`, `mp3`, …). |
| `VOICE_REPLY_WITH_TRANSCRIPT_ONLY` | `false` | bool | Reply to voice messages with the transcript only. |
| `VOICE_REPLY_PROMPTS` | `` | semicolon list | Trigger phrases that force a voice-reply path. |
| `ASSEMBLYAI_API_KEY` | `` | string | Optional AssemblyAI key for transcription paths. |

### Sessions, Conversations, Behaviour

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `MAX_SESSIONS` | `5` | int | Max named sessions per user. Older sessions are pruned inline when a new session is created. |
| `BOT_LANGUAGE` | `en` | string | Bot UI language (`en`, `ru`, …). |
| `AUTO_CHAT_MODES` | `false` | bool | Select a mode from the first user message when the user has not selected one. |
| `SESSION_LOG_ENABLED` | `false` | bool | Write detailed per-turn diagnostics to disk, which can include prompts and tool data. Off by default. |
| `SESSION_LOG_DIR` | `./log` | path | Base directory for session logs; one subdirectory per `user_id`, session events as JSONL plus `<session_id>.summary.json`. |
| `SESSION_LOG_MAX_BYTES` | `10485760` | int | Rotate a session JSONL file before appending when it would exceed this size. `0` disables rotation. |
| `SESSION_LOG_RETENTION_DAYS` | `30` | int | Delete session JSONL/summary files older than this many days. `0` disables cleanup. |
| `SESSION_LOG_OTEL_ENDPOINT` | `` | url | OTLP/gRPC collector endpoint for exporting the same session traces on top of the JSONL files, e.g. `http://localhost:4317`. Empty (the default) means the `opentelemetry-*` packages are never imported. Requires `SESSION_LOG_ENABLED=true` and the `opentelemetry-*` packages, which `requirements.txt` deliberately leaves uninstalled (see the install line there). |
| `SESSION_LOG_OTEL_SERVICE_NAME` | `chatgpt-telegram-bot` | string | `service.name` resource attribute on exported spans. |
| `SESSION_LOG_OTEL_INSECURE` | `true` | bool | Use a plaintext gRPC channel to the collector. Set `false` for a TLS endpoint. |
| `BOT_DATA_DIR` | `<repo>/data` | path | Runtime data root used by HTML/file delivery and code-interpreter data files (kept in the `codeinterpreter/` subfolder, cleaned up by age). Relative values are resolved from the repository root. |
| `BOT_OUTPUT_DIR` | `<repo>/output` | path | Runtime output root for generated HTML reports. Relative values are resolved from the repository root. |
| `BOT_PLOTS_DIR` | `<BOT_OUTPUT_DIR>/plots` | path | Runtime plot/artifact root scanned by HTML report generation. Relative values are resolved from the repository root. |

### Budgets And Pricing

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `BUDGET_PERIOD` | `monthly` | string | `daily`, `weekly`, `monthly`, or `total`. |
| `USER_BUDGETS` | `*` | csv / `*` | Per-user budget caps. `*` disables the cap. |
| `GUEST_BUDGET` | `100.0` | float | Shared budget for group members who are allowed only via `ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER` (not themselves listed in `ALLOWED_TELEGRAM_USER_IDS`). Unused when that flag is `false`. |
| `TOKEN_PRICE` | `0.002` | float | USD per 1K tokens. Used for any model absent from `MODEL_TOKEN_PRICES`. |
| `MODEL_TOKEN_PRICES` | `` | csv `model=in:out` | Per-model chat prices in USD per 1K tokens, prompt and completion billed separately, e.g. `llmgateway/high=0.005:0.015`. Invalid or negative entries are skipped with a warning. Empty by default because the models in tree are gateway aliases whose real prices depend on the installation. |
| `IMAGE_PRICES` | `0.016,0.018,0.02` | csv floats | Per-size image costs (small, medium, large). |
| `TTS_PRICES` | `0.015,0.030` | csv floats | TTS cost tiers. |
| `TRANSCRIPTION_PRICE` | `0.006` | float | USD per minute. |
| `VISION_TOKEN_PRICE` | `0.01` | float | USD per 1K vision tokens. |

### Plugins And Storage

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `PLUGINS` | `` | csv | Optional allow-list of plugin names (filenames without `.py`, or package directory names such as `agent_tools`). Empty/unset means every plugin in `bot/plugins` is loaded. The old name `skills` is still accepted as a deprecated alias of `agent_tools`: it enables the whole `agent_tools` plugin and logs a WARNING (`LEGACY_PLUGIN_ALIASES` in `bot/plugin_manager.py`). The same alias applies to `tools:` in `bot/chat_modes.yml`. |
| `PLUGIN_STRICT_VALIDATION` | `false` | bool | When `true`, duplicate function names across plugins raise at registration; when `false`, duplicates are logged and the second registration is dropped. |
| `PLUGIN_STORAGE_ROOT` | `<repo>/data` | path | Root directory for plugin state (skills workdir, pending agent questions, MCP config, conversation analytics, etc.). Created on startup if missing. |
| `PLUGIN_MENU_PAGE_SIZE` | `8` | int | Page size for the `/plugins` menu. |

### Agent Tools / Subagents

The `agent_tools` plugin enforces several hard limits in code; they are not
configurable through env vars unless noted. See
[`bot/plugins/agent_tools/__init__.py`](bot/plugins/agent_tools/__init__.py).

| Setting | Default | Type | Source |
|---|---|---|---|
| `SUBAGENT_DEFAULT_TOOL_ROUNDS` | `20` | int (env) | Default per-subagent tool-call rounds when `max_rounds` is not passed; clamped to `10`–`50`. |
| `MAX_SUBAGENTS` | `50` | constant | Max subagents per `run_subagents` call; extra ones wait in a queue. |
| `SUBAGENT_GROUP_PARALLELISM` | `5` | int (env) | Subagents of one call running at once (`1`–`50`). |
| `SUBAGENT_GLOBAL_PARALLELISM` | `10` | int (env) | Queued subagents running at once across the whole plugin (`1`–`100`). |
| `MAX_PENDING_SUBAGENTS` | `200` | constant | Max unfinished subagents across the whole plugin. |
| `MIN_SUBAGENT_TOOL_ROUNDS` / `MAX_SUBAGENT_TOOL_ROUNDS` | `10` / `50` | constants | Per-subagent tool-call cap, clamped to this band. |
| `DELIVERY_DEDUP_WINDOW_SECONDS` | `60` | constant | Idempotency window for `deliver_to_user`. |
| `DELIVERY_MAX_ARTIFACT_BYTES` | `49 MiB` | constant | Hard cap on artifacts pushed via `deliver_to_user`. |
| `TASKS_TTL_SECONDS` | `2 days` | constant | TTL after which agent plan tasks are pruned. |
| `SUBAGENT_BLOCKED_FUNCTIONS` | self-protection tools | constant | Tool names a subagent cannot call: plan/checkpoint/goal-run management, `agent_tools.run_subagents`, `…ask_telegram_user`, `…cancel_pending_question`, `…deliver_to_user`, and the skill install/create/agent/progress tools (full set in `bot/plugins/agent_tools/__init__.py`). |

### Skills Plugin

Skills are part of the `agent_tools` plugin (`bot/plugins/agent_tools/skills_*.py`);
the tools are named `agent_tools.<tool>`.

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `SKILLS_DIR` | `<storage_root>/skills` | path | Directory scanned for `SKILL.md` files. |
| `SKILLS_WORKDIR` | `<storage_root>/skill_workdir` | path | Working directory used when running skill scripts. |
| `SKILLS_ALLOW_SCRIPTS` | `false` | bool | Enable `agent_tools.run_skill_script`. |
| `SKILLS_ALLOW_INSTALLS` | `true` | bool | Enable `agent_tools.create_skill`. It no longer controls installation: the bot cannot install skills. |
| `SKILLS_INSTALL_ADMIN_USER_IDS` | `*` | csv | User IDs allowed to create new skills. `*` allows everyone. |
| `SKILLS_SCRIPT_OUTPUT_MAX_CHARS` | `12000` | int | Max characters captured from script output. |
| `SKILLS_SCRIPT_INTERIM_AFTER_SECONDS` | `20` | int | Threshold after which a watchdog "still running" notice is sent. |
| `SKILLS_WORKDIR_TTL_DAYS` | `7` | int | Age in days after which old skill work directories are cleaned up. |
| `SKILLS_AUDIT_MAX_BYTES` | `5000000` | int | Rotate the skills audit log (`skills_audit.jsonl`) when it exceeds this size. |
| `SKILLS_AUDIT_BACKUP_COUNT` | `2` | int | Number of rotated audit-log backups kept. |
| `SKILLS_SCRIPT_ADMIN_USER_IDS` | `*` | csv | User IDs allowed to invoke skill scripts. `*` (the default) allows everyone, so set explicit IDs when enabling `SKILLS_ALLOW_SCRIPTS`. |

> **Security.** Skill scripts run with the same OS permissions as the bot
> process. Only enable `SKILLS_ALLOW_SCRIPTS=true` with trusted skills and
> trusted operators.
> The bot has no tools to search for or install skills, and no setting enables
> them; it can only create its own skill after approval in Telegram. Add a ready-made skill by hand: review its files, then copy the folder with
> `SKILL.md` into `SKILLS_DIR` on the server. This is not a sandbox: with the
> `terminal` plugin enabled a model can still write files there.

### MCP Plugin

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `MCP_SERVERS_ALLOWED_USERS` | `*` | csv | User IDs allowed to interact with MCP servers. |
| `DEFAULT_MCP_SERVERS` | `` | csv | Comma-separated `name:url` pairs auto-registered at startup. |
| `MCP_REQUEST_TIMEOUT` | `30` | int | Per-request timeout in seconds. |

> The plugin is loaded by default when `PLUGINS` is unset. If `PLUGINS` is used
> as an allow-list, include `mcp_server`.

### Hindsight Long-Term Memory

Hindsight is auto-enabled when both `HINDSIGHT_BASE_URL` and
`HINDSIGHT_API_TOKEN` are set.

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `HINDSIGHT_BASE_URL` | `` | url | Hindsight service base URL. |
| `HINDSIGHT_API_TOKEN` | `` | string | Hindsight API token. |
| `HINDSIGHT_NAMESPACE` | `default` | string | Hindsight namespace. |
| `HINDSIGHT_BANK_PREFIX` | `telegram-` | string | Prefix used to build the per-user memory bank `telegram-<user_id>`. |
| `HINDSIGHT_AUTO_RECALL` | `true` | bool | Recall memories on first user message of a session. |
| `HINDSIGHT_AUTO_SAVE` | `true` | bool | Schedule fact extraction + retain on session deletion. |
| `HINDSIGHT_RECALL_BUDGET` | `mid` | string | `low`, `mid`, or `high`. |
| `HINDSIGHT_RECALL_MAX_TOKENS` | `4096` | int | Max tokens injected from recall. |
| `HINDSIGHT_MEMORY_TYPES` | `world,experience` | csv | Memory types to recall. |
| `HINDSIGHT_ASYNC_STORE` | `true` | bool | Run retain calls in the background. |
| `HINDSIGHT_TIMEOUT` | `30` | float | Per-request timeout in seconds. |
| `HINDSIGHT_MAX_AUTO_SAVE_ITEMS` | `5` | int | Max facts saved per session deletion. |
| `HINDSIGHT_DREAM_ENABLED` | `false` | bool | Enable local event journaling plus background dream candidate extraction. |
| `HINDSIGHT_DREAM_INTERVAL_SECONDS` | `600` | int | Background dream worker interval. |
| `HINDSIGHT_DREAM_MAX_EVENTS` | `50` | int | Max new local memory events per dream run. |
| `HINDSIGHT_DREAM_MAX_EVENT_CHARS` | `1000` | int | Max stored preview chars per memory event. |
| `HINDSIGHT_DREAM_MAX_DOCUMENTS` | `5` | int | Max candidate memory documents produced per dream run. |
| `HINDSIGHT_DYNAMIC_RECALL` | `false` | bool | Add per-request ephemeral recall after baseline memory exists in the session. |
| `HINDSIGHT_DYNAMIC_RECALL_MAX_TOKENS` | `1024` | int | Max tokens for dynamic recall. |
| `HINDSIGHT_RETRIEVAL_GATE_ENABLED` | `true` | bool | Ask the light model whether a turn needs long-term memory at all, skipping recall for greetings, thanks, and questions answerable from the current chat. Fail-open: any gate failure resolves to recalling. Set `LIGHT_MODEL`, or the gate falls back to `OPENAI_MODEL` and costs more than it saves. |
| `HINDSIGHT_RETRIEVAL_GATE_TIMEOUT_SECONDS` | `5.0` | float | Timeout for the gate call; on expiry the recall proceeds. |
| `HINDSIGHT_RETRIEVAL_GATE_MAX_TOKENS` | `600` | int | Max output tokens for the gate's JSON verdict. |
| `HINDSIGHT_BURST_ENABLED` | `true` | bool | Flush accumulated turns into a retain job mid-session instead of waiting for session deletion. |
| `HINDSIGHT_BURST_MAX_TURNS` | `10` | int | Turn count that triggers a burst flush. |
| `HINDSIGHT_BURST_QUIET_SECONDS` | `180` | float | Quiet time after the last turn that triggers a burst flush. |
| `HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED` | `false` | bool | Let scheduled `agent_cron` turns reach the memory hooks (they are extracted separately from live turns). Off by default: cron turns never reach memory. |

### Plugin-Specific Keys

These are read by individual plugins and are only required if the corresponding
plugin is loaded. With an empty `PLUGINS`, all plugins are loaded; with a
non-empty `PLUGINS`, only listed plugins are loaded.

| Variable | Plugin | Purpose |
|---|---|---|
| `WOLFRAM_APP_ID` | `wolfram_alpha` | WolframAlpha App ID. |
| `TMDB_API_KEY` | `movie_info` | TMDb API key. |
| `EDAMAM_APP_ID`, `EDAMAM_APP_KEY` | `chief` | Edamam recipes. |
| `ANYTHINGLLM_BASE_URL`, `ANYTHINGLLM_API_KEY` | `text_document_qa` | AnythingLLM workspace API. |
| `ANYTHINGLLM_TIMEOUT` (`120`) | `text_document_qa` | Request timeout in seconds. |
| `ANYTHINGLLM_CHAT_MODE` (`query`) | `text_document_qa` | Chat mode passed to AnythingLLM. |
| `ANYTHINGLLM_TOP_N` (`6`) | `text_document_qa` | Top-N retrieval results. |
| `ANYTHINGLLM_SIMILARITY_THRESHOLD` (`0.25`) | `text_document_qa` | Similarity threshold. |
| `ANYTHINGLLM_VECTOR_SEARCH_MODE` (`rerank`) | `text_document_qa` | Search mode. |
| `ANYTHINGLLM_WORKSPACE_PREFIX` (`telegram-chat`) | `text_document_qa` | One workspace per Telegram chat, prefixed with this string. |
| `CODEINTERPRETER_MAX_DOWNLOAD_BYTES` (`50000000`) | `codeinterpreter` | Max size of a data file downloaded for the sandbox. |
| `CODEINTERPRETER_SUBPROCESS_OUTPUT_BYTES` (`65536`) | `codeinterpreter` | Max stdout/stderr bytes captured from the code subprocess. |
| `CODEINTERPRETER_MAX_RESULT_CHARS` (`16000`) | `codeinterpreter` | Max characters of the result returned to the model. |
| `CODEINTERPRETER_ARTIFACT_TTL_SECONDS` (`86400`) | `codeinterpreter` | How long generated artifacts are kept. |

### Database Tuning

The SQLite layer is configured via env. See
[`bot/database.py`](bot/database.py).

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `DB_PATH` | `bot/user_data.db` | path | SQLite database file. |
| `SQLITE_TIMEOUT` | `5.0` | float | Connection-open timeout in seconds. |
| `SQLITE_JOURNAL_MODE` | `WAL` | string | Journal mode applied to every new connection. |
| `SQLITE_BUSY_TIMEOUT_MS` | `5000` | int | `PRAGMA busy_timeout` value. |
| `DB_OP_LOCK_TIMEOUT_SECONDS` | `15.0` | float | Max seconds to wait for the internal `Database._op_lock` before raising `DatabaseLockTimeoutError`, e.g. when a `DbHandle.transaction()` is stuck holding it. |

### Terminal Plugin

| Variable | Default | Type | Purpose |
|---|---|---|---|
| `TERMINAL_APPROVAL_MODE` | `block` | string | What happens when a command matches a `require_approval` rule: `block` refuses it (human approval isn't implemented yet), `allow` lets it run. Unrecognized values fall back to `block` with a warning. |
| `TERMINAL_OUTPUT_BYTE_LIMIT` | `102400` | int | Max bytes of a command's stdout+stderr kept per call; clamped to a minimum of `1024`. |
| `TERMINAL_COMMAND_POLICY` | `` | JSON | Extra allow/deny/require_approval rules layered on top of the built-in defaults. See the commented example in [`.env.example`](.env.example) for the JSON shape; invalid JSON/regex/decision falls back to the built-in defaults with a warning. |
| `TERMINAL_VENV` | `` | path | Separate Python environment for the terminal (tables, documents, PDF, images, charts, HTML parsing; see [`requirements-terminal.txt`](requirements-terminal.txt)). Its `bin` goes first in the command's `PATH`, so `pip install` does not touch the bot's environment. Empty: commands use the bot's `PATH`. A relative path is resolved from the repository root. The Docker image already sets it. |

> The plugin is loaded by default when `PLUGINS` is unset. If `PLUGINS` is used
> as an allow-list, include `terminal`.

To set up `TERMINAL_VENV`, keep this order (needs `uv`; `pdf2image` also needs
the system package `poppler-utils`):

1. As the user the bot service runs under, run `sh scripts/setup-terminal-venv.sh [dir]`
   (default `.venv-terminal` in the repository).
2. Only then set `TERMINAL_VENV` to the path the script prints and restart the bot.
   If the variable points to a directory without `bin/python`, the terminal
   answers every command with an error.

**Path rule.** A terminal command may read, run and write files under the bot
repository and `/tmp`; system directories (`/usr`, `/bin`, `/lib` and the like)
are read/run only; `.env`, `.env.*` (except `.env.example`) and the bot database
are closed everywhere. Other paths are refused with a message listing what is
available, including directories you configured outside the repository (for
example `SKILLS_DIR` or `PLUGIN_STORAGE_ROOT`). This guards against mistakes and
is **not a sandbox**; see [`docs/agents/security.md`](docs/agents/security.md).

### Deprecated Variables

| Variable | Replacement |
|---|---|
| `MONTHLY_USER_BUDGETS` | Use `USER_BUDGETS` with `BUDGET_PERIOD=monthly`. |
| `MONTHLY_GUEST_BUDGET` | Use `GUEST_BUDGET` with `BUDGET_PERIOD=monthly`. |

Both still work (they are read as fallbacks) but log a deprecation warning at
startup.

---

## Telegram UX

### Slash Commands

Registered in [`bot/telegram_bot.py`](bot/telegram_bot.py)
`post_init()`. The exact command list visible in Telegram clients is
controlled by `Bot.set_my_commands()`.

| Command | Scope | Purpose |
|---|---|---|
| `/start`, `/help` | private + groups | Show the help menu. |
| `/sessions`, `/reset` | private + groups | Open the session menu. If the history changes after the deletion prompt, the bot asks for confirmation again. |
| `/tasks` | private + groups | View your tasks and reminders in this chat. Filter by running, queued, scheduled, or waiting for your input. |
| `/stats` | private + groups | In private, show a spending summary with buttons for details and session parameters. In groups, show only the current group session. |
| `/resend` | private + groups | Repeat your last prompt in the current session with a new model request. If delivery failed, **Send again** retries the saved text without a new generation while the bot still has it in memory. |
| `/plugins` | private + groups | Open the paginated plugin menu (commands + button actions). |
| `/settings` | private + groups | Open user settings: language, TTS model/voice, plugin toggles, skill toggles. |
| `/image <prompt>` | private + groups | Generate an image (only when `ENABLE_IMAGE_GENERATION=true`). |
| `/tts <text>` | private + groups | Synthesise speech (only when `ENABLE_TTS_GENERATION=true`). |
| `/chat <prompt>` | groups only | Address the bot explicitly in a group chat. |

Plugins can contribute slash commands, button handlers, message filters,
pre-chat prompt handlers, and `/help` sections via the plugin contract. Commands
with `add_to_menu=True` also appear in the `/plugins` menu. The
`text_document_qa` plugin contributes `/rag` as its single RAG UX command when
enabled.

### Inline Menus

| Menu | Pattern | Purpose |
|---|---|---|
| Session menu | `^session` | Buttons: preview active session, new session, switch, delete, change mode, export, close. |
| Mode picker | `^prompt`, `^promptgroup`, `^promptback` | Two-level picker (group → mode), launched from the session menu. |
| Plugin menu | `^pluginmenu:` | Paginated list of plugins → commands. Each command runs directly or asks for arguments via a force-reply prompt captured by `handle_plugin_menu_args_reply()`. |
| Settings menu | `^settings` | User-level settings. TTS model and voice are loaded from the API; plugin and skill toggles disable only that user's access. |
| Inline-query response | `^gpt:` | Single button on inline-query results, fetches a reply asynchronously. |

### Media Handlers

The bot registers built-in tail filters and lets enabled plugins register their
own message filters before the catch-all text handler:

| Filter | Handler | Behaviour |
|---|---|---|
| `filters.PHOTO`, `filters.Document.IMAGE` | `vision()` | Vision over the image, or routed to image-edit when intent matches. |
| `filters.AUDIO`, `filters.VOICE`, `filters.Document.AUDIO`, `filters.VIDEO`, `filters.VIDEO_NOTE`, `filters.Document.VIDEO` | `transcribe()` | Transcribe the file (extracts audio for video). Subject to `IGNORE_GROUP_TRANSCRIPTIONS`. |
| `filters.Document.*` (txt, doc, docx, pdf, rtf, odt, md) | plugin-registered handler | `text_document_qa` registers document upload when the plugin is enabled. |
| `filters.REPLY & filters.TEXT` | `handle_plugin_menu_args_reply()` | Captures replies to plugin force-reply prompts; otherwise delegates to `prompt()`. Replies to non-image documents are downloaded to a temporary local path for tool-based editing / analysis. |
| `filters.TEXT & ~filters.COMMAND & ~filters.REPLY` | `prompt()` | Catch-all non-reply chat handler. |

### Inline Mode

Type `@<bot> query` and press the answer button. The bot answers without using private history, session files or long-term memory. It marks truncated answers and leaves the original question intact if the button expires.

### Known limitations

- If the very first streamed chunk exceeds 4096 characters, the tail message is sent without
  `reply_to_message_id`.
- The rich-drafts streaming path (`sendRichMessage`/`sendRichMessageDraft`, `bot/telegram_rich.py`)
  is the **default** for private chats (`TELEGRAM_RICH_MESSAGES=auto` plus
  `TELEGRAM_RICH_DRAFTS=true`), and the streaming rework did not touch it: it uses a different
  transport with its own limit (32768 bytes, `MAX_RICH_MARKDOWN_BYTES`) and its own error
  handling. On a delivery failure `TELEGRAM_RICH_MESSAGES=required` re-raises and aborts the
  answer; `auto` swallows the error and falls back to legacy editing, but re-publishes the text
  only when no draft had been sent yet — an already-sent draft can be left showing stale content
  (`bot/telegram_bot.py`). Note that most streaming tests configure the legacy mode, so
  this path is thinly covered.

---

## Sessions And Chat Modes

Conversation state is persisted in SQLite. A user can hold up to `MAX_SESSIONS`
named sessions; each session stores:

- the active system prompt,
- user / assistant messages,
- any Hindsight context that was injected for that session,
- a counter of user-role messages (`message_count`).

Session lifecycle:

1. New sessions are created automatically on first prompt or via the session
   menu.
2. When the limit is reached, the oldest sessions are pruned inline before the
   new one is created.
3. Sessions can be renamed; long-running sessions are auto-named by the
   light model.
4. Deleting a session triggers Hindsight auto-save (when configured) — the
   menu closes immediately and the extraction + retain runs in the background.

**Chat modes** are defined in [`bot/chat_modes.yml`](bot/chat_modes.yml) and
loaded by [`bot/chat_modes_registry.py`](bot/chat_modes_registry.py). Each mode
declares:

- a display name (with emoji),
- a system prompt,
- a per-mode `tools` list (plugin IDs, or `["All"]`),
- a sampling temperature,
- optional grouping for the picker.

`OpenAIHelper` validates the `tools` list against the loaded plugin set during
initialisation; missing references are logged. When a request is prepared, the
active mode constrains `allowed_plugins` (defaulting to `["All"]` when the
mode declares no `tools`). See `OpenAIHelper.resolve_allowed_plugins()` in
`bot/openai_helper.py` for the wiring. If a session's system prompt claims a
chat mode that the registry no longer knows (for example a mode removed from
`chat_modes.yml`), the bot logs a WARNING once per session and disables every
plugin that declares `dangerous_tools` (`terminal`, `codeinterpreter`,
`agent_cron`, `mcp_server`, `agent_tools`, …) for that session; the rest stay
available until the user picks a valid mode.
User-level plugin disables from `/settings` are applied after the chat-mode
allow-list, so they can only narrow the available tools.

The current chat-mode catalogue is grouped as follows:

- **1. Основные**: `assistant`, `skills_agent` (skills agent; it replaced the
  former text-improvement mode).
- **2. Диалог и обучение**: `school_tutor`, `english_tutor`, `psychologist`.

Mode tool names must match plugin **IDs** (filenames without `.py`, or package
directory names), not the human-readable plugin names from `get_source_name()`.
The legacy name `skills` in a mode's `tools:` still works as a deprecated alias
of `agent_tools` (it enables the whole plugin and logs a WARNING).

---

## Plugins Catalogue

Plugins live in `bot/plugins/` and subclass
[`bot.plugins.plugin.Plugin`](bot/plugins/plugin.py). Each plugin declares:

- `plugin_id` (stable ID; defaults to the filename without `.py`),
- `function_prefix` (tool namespace; defaults to `plugin_id`),
- `get_source_name()` (display label),
- `get_spec()` (list of OpenAI-compatible function specs),
- async `execute(function_name, helper, **kwargs)`.

`PluginManager.get_functions_specs()` namespaces every spec to
`<function_prefix>.<name>`. Tool calls are validated against their JSON schema
before execution; chat modes can further restrict the allowed tool set.

By default every plugin in `bot/plugins` is loaded. Set `PLUGINS` only to
restrict loading to an allow-list:

```env
PLUGINS=ddg_web_search,ddg_image_search,auto_tts,\
website_content,stable_diffusion,\
reminders,show_me_diagrams,chief,vkusvill,codeinterpreter,\
mcp_server,text_document_qa,hindsight_memory,terminal,agent_tools,\
agent_cron,web_research,file_recognition
```

### Web And Search

| Plugin | Tools | Notes |
|---|---|---|
| `ddg_web_search` | `web_search` | Gateway-backed search (`llmgateway/web-search`), language hint support. |
| `ddg_image_search` | `search_images` | Gateway-backed image search. |
| `website_content` | `website_content` | Gateway page reader (`llmgateway/web-read`); also handles YouTube via gateway. |
| `web_research` | `research_articles` | Multi-step research; uses the light model to pick `web-research` vs. `web-deep-research`. |
| `webshot` | `screenshot_website` | thum.io snapshots. |

### Images, Video, Speech

| Plugin | Tools | Notes |
|---|---|---|
| `stable_diffusion` | `stable_diffusion`, `edit_image`, `inspect_image` | Gateway image generation/edit/inspection (Klein backends). |
| `auto_tts` | `text_to_speech` | Auto-TTS for outputs (uses OpenAI-compatible audio API). |

### Knowledge And Data

| Plugin | Tools | Notes |
|---|---|---|
| `wolfram_alpha` | `answer_with_wolfram_alpha` | Needs `WOLFRAM_APP_ID`; exposes no tools without it. |
| `weather` | `get_current_weather`, `get_forecast_weather` | Open Meteo. |
| `pravo_gov_ru_api` | `search_documents` | Official publication.pravo.gov.ru legal act search; no API key required. |
| `movie_info` | `get_new_movies`, `get_movie_recommendations` | TMDb; needs `TMDB_API_KEY`; exposes no tools without it. |

### Documents

| Plugin | Tools | Notes |
|---|---|---|
| `text_document_qa` | `upload_document`, `ask_question`, `ask_workspace`, `list_documents`, `delete_document`, `set_rag_mode`, `get_rag_status` | One AnythingLLM workspace per Telegram chat; `/rag` opens the RAG mode UX. |
| `file_recognition` | `transcribe_audio`, `recognize_pdf` | Speech from audio/video files (`TRANSCRIPTION_MODEL`, needs `ffmpeg`) and scanned PDF recognition (`llmgateway/pdf-converter`). |

`/rag` opens a chat-scoped RAG menu with status, document count, a document
list button, and an enable/disable toggle. The toggle is stored in SQLite as a
chat setting. When RAG mode is on, ordinary text messages in that Telegram chat
are answered through the chat's AnythingLLM workspace instead of the normal
assistant flow. Uploading a supported document always adds it to the same
workspace; turning RAG off in the `/rag` menu returns text messages to the
standard conversation path. RAG never swallows a message it cannot answer: if
AnythingLLM is not configured, the chat has no uploaded documents, or the
workspace request fails or raises, the text goes to the normal assistant flow
instead (and enabling RAG while AnythingLLM is not configured is refused).

### Agent / Automation / System

| Plugin | Tools | Notes |
|---|---|---|
| `agent_tools` | `manage_plan_tasks`, `update_working_checkpoint`, `ask_telegram_user`, `cancel_pending_question`, `deliver_to_user`, `run_subagents`, `manage_subagents`, `manage_goal_runs`, plus the skills tools `list_skills`, `get_skill`, `get_skill_reference`, `get_skill_resource`, `create_skill`, `get_skill_status`, `list_active_skills`, `activate_skill`, `deactivate_skill`, `update_skill_progress`, `record_skill_reflection`, `run_skill_script`, `run_skill_agent` | One plugin (former `agent_tools` + `skills`). See [Agent Runtime](#agent--subagent-runtime) and [Skills Runtime](#skills-runtime); `/background` runs same-chat background agent jobs. |
| `agent_cron` | `create_cron_job`, `suggest_cron_job` | Separate scheduled agent tasks via `/cron add <schedule> \| <prompt>`, list/pause/resume/run/remove, and task suggestions (`/cron suggestions on\|off`). |
| `mcp_server` | `register_mcp_server`, `list_mcp_servers`, `remove_mcp_server`, plus dynamic tools of registered servers | See [MCP Integration](#mcp-integration). |
| `hindsight_memory` | `recall`, `list_memories`, `stats` | Manual Hindsight inspection; `/memory` exposes status, search, report, export, and clear when Hindsight is configured. |
| `terminal` | `terminal` | Direct shell execution; pair with `agent_tools.run_skill_script`. |
| `codeinterpreter` | `deep_analysis` | Python with pandas / numpy / matplotlib / plotly. Runs in a bubblewrap (`bwrap`) sandbox — no network, no access to the bot's files — when `bwrap` is installed and working; otherwise it runs **without isolation** and logs a WARNING (see [Requirements](#requirements)). |
| `show_me_diagrams` | `generate_diagram` | PlantUML diagrams; requires Java, Graphviz `dot`, and `bot/plugins/plantuml.jar`. |
| `chief` | `get_recipe`, `plan_menu` | Edamam recipes / meal planning; needs `EDAMAM_APP_ID` + `EDAMAM_APP_KEY`, exposes no tools without them. |
| `vkusvill` | `shops`, `products_search`, `product_details`, `product_analogs`, `products_discount`, `cart_link_create`, `recipes` | VkusVill grocery integration. |
| `reminders` | `set_reminder`, `list_reminders`, `delete_reminder` | One-time and recurring reminders stored in SQLite. |

For `reminders`, ask e.g. “Remind me daily at 09:00 to drink water, 10 times in total.”
`set_reminder` accepts `repeat_frequency`: `daily`, `weekly`, or `monthly`, optional
`repeat_count` (total sends including the first), and `repeat_until` (inclusive local
date, `YYYY-MM-DD`). When both limits are set, the earlier one stops the reminder;
without limits it repeats until deleted. Monthly schedules use the last day of a
shorter month and restore the original day afterwards. After downtime, one overdue
notification is sent and the schedule advances to the next future occurrence;
nothing is sent after the end date. Lists show the frequency and remaining sends.
Successful one-time reminders are deleted; failed deletions leave a persisted
“sent” marker for later cleanup without resending.

> **Note.** Tool function names are namespaced: `ddg_web_search` declares a spec
> named `web_search`, which becomes the canonical name `ddg_web_search.web_search`
> internally and reaches the model as `ddg_web_search_web_search` — a model-facing
> name has to match `^[A-Za-z0-9_-]+$`, so the dot is replaced. Two plugins
> declaring the same short name therefore never collide.

---

## Agent / Subagent Runtime

The `agent_tools` plugin layers a subagent loop, plan tracking, idempotent
delivery, and a structured "ask the user" mechanism on top of the regular
function-calling flow.

Key tools:

- **`run_subagents`** — takes up to 50 tasks in one call. They are queued, and
  a few run at a time (see the parallelism settings above). Each
  subagent runs its own tool-call loop with `max_rounds` clamped to
  `[10, 50]` and uses `bot/prompts/subagent_system.md` as system prompt.
  Subagents inherit the parent's `allowed_plugins` and cannot call the
  self-protection tools in `SUBAGENT_BLOCKED_FUNCTIONS` (e.g. `run_subagents`,
  `ask_telegram_user`, `deliver_to_user`, `cancel_pending_question`,
  `manage_plan_tasks`, `manage_goal_runs`, skill install/create). Subagent final output is expected to summarize
  findings, checked evidence, changed files, artifacts, and remaining risks for
  the parent agent. One call is one group:
  - `token_budget` (optional, at least 10000) caps the tokens of the whole group;
  - `stop_on_error` — `critical` (default: a token budget is exhausted, or the
    provider rejects access or payment), `any`, or `never`; finished results are kept;
  - repeating the same call within the same request joins the group that is still
    running instead of starting a new one;
  - subagent tokens count towards the goal run's token limit, and cancelling a
    goal run cancels its background groups;
  - each result has `executed_checks`: commands, exit codes and outcomes recorded
    by code, not retold by the subagent;
  - a background group started from a chat turn sends one message when it finishes,
    unless it was cancelled or the agent has already read the results.
- **`manage_subagents`** — `action ∈ {list, status, message, result, wait, cancel, resume}`.
  `status`, `result`, `wait` and `cancel` accept a `run_id` or a whole group's `group_id`.
  `resume` continues a finished run under the same `run_id` from its saved history, in
  the background; a completed run needs a new instruction in `text`.
  Runs are stored in SQLite: read results for 2 days, unread ones for 7. A bot
  restart turns unfinished runs into `interrupted`; they are not restarted on their own.
- **`ask_telegram_user`** — sends a question to the user (optionally with
  inline-button choices, free-text and multi-select options) and pauses the
  current turn until they reply. Pending questions are persisted in the SQLite
  table `agent_pending_questions`, so a restart does not lose the prompt.
- **`cancel_pending_question`** — closes a pending question programmatically.
- **`deliver_to_user`** — posts an artifact to the user's chat (text, file,
  image, audio, …). The plugin enforces:
  - a 60-second idempotency window keyed by scope;
  - a 49 MiB artifact ceiling;
  - whitelisted artifact kinds and MIME types.
  When `defer=true`, the model loop short-circuits the tool result and the
  artifact is delivered without re-entering the model.
- **`manage_plan_tasks`** — single per-scope plan-tracking tool with
  `action ∈ {add, update, list, clear}`, an optional Definition of Done contract
  (`goal`, `success_criteria`, `verification`, `constraints`), and a task DAG.
  Each task has an `id` like `T1`, free-form `content`, `status`, and optional
  `depends_on` task ids. Statuses are `pending`, `in_progress`, `completed`,
  `cancelled`, `blocked`. Runtime state is persisted only in SQLite (`agent_plan_tasks`
  and `agent_plan_contracts`). Tasks older than `TASKS_TTL_SECONDS` (2 days)
  are pruned on load.
- **`update_working_checkpoint`** — stores, lists, or clears a short working
  checkpoint (operational scratch state) for the current agent task.
- **`manage_goal_runs`** — `action ∈ {start, list, status, cancel, clear}`:
  long-running background goal runs for the chat, started with a Definition of
  Done and explicit runtime/token limits.

Files produced by background work (`/background` jobs, goal runs, and `agent_cron`
jobs) are registered in the session file list and get `F#` ids exactly like files
from a normal reply, so later turns can refer to them. The session is pinned when
the background task starts, so the tools and the file delivery see the same one.

Telegram UX:

- `/background <prompt>` starts a background job and delivers the result to the same chat.
  When your budget runs out, you can still view and cancel jobs.
- `/background list`, `/background status <job_id>`,
  `/background cancel <job_id>`, and `/background clear` manage those jobs.

The separate `agent_cron` plugin owns scheduled agent tasks:
`/cron add daily at 09:00 | send me a morning brief`, `/cron list`,
`/cron pause <job_id>`, `/cron resume <job_id>`, `/cron run <job_id>`, and
`/cron remove <job_id>`. Removing a job also cancels its current run.
The model can also suggest a scheduled task on its own: it sends a card with
buttons, and the task is created only when the user presses the create button.
`/cron suggestions off` (or the button on the card) turns suggestions off for
you, `/cron suggestions on` turns them back on; `AGENT_CRON_SUGGESTIONS_ENABLED=false`
disables them for the whole bot (default `true`).

When scheduling from the menu, reply directly to the prompt or use the cancel button. Other messages do not create jobs. The spending limit applies to both manual and scheduled runs.

Every plugin tool call is also recorded in SQLite `tool_call_events` with the
function name, owning plugin, chat/user/request ids when available, status,
duration, error text, and direct-result flag. This is operational telemetry; it
does not change the model-visible tool result.

Subagents are also given an `agent_tools.internal_publish` tool (injected
automatically) that lets them hand findings or local file paths back to the
parent agent's `published` list without delivering anything to the user.

The plan is also rendered live inside the "Готовлю ответ…" busy-status message
that the bot maintains while a request is being processed. See
[`bot/utils.py`](bot/utils.py) — `BusyStatusMessage` accepts a `plan_provider`
callable, which is wired in
[`bot/telegram_bot.py`](bot/telegram_bot.py)
`_build_plan_status_provider()` to pull tasks from the active `agent_tools`
plugin every 5 seconds.

---

## Skills Runtime

The skills layer of the `agent_tools` plugin (`bot/plugins/agent_tools/skills_*.py`;
the standalone `skills` plugin no longer exists) exposes Codex-style local skills
(one folder per skill, with a `SKILL.md` file describing intent, optional scripts,
and optional `agents/*.yaml` specialist profiles) as tools the model can call.
Tool names are `agent_tools.<tool>`. The old plugin name `skills` in `PLUGINS` or
a mode's `tools:` is a deprecated alias of `agent_tools`.

Tools:

- `list_skills` — inspect the available skills or refresh the catalog from disk.
  `skills_agent` already receives a short catalog for selecting a skill.
- `get_skill` — fetch a single skill's full `SKILL.md` content.
- `get_skill_reference` / `get_skill_resource` — read one markdown reference
  file or one other resource file (templates, assets) of a skill.
- `create_skill` — create a new local skill after the requesting user approves it in Telegram.
- `get_skill_status` / `list_active_skills` — inspect which skills are
  currently active in the calling session.
- `activate_skill` / `deactivate_skill` — mark a skill as in-context for the
  current session (used by the `skills_agent` chat mode).
  Activation includes the instructions by default. After reading them through
  `get_skill`, pass `include_instructions: false` to avoid receiving them again.
- `run_skill_script` — execute a script under `skills/<skill>/scripts/*.py`
  (gated by `SKILLS_ALLOW_SCRIPTS=true` and the `SKILLS_SCRIPT_ADMIN_USER_IDS`
  allowlist).
- `run_skill_agent` — create a subagent lazily from a skill's `agents/*.yaml`
  profile and run it through the subagent runner only when the model
  explicitly needs that specialist.
- `update_skill_progress` — persist a skill's progress note for later runs.
- `record_skill_reflection` — store an improvement proposal after a skill
  failure; once a model review approves it, it is added to that skill's
  `SKILL.md` as a learned clarification and the chat gets a message about it.

A watchdog refreshes the typing indicator every 4 seconds while a script is
running, and an interim "still running" notice is sent after
`SKILLS_SCRIPT_INTERIM_AFTER_SECONDS` (default 20 s).

When the `terminal` plugin is also enabled, `terminal.terminal` is the
preferred path for skill scripts that need a real shell workflow;
`codeinterpreter` is reserved for analytical / numeric tasks.

A pre-built `skills_agent` chat mode is defined in `bot/chat_modes.yml` to
drive these tools end-to-end.

---

## MCP Integration

The `mcp_server` plugin acts as an MCP **client**: it connects to one or more
remote MCP servers, fetches their tool catalogues, and re-exposes each remote
tool to the model under a namespaced ID: the remote tool is named
`<server>_<tool>` and namespaced like any plugin tool (`mcp_server.<server>_<tool>`).

- Auto-register servers via `DEFAULT_MCP_SERVERS=name1:url1,name2:url2`.
- Restrict access via `MCP_SERVERS_ALLOWED_USERS`.
- Per-request timeout: `MCP_REQUEST_TIMEOUT`.

The example MCP servers under [`examples/`](examples/) (`mcp_server_example.py`
and `mcp_stdio_server.py`) are a good starting point. For the full plugin
contract see [`bot/README_MCP.md`](bot/README_MCP.md).

---

## Hindsight Memory

When configured, Hindsight is used twice by default:

1. **Auto-recall**: on the first user message of a session, the bot fetches
   relevant memories from bank `telegram-<user_id>` and persists them into the
   session context so they survive history compactions.
2. **Auto-save**: when a session is deleted, the bot snapshots the deleted
   session, returns control to Telegram, and runs fact extraction + retain
   in the background (subject to `HINDSIGHT_MAX_AUTO_SAVE_ITEMS`).

The bot buffers turns separately for each author, chat, and original session.
While a session is still running, a background `burst_sweep` task also flushes
accumulated turns into a retain job once `HINDSIGHT_BURST_MAX_TURNS` turns pile up
or the chat has been quiet for `HINDSIGHT_BURST_QUIET_SECONDS`
(`HINDSIGHT_BURST_ENABLED`). Scheduled `agent_cron` turns reach memory only when
`HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED=true`, and are extracted separately.

The fact extractor is intentionally strict: it stores durable preferences,
ongoing projects, long-term constraints, and explicit "remember this"
statements, but skips one-off image edits, single technical questions,
transient web searches, or secrets.

When `HINDSIGHT_DREAM_ENABLED=true`, the plugin also keeps a local event
journal with truncated, unredacted message previews and runs a background dream
worker. Dream output is saved to Hindsight automatically, without confirmation;
if the service is unavailable, the next run tries again.

When `HINDSIGHT_DYNAMIC_RECALL=true`, the plugin may add an extra ephemeral
memory block for the latest request after baseline session memory already
exists. Dynamic blocks are not persisted into the saved session context.

A cheap light-model call runs first and decides whether the turn needs
long-term memory at all, so greetings, thanks, and questions answerable from
the current chat skip the recall round-trip entirely. This gate is on by
default; set `HINDSIGHT_RETRIEVAL_GATE_ENABLED=false` to recall
unconditionally. It only pays off when `LIGHT_MODEL` is configured — otherwise
the gate falls back to `OPENAI_MODEL` and spends the expensive model to save
the expensive model. The gate is fail-open by design: a timeout, a transport
error, or a malformed verdict all resolve to "retrieve", so it can never
suppress a recall that would otherwise have happened.

`/memory report` renders the same memories as human-readable Markdown, grouped
by kind, and is sent as a file when too long for one message. It is distinct
from `/memory export`, which ships the raw JSON dump: the report runs every item
through a second PII filter and withholds anything that still looks sensitive,
so it is the safe one to read or forward.

The `hindsight_memory` plugin (`recall`, `list_memories`, `stats`) is also
available as a regular tool when manual memory inspection is needed. When the
plugin is enabled and Hindsight is configured, `/memory` and Settings show
status, memory count, manual search, report, export, and
clear actions.

---

## Storage Layout

```
.
├── bot/
│   ├── chat_modes.yml          # Chat modes catalogue
│   ├── plugins/                # Built-in plugins (modules and packages)
│   ├── prompts/
│   │   └── subagent_system.md  # Subagent system prompt
│   ├── user_data.db            # SQLite (sessions, history, image refs, usage)
│   ├── …
├── data/                       # Default PLUGIN_STORAGE_ROOT
│   ├── skills/                 # Skill definitions (when SKILLS_DIR not overridden)
│   ├── skill_workdir/          # Skill script work area
│   ├── session_files/          # Files registered in the session file list (F# ids)
│   ├── artifacts/              # Per-scope generated artifacts
│   ├── mcp_servers.json        # Registered MCP servers
│   ├── reminders.json
│   ├── agent_cron_jobs.json
│   ├── agent_background_jobs.json
│   ├── document_metadata/      # text_document_qa metadata
│   ├── anythingllm_workspaces.json
│   └── …
├── examples/                   # Example MCP server / client
├── tests/                      # Top-level pytest suite
├── requirements.txt
├── README.md                   # English (this file)
└── README.ru.md                # Russian translation
```

Both `bot/user_data.db*` and `data/` are gitignored. Plugins that need
persistent state should always use `self.storage_root` (provided by
`PluginManager`) rather than writing under `bot/plugins/`.

---

## Development

`pytest.ini` enables `asyncio_mode = auto`. Top-level tests live in `tests/`,
MCP-specific tests in `bot/tests/`.

Run everything:

```bash
python -m pytest -q tests/
python -m pytest -q bot/tests/
```

Useful focused suites:

| Area | Tests |
|---|---|
| Plugin registry / specs | `tests/test_plugin_manager.py`, `tests/test_plugin_arg_validation.py`, `tests/test_plugin_commands.py` |
| Plugin direct results | `tests/test_plugin_direct_results.py` |
| Plugin chat-id contract | `tests/test_plugin_chat_id_contract.py` |
| Plugin handler registration | `tests/test_plugin_handlers_registration.py`, `tests/test_plugin_menu_force_reply.py` |
| Tool-call routing | `tests/test_openai_helper_tool_calls.py`, `tests/test_concurrent_tool_state.py` |
| Per-conversation locking | `tests/test_per_conversation_serialization.py` |
| Streaming | `tests/test_telegram_streaming.py` |
| Group session flow | `tests/test_group_session_flow.py` |
| Callback authorization | `tests/test_callback_authorization.py` |
| Telegram builder config | `tests/test_telegram_builder_config.py` |
| Chat-mode registry | `tests/test_chat_modes_registry.py` |
| SQLite sessions / context | `tests/test_database.py` |
| LLMGateway routing | `tests/test_llm_gateway_routing.py`, `tests/test_llm_gateway_client.py` |
| Hindsight | `tests/test_hindsight_memory.py`, `tests/test_hindsight_client.py` |
| Async plugins | `tests/test_async_plugins.py` |
| `RequestContext` contract | `tests/test_request_context.py`, `tests/test_conversation_key.py` |
| Agent tools | `tests/test_agent_tools_plugin.py` |
| Skills | `tests/test_skills_plugin.py` |
| `text_document_qa` (AnythingLLM) | `tests/test_text_document_qa_anythingllm.py` |
| `vkusvill` | `tests/test_vkusvill_plugin.py` |
| `codeinterpreter` | `tests/test_codeinterpreter_plugin.py` |
| MCP | `bot/tests/test_mcp_server.py` |

`evals/` is a separate category and is deliberately not part of the suites above:
those are deterministic (pass/fail) and fully mocked, while `evals/judge` sends
real requests to a real model and has a second model score the reply 0–10 against
a rubric. That is non-deterministic, needs network access, and costs money, so
`pytest.ini` sets `testpaths = tests bot/tests` (a bare `pytest` never collects
`evals/`) and every eval is additionally gated on `RUN_LLM_JUDGE_EVALS=1` plus
`OPENAI_API_KEY`. Never wire it into CI or pre-commit; run it by hand:

```bash
RUN_LLM_JUDGE_EVALS=1 OPENAI_API_KEY=... python -m pytest evals/judge -q
```

See [`evals/README.md`](evals/README.md) for the per-run cost and the rest of the rationale.

For syntax-only checks of the largest modules:

```bash
python -m py_compile bot/openai_helper.py bot/telegram_bot.py
```

Project-wide agent rules and the codebase-mapper graph live in
[`AGENTS.md`](AGENTS.md) (also referenced from `CLAUDE.md`).

---

## Troubleshooting

### Startup exits immediately

Set `TELEGRAM_BOT_TOKEN` and `OPENAI_API_KEY`. Both are required and the
process exits with a clear log line if either is missing.

### Gateway calls fail

- Confirm `OPENAI_BASE_URL` points at your gateway's `/v1` base.
- Confirm `OPENAI_API_KEY` is the gateway key.
- Confirm the chosen model id starts with `llmgateway/` (or whatever prefix
  your gateway requires).

### Bot sends "Готовлю ответ…" but never replies

- Ensure the local Telegram Bot API server is running, or set
  `TELEGRAM_LOCAL_MODE=false` to use Telegram's hosted API.
- Inspect logs for tool-call errors. With `SHOW_PLUGINS_USED=true` the bot
  reports which plugin failed.

### Image reply edits a new image instead of editing

The bot uses the light model to classify intent on replies. Reply directly to
the Telegram image message so the classifier sees `replied_message_kind="image"`
and can decide between `image_edit` and `image_describe`.

### File reply says the generated file was deleted from `/tmp`

Reply directly to the Telegram document message. For non-image document replies,
the bot downloads the replied file through Telegram, injects the temporary
`local_path` into the model request, and removes that source copy after the turn.
The active chat mode still needs file-capable tools enabled, such as `terminal`,
`agent_tools`, or a format-specific plugin, to modify the file and
deliver the updated artifact.

### Hindsight shows documents but no memories

Hindsight stores raw documents and runs its own extraction pipeline. Inspect
the bank's `documents`, `memories/list`, `operations`, and `stats` endpoints
directly. The bot only sends extracted facts; it does not control the
document-to-memory transformation.

### Plugin schema collisions

When `PLUGIN_STRICT_VALIDATION=true`, registering two plugins with the same
fully-qualified function name raises `ValueError: Duplicate function name …`
at startup. Either rename the offending function or set the env var to
`false` to fall back to logging-and-skip behaviour.

### Skill scripts won't run

- Confirm `SKILLS_ALLOW_SCRIPTS=true` and, if you restricted
  `SKILLS_SCRIPT_ADMIN_USER_IDS` (default `*` = everyone), that the calling user's
  id is in it.
- Make sure `agent_tools` is loaded: with a `PLUGINS` allow-list, include
  `agent_tools` (the old name `skills` still works but logs a deprecation WARNING).
- Check `SKILLS_DIR` actually exists and contains `SKILL.md`.

### Code interpreter runs without isolation

If the log contains `Код deep_analysis выполняется БЕЗ изоляции файловой системы и сети`,
`bwrap` was not found or failed its startup probe, so `codeinterpreter` runs code
without the sandbox. Install `bubblewrap` on the host (the Docker image already
includes it; in Docker uncomment `security_opt` in `docker-compose.yml`) and make sure
unprivileged user namespaces are allowed, then restart the bot: a definitive probe failure is
cached for the lifetime of the process (a probe timeout or launch error is retried after 5 minutes).

---

## Credits

This project is a heavily-modified descendant of the original
[`chatgpt-telegram-bot`](https://github.com/n3d1117/chatgpt-telegram-bot)
lineage and uses, among others:

- [python-telegram-bot](https://python-telegram-bot.org)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [LLMGateway-compatible OpenAI-style APIs](https://github.com/LKosoj/LLMApiGateway)
- [Hindsight](#hindsight-memory) (long-term memory service)
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) (document Q&A)
- [PlantUML](https://plantuml.com/) (diagrams)
- The [Model Context Protocol](https://modelcontextprotocol.io/) ecosystem
