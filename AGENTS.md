# Agent Instructions

These instructions are project-specific. Apply them together with any higher-level agent
rules from the current session.

## Working Rules

- Before non-trivial edits, state assumptions, success criteria, and a short verification plan.
- Keep changes surgical. Do not refactor adjacent code, reformat unrelated files, or remove
  unrelated dead code.
- Prefer the existing project style over new abstractions. Add abstractions only when they
  remove real duplication or match an established local pattern.
- Use `rg`/`rg --files` for repository search.
- Check `git status --short` before editing and do not revert unrelated user changes.
- Do not make runtime claims from memory. Verify the concrete function or method in code and
  cite `file:line` when explaining behavior. In this file cite `path::name` instead: line numbers
  drift. `tests/test_agents_md_refs.py` checks that every such reference still exists.
- Do not call external services during verification unless the task explicitly requires it.
- Не борись с ошибками! Каждый раз, когда ты сталкиваешься с одной и той же ошибкой дважды, изучи веб и найди 3–5 возможных способов её исправления.
  Затем выбери самое эффективное решение и реализуй его.
- Нельзя ничего коммитить и создавать ветки!

## Project Shape

- Runtime is a Python Telegram bot. The process entrypoint is `bot/__main__.py`.
- Required runtime env vars are `OPENAI_API_KEY` and, with the default `MESSENGER=telegram`,
  `TELEGRAM_BOT_TOKEN`; startup exits when one is missing (`bot/config.py::missing_required_env`).
- Messenger layer: core code and plugins take every messenger type (`Update`, `Message`, `Button`, `Keyboard`,
  handlers, `filters`, errors) from `bot/messengers/__init__.py` and send through
  `bot/messengers/client.py::BotClient`. `MESSENGER=<name>` selects one adapter for the whole process:
  `load_messenger()` imports `bot/messengers/<name>.py` and calls its `create_messenger(config)`. Names and
  semantics follow python-telegram-bot, but `import telegram` is allowed only in `bot/messengers/telegram.py`
  (`tests/test_no_telegram_imports.py`). Adapters implement `bot/messengers/base.py::Messenger`; a messenger
  without its own bot API is easier to build on `bot/messengers/simple.py::SimpleMessenger`, as `web.py` does.
  To use a new messenger feature, add it to `Messenger` and `BotClient`, then to `telegram.py`.
- Startup creates `PluginManager`, `Database`, `OpenAIHelper`, then `ChatGPTTelegramBot`
  (`bot/__main__.py::main`).
- After the env-var check but before `PluginManager`/`Database`/`OpenAIHelper` are created, `main()` acquires a single-instance file lock
  (`bot/instance_lock.py`), defaulting to a path next to `DB_PATH` and overridable via
  `INSTANCE_LOCK_PATH`; a second process against the same lock file logs ERROR and exits
  non-zero (`bot/__main__.py::main`).
- `ChatGPTTelegramBot.run()` registers handlers on `bot/messengers/router.py::Application`, which routes
  updates (one handler per group, up to 256 updates at once) and owns start and shutdown. Telegram polling
  belongs to the adapter: `bot/messengers/telegram.py::TelegramMessenger` sets
  `Defaults(allow_sending_without_reply=True)` and local Telegram Bot API mode (`TELEGRAM_LOCAL_MODE`, default
  true); in local mode the base URL is `TELEGRAM_BASE_URL`, defaulting to `http://localhost:8081/bot`
  (`bot/config.py::load_runtime_config`). Channel posts are not passed to the core.
- Main request flow:
  - Telegram update handling: `bot/telegram_bot.py` (`ChatGPTTelegramBot`, the prompt path) plus the
    mixins it inherits from `bot/telegram/`: `turns_controller.py` (active turns, stop button, busy
    status), `media_controller.py` (images, audio, documents, vision), `side_controller.py` (side
    questions and side tasks), `inline_controller.py`, `message_buffer.py` (buffering, steering),
    `menus_controller.py`, `tasks_controller.py`, `admin_controller.py`, `reply_files.py`,
    `auth_guard.py`.
  - OpenAI-compatible access: `bot/openai_helper.py` (`OpenAIHelper`) plus the mixins it inherits
    from `bot/llm/`: `provider_calls.py`, `media_vision.py`, `history_state.py`, `compaction.py`,
    `tool_results.py`. The chat turn itself runs in `bot/chat_run.py`; per-chat state is in
    `bot/conversation_state.py`.
  - A mixin method calls the rest of the class through `self`; attributes it does not define itself
    are declared at the top of the mixin class for mypy.
  - Environment parsing and config dataclasses are in `bot/config.py`.
  - Tool-call extraction and plugin execution are in `bot/openai_tool_handler.py`.
  - Plugin discovery, tool specs, command metadata, and argument validation are in
    `bot/plugin_manager.py`.
  - SQLite persistence: `bot/database.py` (`Database` facade) over `bot/db/` (`connection.py` and the
    `*_repo.py` repositories).
  - Chat mode loading and tool validation are in `bot/chat_modes_registry.py` plus
    `bot/chat_modes.yml`.
- `requirements.txt` is the primary dependency list. `environment.yml` is an alternate Conda
  environment and must not be treated as an exact mirror.
- use .venv

## Plugin And Tool Rules

- Plugins subclass `bot.plugins.plugin.Plugin` and implement `get_source_name()`,
  `get_spec()`, and async `execute(function_name, helper, **kwargs)`
  (`bot/plugins/plugin.py::Plugin`).
- Stable plugin identity is `plugin_id`; tool namespace is `function_prefix`, defaulting to
  `plugin_id` (`bot/plugins/plugin.py::Plugin`).
- `PluginManager` loads plugin modules from `bot/plugins/*.py` and plugin packages
  `bot/plugins/<name>/__init__.py` (`agent_tools`, `hindsight_memory`), excluding the files listed
  in `NON_PLUGIN_MODULES` (`bot/plugin_manager.py`) — `__init__.py`, the base class plus the
  framework modules `background.py`, `db_handle.py`, `hooks.py` (`_discover_plugin_entries`,
  `bot/plugin_manager.py`); empty/unset `PLUGINS` loads all plugins, and non-empty
  `PLUGINS` acts as a comma-separated allow-list (`bot/plugin_manager.py::PluginManager`,
  `bot/plugin_manager.py::PluginManager.load_plugins`).
- Legacy plugin names: `LEGACY_PLUGIN_ALIASES` (`bot/plugin_manager.py`) maps the old name
  `skills` to `agent_tools`. `_resolve_legacy_plugin_names()` (`bot/plugin_manager.py`) applies
  it to `PLUGINS` (`bot/plugin_manager.py::PluginManager.load_plugins`) and to chat-mode `tools:` lists
  (`filter_allowed_plugins`, `bot/plugin_manager.py`) and logs a WARNING once per name; it
  enables the whole `agent_tools` plugin, not just the skill tools, and is skipped if a plugin with
  the old name actually exists. `AgentToolsPlugin` declares `legacy_plugin_ids = frozenset({"skills"})`
  (`bot/plugins/agent_tools/__init__.py`): a user who disabled `skills` in per-user settings
  keeps the skill tools disabled (`_skills_disabled_by_legacy_plugin_id`,
  `bot/plugins/agent_tools/skills_mixin.py`), and the settings-menu toggle clears the legacy
  id so the plugin can be switched back on (`_toggle_plugin_setting`, `bot/telegram/menus_controller.py`).
- The loader runs a single-file plugin through `exec_module` without registering it in
  `sys.modules` (plugin packages are registered, `bot/plugin_manager.py::PluginManager.load_plugin_module`), so a
  plugin module must not combine `from __future__ import annotations` with `@dataclass`:
  `dataclasses` resolves the resulting string annotations through
  `sys.modules[cls.__module__].__dict__` and the plugin silently fails to load with
  `'NoneType' object has no attribute '__dict__'`. Guarded by
  `tests/test_plugin_manager.py::test_plugin_modules_do_not_combine_future_annotations_with_dataclass`.
- Function specs must be unique after namespacing. Unqualified spec names are normalized to
  `<function_prefix>.<name>` (`_normalize_specs`, `bot/plugin_manager.py`).
- Duplicate function names are invalid. With `PLUGIN_STRICT_VALIDATION=true`, duplicates raise;
  otherwise they are logged and skipped (`bot/plugin_manager.py::PluginManager.get_functions_specs`).
- Tool arguments are JSON-decoded and validated against the function spec before plugin
  execution (`bot/plugin_manager.py::PluginManager.call_function`,
  `bot/validation.py::validate_function_args`).
- Tool calls may arrive in batches and are executed with `asyncio.gather`; `chat_id` and
  `user_id` are injected into arguments before execution (`bot/openai_tool_handler.py::_execute_prepared_tool_calls`,
  `bot/openai_tool_handler.py::_prepare_tool_calls`).
- A plugin response marked as a direct result short-circuits model re-entry
  (`bot/openai_tool_handler.py::_process_tool_batch_results`, `bot/openai_tool_handler.py::_run_tool_loop`).
- Every model reaches this gateway as an OpenAI-compatible alias, so `_format_specs_for_model()`
  (`bot/plugin_manager.py`) unconditionally wraps every spec as
  `{"type": "function", "function": {...}}` — there is no Google-specific branch or
  `function_declarations` envelope in the current code (`bot/model_constants.py` keeps only
  individual model-name constants after T16 removed the model-family tuples).
- Core modules (`bot/openai_helper.py`, `bot/telegram_bot.py`, `bot/database.py`,
  `bot/openai_tool_handler.py`, `bot/tool_loop_policies.py`, `bot/skill_script_routing.py`) must not
  introduce new hardcoded plugin-id references. Generic `get_plugin(plugin_id)` reads for UI
  menus and the documented Strategy Z compromise are tracked in
  `tests/test_no_hardcoded_plugin_refs.py` allow-list — bump or lower the entry when changing
  intentionally.

## Hooks: contract and lifecycle

The plugin hook framework lives in `bot/plugins/hooks.py` (events + payloads) and
`bot/plugin_manager.py` (dispatcher). Plugins override no-op defaults from
`bot.plugins.plugin.Plugin`.

There are four kinds of hooks, each with a different dispatch policy:

1. **Observers** (`dispatch_observe`): `on_user_message`, `on_assistant_response`,
   `on_session_reset`. Fire-and-forget; all subscribers run **concurrently** via
   `asyncio.gather(..., return_exceptions=True)`. Plugins return `None`. Exceptions are
   logged and swallowed; one failing plugin does not block others.
2. **Blocking hooks** (`dispatch_blocking`): `on_session_before_delete`. Awaited
   **sequentially** before the action (e.g. session deletion) proceeds. Exceptions are
   logged and swallowed — the action still completes (Policy A: PII delete must not be
   blocked by plugin failure).
3. **Mutators** (`apply_mutators`): `on_before_chat_request`. Plugins are awaited
   **sequentially**; each receives the current value (e.g. `messages: List[Dict]`) and a
   payload; returns a possibly-modified value or `None` (= no change). Identity on failure:
   a raising plugin yields the unchanged value from the previous step. Order is
   deterministic — `sorted(self.plugins.keys())`, i.e. by plugin module name.
   Active mutators in tree:
   - `agent_tools.on_before_chat_request` (`bot/plugins/agent_tools/__init__.py`) — injects the
     planning-prefix system message that reminds the model to call `manage_plan_tasks`
     before non-trivial work (`_on_before_chat_request_agent`,
     `bot/plugins/agent_tools/plans.py`), and, in the `skills_agent`
     mode, the skills catalog (`_on_before_chat_request_skills`,
     `bot/plugins/agent_tools/skills_mixin.py`).
   - `hindsight_memory.on_before_chat_request` (`bot/plugins/hindsight_memory/__init__.py`) —
     injects a recalled long-term-memory system message when auto-recall is enabled.
4. **Collectors** (`collect_fragments` / `collect_objects`): named slots, called
   **sequentially**. Active slots in tree: `auto_mode_priority` (auto-mode prompt prefix,
   `bot/openai_helper.py::OpenAIHelper._build_auto_chat_mode_prompt`), `stats_block` (`/stats` extra blocks,
   `bot/telegram_bot.py::ChatGPTTelegramBot.stats`), `settings_menu_buttons` (extra settings-menu button rows,
   `bot/telegram/menus_controller.py::TelegramMenusMixin._build_settings_menu`, via `collect_objects`), `side_task` (`collect_objects`,
   `SideTaskPayload`: a mid-run message classified as `side_task` by `bot/steering_router.py`;
   a plugin returns an async no-arg runner that does the work and returns the answer text, or a
   `final` direct_result when it has files — in tree `agent_tools` runs one subagent on a history
   excerpt and turns its `published` files into artifacts,
   `bot/plugins/agent_tools/subagents.py::_SubagentsMixin.contribute_prompt_fragment`; `_handle_side_task`, `bot/telegram/side_controller.py`,
   sends the answer as a side exchange (files through `send_agent_response`, so they become
   session files, and the history gets `[name: F#]` references) or falls back to `steer` when no
   plugin offers a runner;
   the run is registered as a turn with `side_task=True` — own stop button, skipped by
   `_find_active_turn_for_chat`, cancelled by the main turn's stop button and by `interrupt`).
   Each plugin's
   `contribute_prompt_fragment(slot, payload)` returns a string fragment (for
   `collect_fragments`) or an arbitrary object (for `collect_objects`) or `None`. Skipped
   on exception. Caller decides composition (e.g. `"\n\n".join(...)`).

Payload classes are frozen dataclasses defined in `bot/plugins/hooks.py`. New events should
add a new `HookEvent` member and a frozen payload class; the dispatcher then routes by event
name.

## Plugin-owned tables

Plugins that need persistent storage declare DDL via `register_schema()` and access the DB
through `self.db_handle` (async `DbHandle` facade: `execute`/`executemany`/`fetch_one`/
`fetch_all`/`transaction()`). `PluginManager` runs `register_schema()` statements at startup
once per plugin; tables created this way live alongside core tables but are owned by the
plugin and are removed from `bot/database.py`.

Examples in tree: `bot/plugins/hindsight_memory/storage.py` (`hindsight_finalize_jobs` DDL
in `register_schema()`),
`bot/plugins/agent_tools/__init__.py::AgentToolsPlugin.register_schema`
(`agent_plan_contracts` / `agent_plan_tasks`). The `kind` column on `hindsight_finalize_jobs` distinguishes
`session_close` from `burst` jobs (see Background tasks); long-term-memory consolidation
(`_consolidate_dream_document`, `bot/plugins/hindsight_memory/workers.py`) merges a new summary
into an existing document via a bounded ADD/DELETE action protocol
(`parse_consolidation_actions` / `apply_consolidation_actions`,
`bot/plugins/hindsight_memory/consolidation.py`), not a schema change. Plugins that own
a table without `ON DELETE CASCADE` to a core table are responsible for their own GC if/when
a user-deletion mechanism is introduced.

## Plugin config segments

Plugins declare a config prefix via `get_config_prefix()`. `PluginManager.config` is a single
dict; the plugin reads only its own slice (keys with that prefix) and may mirror defaults
into `openai.config` via `setdefault` during `initialize()` for compatibility with helper
code that hasn't migrated yet. Example: `bot/plugins/hindsight_memory/__init__.py::HindsightMemoryPlugin.initialize`.

## Background tasks

Plugins return `BackgroundTask(name, interval_seconds, coroutine_factory)` entries from
`get_background_tasks()`. `PluginManager.start_background_tasks(application)` spawns them
with deterministic interval scheduling; `close_async()` cancels them on shutdown. Reminders,
hindsight finalize worker, and agent_tools cleanup all run this way — core code (telegram
bot, openai helper) no longer launches plugin-specific workers.

Hindsight also registers a `burst_sweep` task (`get_background_tasks()` in
`bot/plugins/hindsight_memory/workers.py`) that
periodically flushes per-`(user_id, chat_id, autonomous)` in-memory turn buffers accumulated
mid-conversation into a `hindsight_finalize_jobs` row once a turn-count or quiet-time threshold is
hit (`HINDSIGHT_BURST_MAX_TURNS` / `HINDSIGHT_BURST_QUIET_SECONDS`), instead of waiting for session
close; `close_async()` drains any remaining buffers first.

The third key component keeps autonomous turns out of the same extraction job as live ones. A turn
is autonomous only when `agent_cron` dispatches `on_assistant_response(autonomous=True)`, which it
does only under `HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED` (default `false` — cron turns otherwise
never reach the memory hooks at all). The flag rides the job's `autonomous` column through to
`_extract_hindsight_memory_items`, which appends `AUTONOMOUS_EXTRACTION_ADDENDUM` to the extractor
prompt. `session_close` jobs are always `autonomous=False`: that history interleaves live and cron
turns, so flagging it wholesale would drop real user facts.

## Chat Modes

- Chat modes are defined in `bot/chat_modes.yml` and loaded through `ChatModesRegistry`.
- `OpenAIHelper` constructs the registry and validates mode tool references during init
  (`bot/openai_helper.py::OpenAIHelper.__init__`).
- Missing tool references in `chat_modes.yml` are logged by `validate_tools()`
  (`bot/chat_modes_registry.py`).
- During request preparation, the active mode can restrict allowed plugins via its `tools`
  field; absent mode tooling defaults to `['All']`
  (`bot/openai_helper.py::OpenAIHelper.resolve_allowed_plugins`).
- Unrecognized mode: when the session's system message claims a mode (`mode_key` set, or
  non-empty content that is not a history summary) but `ChatModesRegistry` does not know it,
  `resolve_allowed_plugins()` (`bot/openai_helper.py`) logs a WARNING once per session
  (`_warn_unrecognized_mode`) and allows only plugins whose class has no `dangerous_tools`
  (`_plugins_without_dangerous_tools`; `_is_unrecognized_mode`) instead of
  `['All']`. A plugin that exposes a risky tool must declare it in the class attribute
  `dangerous_tools` (`bot/plugins/plugin.py::Plugin.dangerous_tools`; in tree: `agent_tools`, `agent_cron`, `terminal`,
  `mcp_server`, `codeinterpreter`). A session with no system message/mode at all still gets `['All']`.
- When editing chat modes, keep plugin names aligned with loaded plugin module names, not
  human-readable descriptions.

## Tool And Context Footprint

Every registered tool spec can land in every prompt reachable by its allow-list. The only per-turn
trimming is the tool router (`bot/tool_router.py`), and it applies only with `TOOL_ROUTER_ENABLED`
(default true) and at least `TOOL_ROUTER_MIN_PLUGINS` plugins (default 15). The bar for adding a
new tool is high because of this. Ranked cheapest to most expensive:

1. **Bot commands.** `PluginManager.get_plugin_commands()` (`bot/plugin_manager.py`) and
   `build_bot_commands()` (`bot/plugin_manager.py`), registered in `post_init()` in
   `bot/telegram_bot.py`, never enter the model's `tools` array. Free.
2. **Skills.** `AgentToolsPlugin.get_spec()` (`bot/plugins/agent_tools/__init__.py`) returns
   `_get_agent_specs()` plus `_get_skill_specs()` (`bot/plugins/agent_tools/skills_mixin.py`), a
   fixed set of tool specs regardless of how many skills are installed. A new skill adds only
   one truncated `id: description` line: to the `auto_mode_priority` prompt fragment
   (`bot/plugins/agent_tools/skills_mixin.py` — `contribute_prompt_fragment`) and to the
   `skills_agent` mode catalog (`bot/plugins/agent_tools/skills_mixin.py` —
   `_on_before_chat_request_skills`, called from `agent_tools.on_before_chat_request`). The cheapest way to add a
   capability the model does not need to be able to call by name on every turn.
3. **Chat modes** (`bot/chat_modes.yml`) are free by themselves: a mode is a system prompt plus
   a `tools:` allow-list, defaulting to `['All']`
   (`bot/openai_helper.py::OpenAIHelper.resolve_allowed_plugins`). Narrowing `tools:` is the main lever for cutting per-call
   payload; most modes in tree list a short explicit set of plugins (commonly 7-10) instead of
   `All`.
4. **New plugin/tool** — one full JSON schema on every request where `allowed_plugins` includes
   it. With an empty `PLUGINS` env var, any `.py` (or package with `__init__.py`) dropped into
   `bot/plugins/` loads
   automatically and becomes available to every mode with `tools: [All]` without touching
   `chat_modes.yml`.
5. **Hooks** — the most expensive rung. `_active_plugin_instances()`
   (`bot/plugin_manager.py`) filters by the per-user disabled-plugin set and, only for
   mutators, by an optional mode scope: `apply_mutators(..., allowed_plugins=...)` skips out-of-mode
   plugins that set `mode_scoped_hooks = True` (`bot/plugins/plugin.py::Plugin.mode_scoped_hooks`).
   The caller, `bot/openai_helper.py::OpenAIHelper._apply_before_chat_request_mutators`, passes the
   mode's allow-list, but only `hindsight_memory` sets the flag; any other `on_before_chat_request`
   mutator runs on every request in every mode unless it checks itself. In tree,
   `agent_tools.on_before_chat_request` (`bot/plugins/agent_tools/__init__.py`, agent part and
   skills part, `bot/plugins/agent_tools/skills_mixin.py`) performs that self-check. A new
   hook without one runs unconditionally.
6. **MCP servers** — the least controllable rung: `register_mcp_server` is itself a
   model-callable tool (`bot/plugins/mcp_server.py::MCPServerPlugin.get_spec`),
   and every tool of a connected remote server becomes a full spec at runtime
   (same `get_spec()`) with no code review.

Practical rule: prefer a skill over a new tool when the capability is rarely-needed procedural
knowledge rather than something the model must call by name on every turn. When adding a hook,
decide explicitly whether it should be scoped to a chat mode, and if so, self-gate it — the
framework will not do that for you.

## Deterministic Routing In Agent Plugins

Code decides what happens after a tool call, not the model; the model only reports state. This
is already the pattern in `agent_tools` — new agent-style plugins should follow the same shape,
not treat this as a refactor mandate:

- `_manage_plan_tasks` (`bot/plugins/agent_tools/plans.py`): the model only writes a task's
  status; the code detects the transition and decides the consequence —
  `status=blocked` schedules a re-plan, `status=completed` schedules a verify step once every task is closed
  (both for `action=add` and `action=update`), applied via `_apply_plan_runtime_effects`
  (`bot/plugins/agent_tools/plans.py`).
- `_record_tool_outcome` (`bot/plugins/agent_tools/plans.py`) counts consecutive tool failures
  on the same task and schedules a re-plan itself once a threshold is reached.
- `_reentry_tool_choice(...)` (`bot/openai_tool_handler.py`, delegating to
  `ToolLoopPolicy.reentry_tool_choice`, `bot/tool_loop_policies.py`) is a pure function of the
  round counter that picks `"auto"`/`"none"`; when `final_delivery_required` is set and
  `functions_max_consecutive_calls` is exhausted, `prepare_reentry_tools()` forcibly narrows the
  tool set to the delivery tool (`bot/tool_loop_policies.py`). The re-entry limit is
  `max_consecutive_calls`, plus `DELIVERY_GRACE_ROUNDS` (`bot/tool_loop_policies.py`) only while
  `final_delivery_required` is true (`max_reentry_rounds`, `bot/tool_loop_policies.py`);
  past it the choice is `"none"`, so the mandatory-delivery path is bounded the same way as the
  ordinary tool-call path.

`describe_plan_lifecycle()` (`bot/plugins/agent_tools/plans.py`) is the single source of truth for
the task-plan lifecycle: the full status set, its terminal/open subsets, the cross-task
invariants actually enforced by `_validate_plan_tasks` (`bot/plugins/agent_tools/plans.py`), and
the status → side-effect mapping planned by the code above. It reads `TASK_STATUSES`/
`CLOSED_STATUSES` rather than holding its own copy, so it cannot drift from what the code
validates. It is not part of `get_spec()` and costs no prompt tokens — it exists for tests and
documentation.

The task-status set is currently duplicated by hand: the `TASK_STATUSES` constant
(`bot/plugins/agent_tools/plans.py`) and the `enum` literal in `manage_plan_tasks`'s JSON schema
(`bot/plugins/agent_tools/__init__.py::AgentToolsPlugin._get_agent_specs`) both list the same five values, with nothing enforcing they
stay in sync. `tests/test_agent_tools_plan_lifecycle_describe.py` cross-checks
`describe_plan_lifecycle()` against both `TASK_STATUSES` and the tool spec's `enum` as a
regression guard. Keep the two definitions in sync when changing task statuses, or derive the
`enum` from `TASK_STATUSES` instead.

## Background Runs, Delivery And Steering

- `RequestContext.background` (`bot/request_context.py`) marks runs started by a plugin rather
  than by a user message. Such runs share the chat with a live dialog, so they do not drain the
  chat's steering queue (`bot/openai_tool_handler.py::_request_reentry_completion`). `agent_cron._run_job`
  (`bot/plugins/agent_cron.py`) additionally sets `autonomous=True`.
- Background runs — `agent_cron._run_job` (`bot/plugins/agent_cron.py`),
  `agent_tools._run_background_job` (`bot/plugins/agent_tools/background_runs.py`) and
  `_run_goal_run` (`bot/plugins/agent_tools/background_runs.py`) — pin the session once, before the
  run, via `resolve_delivery_session_id()` (`bot/agent_delivery.py`), put it into the
  `RequestContext`, and pass `db`, `session_id`, `user_id` and `storage_root` to
  `send_agent_response()` (`bot/agent_delivery.py`). That way files produced by a background
  run are registered in `session_files` exactly like files of an ordinary reply
  (`prepare_direct_result_session_files` / `finalize_direct_result_session_files`,
  `bot/agent_delivery.py::send_agent_response`). New background runners must do the same.
- Replies in Telegram get `allow_sending_without_reply=True`, so a deleted original message does not fail the
  delivery: ordinary messages from the builder's `Defaults` (`bot/messengers/telegram.py::TelegramMessenger`), rich
  messages from their payload (`bot/telegram_rich.py::build_send_rich_message_payload`).
- Steering: a message that arrives while the bot is still answering is queued
  (`_enqueue_steering_message`, `bot/telegram/message_buffer.py`). Whatever the running handler did not
  consume is moved into the message buffer and processed as a new turn by
  `_flush_steering_to_buffer()` (`bot/telegram/message_buffer.py`), called when the media, side-task
  and menu handlers finish and, for the prompt path, from `ChatGPTTelegramBot.process_message`, also
  after a failed turn.

## Chat Token Pricing

- Cost is computed and stored at write time, not derived at read time. `bot/pricing.py`
  resolves one completion's cost and reports how it was priced via `price_source`:
  `model_split` (per-direction rates), `model_blended` (the two rates averaged, used when only
  a total is known), `legacy_fallback` (flat `TOKEN_PRICE`, for models absent from the table).
- The per-model table comes solely from the `MODEL_TOKEN_PRICES` env var;
  `DEFAULT_MODEL_TOKEN_PRICES` (`bot/pricing.py`) is deliberately empty because the models
  in tree are gateway aliases whose real prices are installation-specific.
- The non-streaming path accumulates a per-round-trip split through `usage_accumulator` and
  collapses it with `aggregate_usage_split` (`bot/chat_response_utils.py`), which returns
  `None` on any length mismatch — an incomplete split is reported as unknown, never guessed.
- Streaming yields a real split only when `STREAM_INCLUDE_USAGE=true` makes the API append a
  final usage chunk. It is off by default because `stream_options` is not universally accepted
  by OpenAI-compatible gateways and an unsupported parameter fails the whole request. Even
  then the split is recorded only for turns with no tool call: after one, the stream being read
  is a re-entry stream whose usage covers just the last round trip.
- When adding a new pricing path, keep the same rule: report unknown rather than a split that
  silently omits round trips.

## Model Utility Calls

`bot/model_utilities.py`'s `ModelUtilities` is a thin, stateless
wrapper around `helper.chat_completion(**kwargs)` — not the `AIProvider` interface — for cheap
one-off model calls: `one_shot`, `classify_json`, `generate_title`, `summarize_window`. It only
touches `helper.chat_completion`/`helper.config`, so it also runs against minimal test doubles.
All four apply `asyncio.wait_for(timeout_seconds)` and degrade to `None` on error, except
`summarize_window`, which re-raises so `OpenAIHelper._summarize_and_trim`
(`bot/llm/compaction.py`) can catch it and fall back to a deterministic trim.

## Conversation History Compaction

When history needs to shrink, `OpenAIHelper._summarize_and_trim()`
(`bot/llm/compaction.py`) tries an LLM summary via `ModelUtilities.summarize_window`; if it
returns `False` (throttled, unresolvable cut, or the summary call itself failing/timing out),
`_fallback_trim_with_summary()` (`bot/llm/compaction.py`) head-preserve-trims the window
instead, replacing the cut portion with a deterministic (no model call) excerpt from
`_deterministic_summary_text()` (`bot/llm/compaction.py`) — a bounded head+tail rendering —
so history is compacted, never silently dropped.

## Terminal Command Policy

`bot/command_policy.py` backs the terminal plugin's guard: `evaluate_command()` normalizes a command string (unquoting, `$(...)`/backtick
expansion, heredoc stripping) and matches it against `CommandRule` patterns — built-in
`DEFAULT_RULES` plus any layered from `TERMINAL_COMMAND_POLICY` (JSON, via
`load_policy_from_env()`) — to a `CommandDecision` of
`allow`/`deny`/`require_approval`; `TERMINAL_APPROVAL_MODE` governs how the terminal plugin
acts on `require_approval`. It is a heuristic over command text, not a sandbox boundary:
bypassable by obfuscation or by writing a script to a file and then executing it.

## Code Interpreter Sandbox

`bot/plugins/codeinterpreter.py` (`deep_analysis`) runs generated code in a bubblewrap sandbox when
`bwrap` works: `--unshare-all` (no network/IPC/PID sharing), read-only binds of the interpreter
directories, and a writable bind only for the per-run `run_dir` (`_sandbox_base_args` /
`_sandbox_args`). Availability is probed with a throwaway
`bwrap` run: `_probe_sandbox_sync()` in `initialize()` (once per process, 3 s timeout,
called from `initialize()`) and `_find_sandbox()` before each run; a definite result is cached in
`_SANDBOX_STATE`, a timeout/`OSError` is retried no earlier than 300 s later
(`_SANDBOX_PROBE_RETRY_SECONDS`). Without a working `bwrap` the code runs with no
isolation and a single WARNING is logged (`_warn_no_sandbox`). The tool description
reflects the probe result (`_sandbox_expected()`, used in `get_spec()`). Generated
code must save plots to the relative `plots/` directory (inside `run_dir`); after the run the PNGs
are moved to the plugin's plots directory (`bot/plugins/codeinterpreter.py::CodeInterpreterPlugin._execute_code`).

## Outbound HTTP Safety

`bot/net_safety.py` follows redirects itself. When a redirect changes origin (scheme, host, port —
`_same_origin`, `bot/net_safety.py`; a URL whose port cannot be parsed counts as a different
origin), every header outside `_CROSS_ORIGIN_SAFE_HEADERS` (`accept`, `accept-encoding`,
`accept-language`, `content-type`, `user-agent`) is dropped, so `Authorization`, `Cookie`, API keys
and custom tokens never reach the new origin (`safe_request`, `bot/net_safety.py`; sync
path `_strip_headers_on_cross_origin`).

## Telegram Handler Rules

- Plugin commands are normalized through `PluginManager.get_plugin_commands()` and registered
  in `post_init()` as command handlers or callback handlers (`bot/plugin_manager.py`,
  `bot/telegram_bot.py::ChatGPTTelegramBot.post_init`).
- Plugin command names must not include spaces; a leading `/` is stripped during normalization
  (`bot/plugin_manager.py::PluginManager._validate_and_normalize_command`).
- Plugin message handlers can provide a ready handler object or a `filters.X` string/object.
  Invalid filters are logged and skipped (`bot/telegram/auth_guard.py::TelegramAuthMixin._register_plugin_message_handlers`).
- Do not reintroduce `eval` for handler filters.

## Database Rules

- `Database` is a singleton with thread-local SQLite connections and an operation `RLock`
  (`bot/database.py::Database`; the connection layer is
  `bot/db/connection.py::SqliteConnectionManager`).
- New SQLite connections enable foreign keys, WAL by default, and `busy_timeout`
  (`bot/db/connection.py::SqliteConnectionManager.get_connection`).
- Async DB access (the `Database.*_async` methods and the `DbHandle` facade) routes through a
  single dedicated worker thread — `Database._run_in_db_thread` over a `max_workers=1`
  `ThreadPoolExecutor` — instead of bare `asyncio.to_thread`. This bounds thread-local
  connections to one worker; the executor is torn down by `Database.shutdown()` (called from
  `_reset_singleton` and `__del__`). The operation `RLock` is unchanged.
- `conversation_context.context` is JSON shaped as `{"messages": [...]}`; do not migrate or
  seed it as a bare list.
- `conversation_context` carries a monotonic `version` column (schema `TARGET_SCHEMA_VERSION`
  = 4, `bot/db/connection.py`); each `save_conversation_context()` UPDATE bumps it by one. Writes are serialized by
  the per-operation write-lock (`transaction()` = `BEGIN IMMEDIATE`), so `version` is a
  revision counter, not a rejecting CAS gate. Migration adds the column idempotently across
  fresh-install, v1→v2, and legacy (no-`session_id`) paths; v3 is data-only (backfills `mode_key`
  into the system message of sessions saved before it existed,
  `_migrate_conversation_context_backfill_mode_key`), and so is v4 (moves sessions of removed modes to
  `assistant`, `_migrate_conversation_context_retired_modes`).
- `save_conversation_context()` persists `message_count` as the number of user-role messages
  (`bot/db/sessions_repo.py::SessionsRepositoryMixin.save_conversation_context`).
- Session creation prunes old sessions inline via `_oldest_session_ids_for_limit()`;
  there is no separate oldest-session deletion API.
- Keep long-running OpenAI calls outside active DB transactions. Async session-name
  generation is handled by `OpenAIHelper._ensure_session_name_with_llm()` after the DB write
  (`bot/openai_helper.py`); `Database.ensure_session_name_async()` at
  `bot/db/sessions_repo.py` provides a short fallback but no longer calls the LLM directly.

## Helper Session API

`bot/telegram_bot.py` and plugins must not touch `OpenAIHelper`'s private per-chat state
(`conversations`, `loaded_conversation_sessions`, `_chat_states`, `_clear_chat_state`,
`_with_chat_state`). Use the public API instead (`bot/llm/history_state.py::HistoryStateMixin`):

- `history_snapshot(chat_id)` — the warm history cache for that chat, or `None` when the cache
  is cold (the caller then reads the history from the DB and hands it to `load_session`). The
  returned list is a shallow copy, but the message dicts inside it are shared with the cache —
  write through `load_session`, never by mutating a message in place.
- `load_session(chat_id, session_id, messages)` — refills the cache from DB messages and
  records which session is loaded; image payloads are stripped exactly as everywhere else that
  populates the cache. Returns the stripped list.
- `async replace_system_message(chat_id, content, *, mode_key=None, ...)` — inserts/replaces
  the leading system message and persists the result. Requires `load_session()` to have run in
  the same turn (the session id is read from the loaded-session map, not passed in).
- `evict(chat_id)` — drops all per-chat state (public wrapper for `_clear_chat_state`).
- `chat_state_scope(state_key)` — context manager that temporarily overrides the effective chat
  key, for parallel processing of deferred messages in a new session.

`tests/test_no_private_helper_access.py` is an AST guard (same shape as
`tests/test_no_hardcoded_plugin_refs.py`) that fails when new private-field access appears
in `bot/telegram_bot.py`, `bot/telegram/` or plugins.

## Testing And Verification

- Pytest is configured in `pytest.ini` with `asyncio_mode = auto`.
- All tests live under `tests/`.
- Prefer targeted tests for touched behavior:
  - plugin registry/specs/commands: `tests/test_plugin_manager.py`,
    `tests/test_plugin_commands.py`, `tests/test_plugin_arg_validation.py`
  - tool-call routing: `tests/test_openai_helper_tool_calls.py`
  - chat mode validation: `tests/test_chat_modes_registry.py`
  - SQLite sessions/context: `tests/test_database.py`
  - MCP plugin behavior: `tests/test_mcp_server.py`
  - messenger layer and adapters: `tests/test_messenger_layer.py`, `tests/test_telegram_messenger.py`,
    `tests/test_web_messenger.py`, `tests/test_no_telegram_imports.py`
  - hook framework: `tests/test_plugin_hooks.py`, `tests/test_db_handle.py`
  - core/plugin boundary: `tests/test_no_hardcoded_plugin_refs.py`
  - references in this file: `tests/test_agents_md_refs.py`
  - helper session API boundary: `tests/test_no_private_helper_access.py`
- `tests/test_exemplar_*.py` is a layer distinct from per-function unit tests: each exercises
  one real, multi-step code path (burst-buffer-to-finalize-job flow, tool-call-interruption
  repair, summarize-then-fallback compaction, terminal command guard) and asserts on the
  *structure* of the result (counts, markers, invariants) rather than exact model/text output,
  so it stays deterministic without pinning wording. Still plain `pytest`-collected, no
  network — unlike `evals/`.
- For narrow documentation-only edits, inspect the rendered Markdown or run no tests and state
  that no runtime tests were needed.
- `evals/` is a third category and is never part of "run the tests". Everything under `tests/`
  is deterministic and fully mocked; `evals/judge` sends real requests to a
  real model and has a second model score the reply against a rubric, so it is
  non-deterministic, needs network, and costs money. It is guarded three ways —
  `testpaths = tests` in `pytest.ini` (a bare `pytest` never collects it), a `skipif`
  on `RUN_LLM_JUDGE_EVALS=1` *and* `OPENAI_API_KEY`, and the `llm_judge` marker. Do not run it
  as part of routine verification, and do not wire it into CI or pre-commit. Keep judged
  quality checks there and deterministic assertions in `tests/`; never mix the two, or flakes
  break CI and thresholds get quietly lowered to stay green. See `evals/README.md`.

## Documentation Rules

- Keep `AGENTS.md` as active project instructions, not a refactor diary.
- Put historical plans, migration notes, or large task logs in a separate dated document when
  they are needed.
- If README/runtime docs disagree with code, verify the code first and either update the docs
  or call out the mismatch.

<!-- CODEBASE_MAPPER_GRAPH:START -->
## Codebase Mapper Graph
- Use `/.cli-proxy/.codebase_map/INDEX.md` as the entrypoint for project instructions.
- Load only relevant files under `/.cli-proxy/.codebase_map/nodes/*.md`.
- If code changes affect an area, update `Last reviewed` in the relevant node.
- If update fails, run targeted repair (`update-node`/`repair`).
- Graph root: `/srv/git_projects/chatgpt-telegram-bot/.cli-proxy/.codebase_map`
<!-- CODEBASE_MAPPER_GRAPH:END -->
