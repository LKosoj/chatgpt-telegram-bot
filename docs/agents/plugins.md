# Plugins, tools and chat modes

## Loading and identity

- Plugins subclass `bot/plugins/plugin.py::Plugin` and implement `get_source_name()`, `get_spec()`,
  and async `execute(function_name, helper, **kwargs)`.
- Stable identity is `plugin_id`; the tool namespace is `function_prefix`, defaulting to `plugin_id`.
- `PluginManager` loads modules `bot/plugins/*.py` and packages `bot/plugins/<name>/__init__.py`,
  except the framework files in `bot/plugin_manager.py::NON_PLUGIN_MODULES`. Empty or unset `PLUGINS`
  loads everything, so any file dropped into `bot/plugins/` becomes a live plugin; a non-empty
  `PLUGINS` is a comma-separated allow-list (`bot/plugin_manager.py::PluginManager.load_plugins`).
- Single-file plugins are executed through `exec_module` without registration in `sys.modules`;
  packages are registered (`bot/plugin_manager.py::PluginManager.load_plugin_module`). This is why
  `from __future__ import annotations` plus `@dataclass` breaks loading: `dataclasses` resolves string
  annotations through `sys.modules[cls.__module__].__dict__`. Guarded by
  `tests/test_plugin_manager.py::test_plugin_modules_do_not_combine_future_annotations_with_dataclass`.
- Legacy names: `bot/plugin_manager.py::LEGACY_PLUGIN_ALIASES` maps `skills` to `agent_tools` in
  `PLUGINS` and in chat-mode `tools:` lists, with one WARNING per name. It enables the whole
  `agent_tools` plugin, not just the skill tools, and is skipped if a plugin with the old name exists.
- `AgentToolsPlugin` declares `legacy_plugin_ids = frozenset({"skills"})`: a user who disabled
  `skills` keeps the skill tools disabled
  (`_skills_disabled_by_legacy_plugin_id`, `bot/plugins/agent_tools/skills_mixin.py`), and the
  settings-menu toggle clears the legacy id so the plugin can be switched back on
  (`_toggle_plugin_setting`, `bot/telegram/menus_controller.py`).

## Tool specs and calls

- Unqualified spec names are normalized to `<function_prefix>.<name>`
  (`bot/plugin_manager.py::PluginManager._normalize_specs`). Names must be unique after that:
  duplicates raise with `PLUGIN_STRICT_VALIDATION=true`, otherwise they are logged and skipped
  (`bot/plugin_manager.py::PluginManager.get_functions_specs`).
- Arguments are JSON-decoded and validated against the spec before execution
  (`bot/plugin_manager.py::PluginManager.call_function`, `bot/validation.py::validate_function_args`).
- Tool calls may arrive in batches and run through `asyncio.gather`
  (`bot/openai_tool_handler.py::_execute_prepared_tool_calls`). `chat_id` and `user_id` are injected
  before execution (`bot/openai_tool_handler.py::_prepare_tool_calls`).
- A response marked as a direct result skips the next model call
  (`bot/openai_tool_handler.py::_process_tool_batch_results`, `bot/openai_tool_handler.py::_run_tool_loop`).
- Every model reaches the gateway as an OpenAI-compatible alias, so every spec is wrapped as
  `{"type": "function", "function": {...}}` (`bot/plugin_manager.py::PluginManager._format_specs_for_model`);
  there is no provider-specific branch.

## Commands and message handlers

- Plugin commands are normalized by `PluginManager.get_plugin_commands()` and registered as command or
  callback handlers in `bot/telegram_bot.py::ChatGPTTelegramBot.post_init`. Names must not include
  spaces; a leading `/` is stripped
  (`bot/plugin_manager.py::PluginManager._validate_and_normalize_command`).
- Message handlers can provide a ready handler object or a `filters.X` string/object. Invalid filters
  are logged and skipped
  (`bot/telegram/auth_guard.py::TelegramAuthMixin._register_plugin_message_handlers`).

## Tables and config

- Plugins that need storage declare DDL in `register_schema()` and use `self.db_handle` (async
  `DbHandle`: `execute`, `executemany`, `fetch_one`, `fetch_all`, `transaction()`). `PluginManager`
  runs the DDL at startup, before `initialize()`; a failure stops the startup
  (`bot/plugin_manager.py::PluginManager.register_plugin_schemas`). These tables are owned by the plugin,
  not by `bot/database.py`. Example: `bot/plugins/agent_tools/__init__.py::AgentToolsPlugin.register_schema`.
- A plugin that owns a table without `ON DELETE CASCADE` to a core table is responsible for its own
  cleanup if a user-deletion mechanism is introduced.
- Plugins declare a config prefix in `get_config_prefix()` and read only keys with that prefix from the
  single `PluginManager.config` dict. They may mirror defaults into `openai.config` through
  `setdefault` in `initialize()` for helper code that has not migrated yet. Example:
  `bot/plugins/hindsight_memory/__init__.py::HindsightMemoryPlugin.initialize`.

## Chat modes

- Modes are defined in `bot/chat_modes.yml` and loaded by `ChatModesRegistry`. `tools:` holds plugin
  module names, not human-readable descriptions. `OpenAIHelper` validates them on init; missing ones
  are only logged (`validate_tools()`, `bot/chat_modes_registry.py`).
- `tools:` restricts the plugins of the mode; without it the mode gets `['All']`, and so does a session
  with no system message (`bot/openai_helper.py::OpenAIHelper.resolve_allowed_plugins`).
- Unrecognized mode: the session's system message claims a mode (`mode_key` set, or non-empty content
  that is not a history summary) but the registry does not know it. Then a WARNING is logged once per
  session and only plugins without `dangerous_tools` are allowed
  (`bot/openai_helper.py::OpenAIHelper._is_unrecognized_mode`). In tree `agent_tools`, `agent_cron`,
  `terminal`, `mcp_server` and `codeinterpreter` declare `dangerous_tools`.

## Tool and context footprint

Every registered tool spec can land in every prompt reachable by its allow-list, so the bar for a new
tool is high. The only per-turn trimming is the tool router (`bot/tool_router.py`), and it applies only
with `TOOL_ROUTER_ENABLED` (default true) and at least `TOOL_ROUTER_MIN_PLUGINS` plugins (default 15).
From cheapest to most expensive:

1. **Bot commands** never enter the model's `tools` array. Free.
2. **Skills.** The set of skill tools is fixed regardless of how many skills are installed; a new skill
   adds one truncated `id: description` line to the `auto_mode_priority` fragment and to the
   `skills_agent` catalog (`bot/plugins/agent_tools/skills_mixin.py`). The cheapest way to add a
   capability the model does not need to call by name on every turn.
3. **Chat modes** are a system prompt plus a `tools:` allow-list. Narrowing `tools:` is the main lever
   for cutting per-call payload.
4. **New plugin or tool**: one full JSON schema on every request where the allow-list includes it. With
   empty `PLUGINS` it reaches every mode with `tools: [All]` without touching `chat_modes.yml`.
5. **Hooks.** Only mutators can be limited to a mode, and only for plugins that set
   `bot/plugins/plugin.py::Plugin.mode_scoped_hooks`; in tree only `hindsight_memory` does. Any other
   `on_before_chat_request` runs on every request in every mode unless it checks the mode itself, as
   `agent_tools` does.
6. **MCP servers**, the least controllable: `register_mcp_server` is itself a model-callable tool, and
   every tool of a connected server becomes a full spec at runtime with no code review
   (`bot/plugins/mcp_server.py::MCPServerPlugin.get_spec`).

Prefer a skill over a new tool for rarely needed procedural knowledge. When adding a hook, decide
explicitly whether it belongs to a chat mode; if so, set `mode_scoped_hooks` (mutators only) or check the
mode inside the hook.
