# Hooks, background tasks and Hindsight memory

Events and payloads are in `bot/plugins/hooks.py`, the dispatcher is in `bot/plugin_manager.py`. Plugins
override no-op defaults from `bot/plugins/plugin.py::Plugin`. Payloads are frozen dataclasses. A new event
needs a `HookEvent` member and a frozen payload class; the dispatcher routes by event name.

## Four kinds of hooks

Exceptions are logged and swallowed in all four; one failing plugin does not stop the others.

1. **Observers** (`dispatch_observe`): `on_user_message`, `on_assistant_response`, `on_session_reset`. Run
   concurrently and return `None`.
2. **Blocking hooks** (`dispatch_blocking`): `on_session_before_delete`. Awaited one by one before the
   action. The action still completes after a failure: deletion of personal data must not be blocked by
   a plugin.
3. **Mutators** (`apply_mutators`): `on_before_chat_request`. Awaited one by one, sorted by plugin module
   name. Each gets the current value and returns a changed one or `None` for no change; a failing plugin
   leaves the previous value.
   - `agent_tools` adds the reminder to call `manage_plan_tasks`, pending re-plan and verify messages, the
     subagent status summary and, in `skills_agent` mode, the skills catalog
     (`bot/plugins/agent_tools/__init__.py::AgentToolsPlugin.on_before_chat_request`).
   - `hindsight_memory` adds recalled long-term memory when auto-recall is enabled.
4. **Collectors** (`collect_fragments` for strings, `collect_objects` for any objects): plugins answer
   named slots in `contribute_prompt_fragment(slot, payload)`, called one by one; `None` means nothing to
   add. The caller composes the result.

| Slot | Collected in |
|---|---|
| `auto_mode_priority` | `bot/openai_helper.py::OpenAIHelper._build_auto_chat_mode_prompt` |
| `stats_block` | `bot/telegram_bot.py::ChatGPTTelegramBot.stats` |
| `settings_menu_buttons` | `bot/telegram/menus_controller.py::TelegramMenusMixin._build_settings_menu` |
| `tasks_dashboard` | `bot/telegram/tasks_controller.py`, `bot/telegram/admin_controller.py` |
| `side_task` | `_handle_side_task`, `bot/telegram/side_controller.py` |

`side_task` handles a message that `bot/steering_router.py` classified as a separate task during a run:

- The plugin returns an async no-argument runner that does the work and returns the answer text, or a
  `final` direct_result when it has files. In tree `agent_tools` runs one subagent on a history excerpt
  (`bot/plugins/agent_tools/subagents.py::_SubagentsMixin.contribute_prompt_fragment`).
- The answer is sent as a side exchange. Files go through `send_agent_response`, so they become session
  files and the history gets `[name: F#]` references.
- If no plugin offers a runner, the message is handled as `steer`.
- The run is registered as a turn with `side_task=True`: it has its own stop button, is skipped by
  `_find_active_turn_for_chat`, and is cancelled by the main turn's stop button and by `interrupt`.

## Background tasks

Plugins return `BackgroundTask(name, interval_seconds, coroutine_factory)` from `get_background_tasks()`.
Core code does not launch plugin-specific workers: `PluginManager.start_background_tasks(application)`
starts them, `PluginManager.stop_background_tasks()` cancels them on shutdown.

## Hindsight memory

- The `burst_sweep` background task in `bot/plugins/hindsight_memory/workers.py` moves in-memory turn buffers into
  `hindsight_finalize_jobs` once `HINDSIGHT_BURST_MAX_TURNS` or `HINDSIGHT_BURST_QUIET_SECONDS` is reached,
  without waiting for the session to close. `close_async()` drains the remaining buffers first. The `kind`
  column tells `burst` jobs from `session_close` ones.
- Buffers are keyed by `(user_id, chat_id, autonomous, session_id)`, so autonomous turns never share an
  extraction job with live ones. A turn is autonomous only when `agent_cron` dispatches
  `on_assistant_response(autonomous=True)`, and it does so only with
  `HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED=true` (default `false`: cron turns never reach the memory hooks).
- The flag travels in the job's `autonomous` column to `_extract_hindsight_memory_items`, which appends
  `AUTONOMOUS_EXTRACTION_ADDENDUM` to the prompt. `session_close` jobs are always `autonomous=False`: that
  history mixes live and cron turns, and flagging it whole would drop real user facts.
- Dream documents are saved to Hindsight without user confirmation
  (`bot/plugins/hindsight_memory/workers.py::_save_candidate_documents`). `candidate` means "not saved yet": the
  next tick retries it, and a new dream run extends it (`_fetch_dream_base_documents`), so there is at most one per
  path. Text rejected by the sensitive data filter becomes `discarded`.
- Hindsight rejects a recall with an unknown memory type (HTTP 422): `lesson_verified` and `lesson_candidate` are
  local types and must not reach `memory_types`. Verified lessons are recognized by the `verified` tag.
- Consolidation (`_consolidate_dream_document`, `bot/plugins/hindsight_memory/workers.py`) merges a new
  summary into an existing document through a bounded ADD/DELETE action protocol
  (`bot/plugins/hindsight_memory/consolidation.py::parse_consolidation_actions`,
  `bot/plugins/hindsight_memory/consolidation.py::apply_consolidation_actions`).
