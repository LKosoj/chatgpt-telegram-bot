# Agent Instructions

Project-specific rules for a Python bot (Telegram by default, other messengers through adapters).
Apply them together with any higher-level agent rules from the current session.

## Commands

Use `.venv` (Python 3.12), not the system interpreter. Run everything from the repository root.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt   # runtime + dev dependencies
.venv/bin/python -m bot                                   # run the bot (needs .env, takes the instance lock)
.venv/bin/python -m pytest -q tests/test_database.py      # one file; add ::test_name for one test
.venv/bin/python -m pytest -q                             # whole suite, 3500+ tests
.venv/bin/python -m ruff check bot tests                  # linter, same as CI
.venv/bin/python scripts/mypy_baseline.py check           # types: fails only when errors grow against mypy_baseline.json
```

- `requirements.txt` is the primary dependency list. `environment.yml` is an alternate Conda
  environment and must not be treated as an exact mirror.
- Required env vars are `OPENAI_API_KEY` and, with the default `MESSENGER=telegram`,
  `TELEGRAM_BOT_TOKEN` (`bot/config.py::missing_required_env`).

## Always

- Before non-trivial edits, state assumptions, success criteria, and a short verification plan.
- Check `git status --short` before editing.
- Keep changes surgical and in the existing project style. Add abstractions only when they remove
  real duplication or match an established local pattern.
- Use `rg`/`rg --files` for repository search.
- Do not make runtime claims from memory. Verify the concrete function or method in code and
  cite `file:line` when explaining behavior.
- Do not carry a conclusion from one processing stage to another without checking each stage.
- Answer "who calls this and when" as a chain: step → method → executor → purpose.
- When you notice your own inaccuracy, first correct the fact briefly, then give verified code
  references.
- Before changing non-obvious behavior, open [docs/design-notes.md](docs/design-notes.md): it
  records why decisions were made and the known risks.
- Не борись с ошибками. Каждый раз, когда ты сталкиваешься с одной и той же ошибкой дважды, изучи
  веб и найди 3–5 возможных способов её исправления. Затем выбери самое эффективное решение и
  реализуй его.

## Only with the user's request or approval

- Fallback behavior in new code is forbidden: raise an explicit error with the reason. The only
  exception is a direct user request or approval. In existing code a fallback is acceptable for
  compatibility, but it must be logged and mentioned in the report.
- Do not call external services during verification unless the task explicitly requires it.

## Never

- Нельзя ничего коммитить и создавать ветки.
- Do not revert unrelated user changes, refactor adjacent code, reformat unrelated files, or remove
  unrelated dead code.
- Do not run `evals/` as part of routine verification or wire it into CI or pre-commit: it sends
  billed requests to real models. Do not mix judged checks into `tests/`.
- `import telegram` is allowed only in `bot/messengers/telegram.py`
  (`tests/test_no_telegram_imports.py`). Core code and plugins take messenger types from
  `bot/messengers/__init__.py` and send through `bot/messengers/client.py::BotClient`.
- Core modules must not introduce new hardcoded plugin-id references. The checked files and the
  documented exceptions are in `tests/test_no_hardcoded_plugin_refs.py`; bump or lower an allow-list
  entry only when changing it intentionally.
- `bot/telegram_bot.py`, `bot/telegram/` and plugins must not touch `OpenAIHelper`'s private per-chat
  state (`conversations`, `loaded_conversation_sessions`, `_chat_states`, `_clear_chat_state`,
  `_with_chat_state`). Use the public session API (`bot/llm/history_state.py::HistoryStateMixin`);
  `tests/test_no_private_helper_access.py` guards this.
- A plugin module must not combine `from __future__ import annotations` with `@dataclass`: the
  loader does not register single-file plugins in `sys.modules`, so the plugin fails to load with
  `'NoneType' object has no attribute '__dict__'` (visible only in the log).
- A plugin that exposes a risky tool must declare it in the class attribute `dangerous_tools`
  (`bot/plugins/plugin.py::Plugin.dangerous_tools`); otherwise it stays available in sessions with an
  unrecognized chat mode.
- Do not reintroduce `eval` for handler filters.
- Do not keep a DB transaction open during a long-running OpenAI call.
- Do not migrate or seed `conversation_context.context` as a bare list: it is JSON shaped as
  `{"messages": [...]}`.
- Credentials must never reach another origin on redirect: `bot/net_safety.py` drops every header
  outside `_CROSS_ORIGIN_SAFE_HEADERS`.
- Do not treat `bot/command_policy.py` as a sandbox boundary: it is a heuristic over command text,
  bypassable by obfuscation or by writing a script to a file and executing it.

## Finding your way

- Entrypoint: `bot/__main__.py::main` checks env vars, takes the single-instance lock, then creates
  `PluginManager`, `Database`, `OpenAIHelper` and `ChatGPTTelegramBot`. The lock file sits next to
  `DB_PATH` unless `INSTANCE_LOCK_PATH` is set; a second process on the same lock exits non-zero.
- `ChatGPTTelegramBot` (`bot/telegram_bot.py`) and `OpenAIHelper` (`bot/openai_helper.py`) are
  assembled from mixins in `bot/telegram/` and `bot/llm/`, so look for a method there too. A mixin
  calls the rest of the class through `self`; attributes it does not define itself are declared at
  the top of the mixin class for mypy.
- The chat turn itself runs in `bot/chat_run.py`, the tool loop in `bot/openai_tool_handler.py`,
  per-chat state is in `bot/conversation_state.py`.
- `Database` (`bot/database.py`) is a facade over the `*_repo.py` repositories in `bot/db/`.

Open the matching file before working in an area:

| File | Open when you |
|---|---|
| [docs/agents/plugins.md](docs/agents/plugins.md) | add or change a plugin, tool spec, plugin command, plugin config or table, chat mode, or decide between a skill, tool, hook and MCP server |
| [docs/agents/hooks.md](docs/agents/hooks.md) | touch plugin hooks, collector slots, background tasks or `hindsight_memory` |
| [docs/agents/agent-runs.md](docs/agents/agent-runs.md) | touch `agent_tools` plans, the tool loop, `agent_cron`, background runs, file delivery or steering |
| [docs/agents/sessions-and-models.md](docs/agents/sessions-and-models.md) | touch SQLite, sessions, chat history, compaction, utility model calls or token pricing |
| [docs/agents/messengers.md](docs/agents/messengers.md) | touch a messenger adapter, update routing or Telegram handlers |
| [docs/agents/security.md](docs/agents/security.md) | touch the terminal plugin, the code interpreter sandbox or outbound HTTP |

## Check after the next deploy

Temporary section: delete it once every item is confirmed on the production server.
Pending since 2026-12-22: tool routing now works for modes with `tools: [All]` and reads the numeric
`noul` from LLMGateway (`bot/tool_router.py::route_turn_tools`); the memory check runs once per
question (`bot/plugins/hindsight_memory/__init__.py::HindsightMemoryPlugin`). Tests use a mocked
gateway, so the real one is unverified.

- [ ] Ask the bot a simple question, one that needs web search and a multi-step task. The service log
  has `Tool router routed` for each, with non-empty `domains` where tools are needed.
- [ ] Reply "продолжай" in the middle of a long task: the model still has the tools it needs or loads
  them through `enable_tool_domain`.
- [ ] In the session log (`SESSION_LOG_ENABLED=true`) a question with several tool steps has one
  `recall_gate` event, plus one per message added while the bot was answering.
- [ ] Ask several questions in one session: from the second one on, the `LLM request completed` log line has
  `cached_tokens` well above 4000 (the gateway caches its own ~3.8k tokens anyway).
- [ ] After the memory review runs (`HINDSIGHT_DREAM_ENABLED=true`), `hindsight_memory_documents` has no rows with
  `status = 'candidate'` and the log has no `Failed to save memory document`.
- [ ] When a skill lesson is applied, the chat gets a message with its text.
- [ ] After a few days compare with the 30 days before the change: median question time 72 s, first
  request about 17k prompt tokens, 185 of 253 memory checks repeated.

If routing misbehaves, set `TOOL_ROUTER_ENABLED=false` in `.env` and restart: all tools are sent again.

## Testing

- All tests live under `tests/`, are deterministic and fully mocked. `asyncio_mode = auto` is set in
  `pytest.ini`.
- Prefer targeted tests for the touched behavior:
  - plugin registry, specs, commands: `tests/test_plugin_manager.py`, `tests/test_plugin_commands.py`,
    `tests/test_plugin_arg_validation.py`
  - hooks: `tests/test_plugin_hooks.py`, `tests/test_db_handle.py`
  - tool-call routing: `tests/test_openai_helper_tool_calls.py`
  - chat modes: `tests/test_chat_modes_registry.py`
  - SQLite sessions and context: `tests/test_database.py`
  - MCP plugin: `tests/test_mcp_server.py`
  - messengers: `tests/test_messenger_layer.py`, `tests/test_telegram_messenger.py`,
    `tests/test_web_messenger.py`
  - boundaries listed under "Never": `tests/test_no_telegram_imports.py`,
    `tests/test_no_hardcoded_plugin_refs.py`, `tests/test_no_private_helper_access.py`
  - references in this file: `tests/test_agents_md_refs.py`
- `tests/test_exemplar_*.py` each exercise one real multi-step code path and assert on the
  structure of the result (counts, markers, invariants), not on exact model or text output.
- `evals/judge` runs only with both `RUN_LLM_JUDGE_EVALS=1` and `OPENAI_API_KEY` and is outside
  `testpaths`; see `evals/README.md`.
- For narrow documentation-only edits, inspect the rendered Markdown or run no tests and state that
  no runtime tests were needed. After editing this file run `tests/test_agents_md_refs.py`.

## Documentation

- Keep `AGENTS.md` and `docs/agents/` as active project instructions, not a refactor diary. Put
  historical plans, migration notes, or large task logs in a separate dated document.
- In these files cite code as `path::name`, without line numbers: they drift.
  `tests/test_agents_md_refs.py` checks the references in `AGENTS.md` only; check the ones in
  `docs/agents/` by hand.
- Keep `AGENTS.md` under 32 KB: Codex cuts off the rest.
- If README or runtime docs disagree with code, verify the code first and either update the docs or
  call out the mismatch.
