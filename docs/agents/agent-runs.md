# Agent plans, background runs, delivery and steering

## Code decides, the model reports

Code decides what happens after a tool call; the model only reports state. New agent-style plugins should
follow the same shape. This is not a mandate to refactor existing ones.

- `_manage_plan_tasks` (`bot/plugins/agent_tools/plans.py`): the model writes only a task's status.
  `blocked` schedules a re-plan, `completed` schedules a verify step once every task is closed, for both
  `action=add` and `action=update`. Effects are applied in `_apply_plan_runtime_effects`.
- `_record_tool_outcome` (`bot/plugins/agent_tools/plans.py`) counts consecutive tool failures on one task
  and schedules a re-plan at the threshold.
- `bot/tool_loop_policies.py::ToolLoopPolicy.reentry_tool_choice` picks `"auto"` or `"none"` from the round
  counter. The limit is `max_consecutive_calls`, plus `DELIVERY_GRACE_ROUNDS` only while
  `final_delivery_required` is true; once `max_consecutive_calls` is reached in that state,
  `prepare_reentry_tools()` narrows the tools to the delivery tool.
- `bot/plugins/agent_tools/plans.py::describe_plan_lifecycle` is the single source of truth for task
  statuses, the invariants enforced by `_validate_plan_tasks`, and status side effects. It serves tests and
  documentation and is not part of `get_spec()`.
- Task statuses are written twice: `bot/plugins/agent_tools/plans.py::TASK_STATUSES` and the `enum` in
  `bot/plugins/agent_tools/__init__.py::AgentToolsPlugin._get_agent_specs`. Change both, or derive the
  `enum` from the constant. `tests/test_agent_tools_plan_lifecycle_describe.py` catches a mismatch.
- When the tool router marked the turn as multi-step (`ToolRoutingState.routed`) and `agent_tools` is active, an
  image or diagram returned by a tool does not end the turn: it goes back to the model
  (`bot/tool_loop_policies.py::ToolLoopPolicy.should_defer_direct_results`). The deferred file has not reached the
  user yet, so the turn must then finish through `agent_tools.deliver_to_user`
  (`bot/openai_tool_handler.py::ToolLoopState.undelivered_direct_result`).

## Background runs

- `RequestContext.background` (`bot/request_context.py`) marks runs started by a plugin rather than by a
  user message. They share the chat with a live dialog, so they do not drain its steering queue
  (`bot/openai_tool_handler.py::_request_reentry_completion`). `_run_job` (`bot/plugins/agent_cron.py`)
  additionally sets `autonomous=True`.
- Every background runner must pin the session once, before the run, through
  `bot/agent_delivery.py::resolve_delivery_session_id`, put it into the `RequestContext`, and pass `db`,
  `session_id`, `user_id` and `storage_root` to `bot/agent_delivery.py::send_agent_response`. Only then are
  its files registered in `session_files` like files of an ordinary reply. Examples: `_run_job`
  (`bot/plugins/agent_cron.py`), `_run_background_job` and `_run_goal_run`
  (`bot/plugins/agent_tools/background_runs.py`).

## Subagents

- One `run_subagents` call is one group (`bot/plugins/agent_tools/subagent_groups.py::SubagentGroup`).
  `bot/plugins/agent_tools/subagent_groups.py::_SubagentGroupsMixin._run_group_member` takes a group slot
  (`SUBAGENT_GROUP_PARALLELISM`) and a plugin-wide slot (`SUBAGENT_GLOBAL_PARALLELISM`). The side task
  (`bot/plugins/agent_tools/subagents.py::_SubagentsMixin.contribute_prompt_fragment`) skips the queue: a
  person is waiting for it.
- The group budget reserves the input of every request in flight
  (`bot/plugins/agent_tools/subagent_groups.py::SubagentGroup.reserve`). Calls with `usage_source="subagent"`
  count towards the goal token budget although they run inside a plugin tool call
  (`bot/llm/provider_calls.py::ProviderCallsMixin`).
- Cancelling a goal run stops the groups it started
  (`bot/plugins/agent_tools/subagent_groups.py::_SubagentGroupsMixin._cancel_subagent_groups`).
- A background group sends one notice after the parent turn ends
  (`bot/plugins/agent_tools/subagent_groups.py::_SubagentGroupsMixin._send_group_notice`). Goal, cron and
  background runs send their own result, so their groups send none.
- Memory (`bot/plugins/agent_tools/subagent_registry.py::SubagentRegistry`) holds live runs, SQLite holds a
  copy (`bot/plugins/agent_tools/subagent_store.py::SubagentStore`): tables `agent_subagent_groups` and
  `agent_subagent_runs`. Stored runs are deleted 2 days after finishing when read, 7 days otherwise; a session
  reset deletes them at once. On startup and shutdown unfinished runs become `interrupted`.
- `executed_checks` come from tool arguments and responses, never from the model's text
  (`bot/plugins/agent_tools/subagent_evidence.py::CheckLog`). `success: null` means the exit code does not
  tell the outcome.
- `manage_subagents` `action=resume` (`bot/plugins/agent_tools/subagent_resume.py::_SubagentResumeMixin`) reuses
  the run's history and `run_id`. Its tools are the first run's set narrowed by the parent's current
  permissions, and calls left without a result are reported to the subagent as possibly executed.

## Scheduled task suggestions

`suggest_cron_job` (`bot/plugins/agent_cron.py::AgentCronPlugin._suggest_job`) only sends a card; the job is
created by the owner's button press (`bot/plugins/agent_cron.py::AgentCronPlugin._handle_suggestion_button`).
One card per chat can be open (for 24 hours), a declined or ignored suggestion is not repeated for 30 days,
a refusal pauses new ones for 24 hours, and scheduled or background runs cannot suggest.

## Steering

A message that arrives while the bot is still answering is queued (`_enqueue_steering_message`,
`bot/telegram/message_buffer.py`). What the running handler did not consume is moved into the message buffer
and processed as a new turn by `_flush_steering_to_buffer()` (`bot/telegram/message_buffer.py`). It is called
when the media, side-task and menu handlers finish and from `ChatGPTTelegramBot.process_message`, also after
a failed turn.

## Skill lessons

- `record_skill_reflection` stores a lesson and a model reviews it at once; an approved one is written to the
  `Learned Clarifications` section of `SKILL.md`. Without a backup copy the file is not changed.
- The chat gets a message with the text of the applied lesson.
- The daily `reflection_retry` task returns to lessons whose review or write failed. A lesson the reviewer
  deferred on purpose waits for a new report of the same problem.
