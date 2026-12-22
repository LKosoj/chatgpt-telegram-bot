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

## Steering

A message that arrives while the bot is still answering is queued (`_enqueue_steering_message`,
`bot/telegram/message_buffer.py`). What the running handler did not consume is moved into the message buffer
and processed as a new turn by `_flush_steering_to_buffer()` (`bot/telegram/message_buffer.py`). It is called
when the media, side-task and menu handlers finish and from `ChatGPTTelegramBot.process_message`, also after
a failed turn.
