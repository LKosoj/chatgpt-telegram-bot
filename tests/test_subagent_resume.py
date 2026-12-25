"""Продолжение запуска субагента: manage_subagents action=resume."""

import asyncio
import json
from types import SimpleNamespace

from unittest.mock import AsyncMock

import pytest

from bot.plugins.agent_tools.subagent_evidence import MAX_CHECKS
from bot.plugins.agent_tools.subagent_resume import ResumedCheckLog
from bot.plugins.agent_tools.subagents import artifact_workspace

from tests.test_subagent_groups import SCOPE, _ctx, _Helper, _manage, _plugin, _run, _settle, _text


def _call(command="make build", call_id="c1", name="dummy_echo"):
    function = SimpleNamespace(name=name, arguments=json.dumps({"command": command}))
    message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id=call_id, function=function)])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def _script(*steps):
    """chat_completion по сценарию: ответ или исключение на каждый запрос."""
    queue = list(steps)

    async def chat(**kwargs):
        step = queue.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    return chat


async def _ok_tool(name, arguments):
    return json.dumps({"returncode": 0, "stdout": "ok", "stderr": ""})


ITEM = [{"id": "w", "role": "worker", "task": "build"}]


async def _start(plugin, helper, **kwargs):
    response = await _run(plugin, helper, ITEM, **kwargs)
    return response["group_id"], response["subagents"][0]["run_id"]


async def _resume(plugin, helper, run_id, **kwargs):
    return await _manage(plugin, helper, action="resume", run_id=run_id, **kwargs)


async def _finish(plugin):
    await asyncio.gather(*list(plugin._background_subagent_tasks))


def _record(plugin, run_id):
    return plugin._subagent_registry._runs[run_id]


def _history(helper):
    return helper.requests[-1]["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_db", [False, True])
async def test_failed_run_continues_from_saved_history(tmp_path, agent_db, with_db):
    plugin = _plugin(tmp_path, agent_db if with_db else None)
    helper = _Helper(_script(_call(), RuntimeError("boom"), _text("done")), _ok_tool)
    group_id, run_id = await _start(plugin, helper)

    response = await _resume(plugin, helper, run_id, text="skip tests")
    assert (response["success"], response["run_id"], response["group_id"]) == (True, run_id, group_id)
    assert (response["previous_status"], response["rounds_used"]) == ("error", 2)
    await _finish(plugin)

    messages = _history(helper)
    assert [m["role"] for m in messages[:4]] == ["system", "user", "assistant", "tool"]
    assert "boom" in messages[4]["content"] and "skip tests" in messages[4]["content"]
    record = _record(plugin, run_id)
    assert (record.status, record.result, record.rounds_used) == ("completed", "done", 3)
    assert [c["command"] for c in record.executed_checks] == ["make build"]
    assert plugin._subagent_groups[group_id].status == "completed"


@pytest.mark.asyncio
async def test_completed_run_needs_text_and_remembers_its_answer(tmp_path, agent_db):
    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_text("first answer"), _text("second answer")), _ok_tool)
    _group_id, run_id = await _start(plugin, helper)

    refused = await _resume(plugin, helper, run_id)
    assert not refused["success"] and "text" in refused["error"]

    response = await _resume(plugin, helper, run_id, text="also update docs")
    assert response["success"] and "warning" not in response
    await _finish(plugin)
    assert {"role": "assistant", "content": "first answer"} in _history(helper)
    assert "also update docs" in _history(helper)[-2]["content"]
    assert _record(plugin, run_id).result == "second answer"


@pytest.mark.asyncio
async def test_each_resume_gets_new_round_budget(tmp_path):
    plugin = _plugin(tmp_path)
    calls = [_call(f"step {i}", f"c{i}") for i in range(10)]
    helper = _Helper(_script(*calls, RuntimeError("boom"), _call("more", "m1"), _text("done")), _ok_tool)
    _group_id, run_id = await _start(plugin, helper, max_rounds=10)
    assert _record(plugin, run_id).rounds_used == 11

    assert (await _resume(plugin, helper, run_id))["success"]
    await _finish(plugin)
    assert helper.requests[-2]["tool_choice"] == "auto"
    assert _record(plugin, run_id).rounds_used == 13


@pytest.mark.asyncio
async def test_cancel_during_tool_stubs_the_unfinished_call_after_restart(tmp_path, agent_db):
    async def hanging(name, arguments):
        if "deploy" in arguments:
            await asyncio.Event().wait()
        return await _ok_tool(name, arguments)

    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_call(), _call("deploy --token SUPERSECRET123", "c2")), hanging)
    started = await _run(plugin, helper, ITEM, background=True)
    run_id = started["runs"][0]["run_id"]
    await _settle()
    await plugin.close_async()

    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_text("done")), _ok_tool)
    response = await _resume(plugin, helper, run_id)
    assert response["success"], response
    assert response["previous_status"] == "interrupted"
    assert "deploy --token [REDACTED]" in response["warning"]
    assert "SUPERSECRET123" not in json.dumps(response)
    await _finish(plugin)

    stub = next(m for m in _history(helper) if m.get("tool_call_id") == "c2")
    assert json.loads(stub["content"])["interrupted"] is True
    assert [c["command"] for c in _record(plugin, run_id).executed_checks] == [
        "make build", "deploy --token [REDACTED]"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("other_finishes,error", [(True, "changed while preparing"), (False, "still running")])
async def test_only_one_of_concurrent_resumes_starts(tmp_path, agent_db, other_finishes, error):
    hold, answer = asyncio.Event(), asyncio.Event()
    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(RuntimeError("boom")), _ok_tool)
    _group_id, run_id = await _start(plugin, helper)

    async def chat(**kwargs):
        await answer.wait()
        return _text("done")

    async def slow_permissions(*args):
        await hold.wait()
        return ["All"]

    helper.chat_fn = chat
    helper.resolve_allowed_plugins = slow_permissions
    slow = asyncio.create_task(_resume(plugin, helper, run_id))
    await _settle()
    del helper.resolve_allowed_plugins
    assert (await _resume(plugin, helper, run_id))["success"]
    if other_finishes:
        answer.set()
        await _finish(plugin)
    hold.set()
    assert error in (await slow)["error"]
    answer.set()
    await _finish(plugin)
    assert len(helper.requests) == 2


@pytest.mark.asyncio
async def test_old_task_blocks_resume_and_cannot_spoil_history(tmp_path, agent_db):
    release = asyncio.Event()

    async def stubborn(name, arguments):
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return await _ok_tool(name, arguments)

    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_call("deploy"), _text("done")), stubborn)
    started = await _run(plugin, helper, ITEM, background=True)
    run_id = started["runs"][0]["run_id"]
    await _settle()
    await _manage(plugin, helper, action="cancel", run_id=run_id)
    await asyncio.sleep(0)

    refused = await _resume(plugin, helper, run_id)
    assert "still stopping" in refused["error"]

    release.set()
    await _settle()
    assert (await _resume(plugin, helper, run_id))["success"]
    await _finish(plugin)
    assert len(helper.requests) == 2
    record = _record(plugin, run_id)
    assert (record.status, record.result) == ("completed", "done")
    saved = await plugin._subagent_registry.store.fetch_transcript(run_id, record.scope)
    assert saved["messages"][-1] == {"role": "assistant", "content": "done"}


@pytest.mark.asyncio
async def test_permissions_are_intersected_with_first_run(tmp_path):
    plugin = _plugin(tmp_path)
    helper = _Helper(_script(_call(), RuntimeError("boom")), _ok_tool)
    _group_id, run_id = await _start(plugin, helper)

    async def broken(*args):
        raise OSError("db")

    helper.resolve_allowed_plugins = broken
    assert "Cannot check permissions" in (await _resume(plugin, helper, run_id))["error"]

    del helper.resolve_allowed_plugins
    helper.plugin_manager.get_subagent_function_specs = lambda *a, **k: (
        [{"type": "function", "function": {"name": "other_tool", "parameters": {}}}], {"other.tool"}
    )
    assert "no longer available: dummy.echo" in (await _resume(plugin, helper, run_id))["error"]

    helper.plugin_manager.get_subagent_function_specs = lambda *a, **k: (
        [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("dummy_echo", "other_tool")],
        {"dummy.echo", "other.tool"},
    )
    helper.chat_fn = _script(_text("done"))
    assert (await _resume(plugin, helper, run_id))["success"]
    await _finish(plugin)
    names = {tool["function"]["name"] for tool in helper.requests[-1]["tools"]}
    assert "dummy_echo" in names and "other_tool" not in names


@pytest.mark.asyncio
async def test_run_that_never_started_and_unknown_run_are_refused(tmp_path):
    plugin = _plugin(tmp_path)
    helper = _Helper(_script(), _ok_tool)
    started = await _run(plugin, helper, ITEM, background=True)
    run_id = started["runs"][0]["run_id"]
    await _manage(plugin, helper, action="cancel", run_id=run_id)
    await _settle()

    assert "start a new subagent" in (await _resume(plugin, helper, run_id))["error"]
    assert "not found" in (await _resume(plugin, helper, "sub_nope"))["error"]


@pytest.mark.asyncio
async def test_group_budget_is_kept_and_restored_group_is_reused(tmp_path, agent_db):
    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_text("one", total_tokens=900)), _ok_tool)
    group_id, run_id = await _start(plugin, helper, token_budget=10000)
    await plugin.close_async()

    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(_text("two", total_tokens=50)), _ok_tool)
    assert (await _resume(plugin, helper, run_id, text="go on"))["success"]
    waited = await _manage(plugin, helper, action="wait", group_id=group_id)
    assert (waited["finished"], waited["tokens_used"], waited["subagents"][0]["result"]) == (True, 950, "two")

    plugin._subagent_groups[group_id].tokens_used = 10000
    assert "budget" in (await _resume(plugin, helper, run_id, text="again"))["error"]


def test_check_log_keeps_previous_commands_and_omitted_count():
    previous = [{"tool": "t", "command": str(i), "success": False} for i in range(MAX_CHECKS)]
    log = ResumedCheckLog(previous + [{"omitted": 3}])
    log.record("t", json.dumps({"command": "new"}), {"returncode": 1})
    exported = log.export()
    assert exported[-2]["command"] == "new"
    assert exported[-1] == {"omitted": 4}


TWO = [{"id": "a", "role": "r", "task": "ta"}, {"id": "b", "role": "r", "task": "tb"}]


def _is_a(kwargs):
    return "Task: ta" in kwargs["messages"][1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("what,error", [("reset", "not found"), ("shutdown", "shutting down")])
async def test_reset_or_shutdown_during_resume_does_not_revive_run(tmp_path, agent_db, what, error):
    plugin = _plugin(tmp_path, agent_db)
    helper = _Helper(_script(RuntimeError("boom")), _ok_tool)
    _group_id, run_id = await _start(plugin, helper)
    plugin._subagent_groups.clear()
    registry = plugin._subagent_registry
    fetch = registry.store.fetch_group_runs

    async def interrupted_fetch(*args):
        rows = await fetch(*args)
        if what == "reset":
            plugin._discard_subagent_groups(SCOPE)
            await registry.cancel_scope_async(SCOPE, reason="Session reset", clear=True)
        else:
            await plugin.close_async()
        return rows

    registry.store.fetch_group_runs = interrupted_fetch
    helper.chat_fn = _script()
    assert error in (await _resume(plugin, helper, run_id))["error"]
    assert not registry._runs and not plugin._background_subagent_tasks
    assert len(helper.requests) == 1


@pytest.mark.asyncio
async def test_no_new_subagents_after_shutdown(tmp_path):
    plugin = _plugin(tmp_path)
    helper = _Helper(_script(), _ok_tool)
    await plugin.close_async()
    assert "shutting down" in (await _run(plugin, helper, ITEM))["error"]
    assert not helper.requests


@pytest.mark.asyncio
async def test_resumed_group_with_interrupted_member_sends_notice(tmp_path, agent_db):
    async def never(**kwargs):
        await asyncio.Event().wait()

    plugin = _plugin(tmp_path, agent_db)
    started = await _run(plugin, _Helper(never, _ok_tool), TWO, background=True)
    await _settle()
    await plugin.close_async()

    plugin = _plugin(tmp_path, agent_db)
    plugin.openai = SimpleNamespace(
        bot=SimpleNamespace(send_message=AsyncMock()),
        turn_state_key=lambda chat_id: chat_id,
        session_history_lock=lambda key: asyncio.Lock(),
    )
    helper = _Helper(_script(_text("done")), _ok_tool)
    response = await _resume(plugin, helper, started["runs"][0]["run_id"])
    await _finish(plugin)
    await _settle()
    assert plugin._subagent_groups[response["group_id"]].status == "interrupted"
    plugin.openai.bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_resume_in_working_group_keeps_its_owner(tmp_path):
    async def chat(**kwargs):
        if _is_a(kwargs):
            raise RuntimeError("boom")
        await asyncio.Event().wait()

    plugin = _plugin(tmp_path)
    helper = _Helper(chat, _ok_tool)
    started = await _run(
        plugin, helper, TWO, ctx=_ctx(request_id="goal1"), background=True, stop_on_error="never"
    )
    await _settle()
    assert (await _resume(plugin, helper, started["runs"][0]["run_id"]))["success"]
    await _settle()
    group = plugin._subagent_groups[started["group_id"]]
    assert group.origin_request_id == "goal1"
    plugin._cancel_subagent_groups(origin_request_id="goal1")
    assert group.stopped_reason == "goal_cancelled"
    await plugin.close_async()


@pytest.mark.asyncio
async def test_resume_in_waited_foreground_group_stays_foreground(tmp_path):
    gate = asyncio.Event()
    failed = []

    async def chat(**kwargs):
        if _is_a(kwargs):
            if not failed:
                failed.append(True)
                raise RuntimeError("boom")
            return _text("a again")
        await gate.wait()
        return _text("b done")

    plugin = _plugin(tmp_path)
    helper = _Helper(chat, _ok_tool)
    waiting = asyncio.create_task(_run(plugin, helper, TWO, stop_on_error="never"))
    await _settle()
    (group,) = plugin._subagent_groups.values()
    run_id = group.members[0].record.run_id
    assert (await _resume(plugin, helper, run_id))["success"]
    await _settle()
    record = _record(plugin, run_id)
    assert (group.background, record.background, record.unacknowledged) == (False, False, False)
    resumed_tools = {tool["function"]["name"] for tool in helper.requests[-1]["tools"]}
    assert not any("ask_parent" in name for name in resumed_tools)
    gate.set()
    response = await waiting
    assert [entry["result"] for entry in response["subagents"]] == ["a again", "b done"]


@pytest.mark.asyncio
async def test_later_resume_keeps_files_of_first_attempt(tmp_path):
    async def writes_silently(name, arguments):
        folder = artifact_workspace(str(tmp_path), SCOPE)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "first.txt").write_text("x")
        return await _ok_tool(name, arguments)

    plugin = _plugin(tmp_path)
    helper = _Helper(_script(_call(), RuntimeError("1")), writes_silently)
    _group_id, run_id = await _start(plugin, helper)
    for attempt in ("2", "3"):
        await asyncio.sleep(1.2)
        helper.chat_fn = _script(RuntimeError(attempt))
        await _resume(plugin, helper, run_id)
        await _finish(plugin)
    assert any(path.endswith("first.txt") for path in _record(plugin, run_id).partial_artifacts)


@pytest.mark.asyncio
async def test_hopeless_budget_is_refused_but_reservations_are_not_counted(tmp_path):
    async def big_output(name, arguments):
        return json.dumps({"returncode": 0, "stdout": "y" * 30000, "stderr": ""})

    gate = asyncio.Event()
    a_steps = [_call(), RuntimeError("boom")]

    async def chat(**kwargs):
        if _is_a(kwargs):
            step = a_steps.pop(0) if a_steps else _text("a done", total_tokens=10)
            if isinstance(step, Exception):
                raise step
            return step
        await gate.wait()
        return _text("b done", total_tokens=10)

    plugin = _plugin(tmp_path)
    helper = _Helper(chat, big_output)
    started = await _run(plugin, helper, TWO, background=True, token_budget=200_000, stop_on_error="never")
    await _settle()
    run_id = started["runs"][0]["run_id"]
    group = plugin._subagent_groups[started["group_id"]]

    used, group.tokens_used = group.tokens_used, 195_000
    assert "budget" in (await _resume(plugin, helper, run_id))["error"]
    assert group.stopped_reason is None

    group.tokens_used, group.reserved = used, group.reserved + 190_000
    assert (await _resume(plugin, helper, run_id))["success"]
    group.reserved -= 190_000
    gate.set()
    await _finish(plugin)
