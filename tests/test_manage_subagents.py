import asyncio
import importlib.machinery
import importlib.util
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

if importlib.util.find_spec("markdown2") is None:
    _markdown2 = types.ModuleType("markdown2")
    _markdown2.__spec__ = importlib.machinery.ModuleSpec("markdown2", loader=None)
    _markdown2.markdown = lambda text, *args, **kwargs: text
    sys.modules["markdown2"] = _markdown2

from bot.plugins.agent_tools import (
    AgentToolsPlugin,
    MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
    MANAGE_SUBAGENT_WAIT_MAX_SECONDS,
    MANAGE_SUBAGENT_WAIT_MIN_SECONDS,
    _SUBAGENT_STATUS_MARKER,
)
from bot.plugins.db_handle import DbHandle
from bot.plugins.hooks import (
    BeforeChatRequestPayload,
    SessionBeforeDeletePayload,
    SessionResetPayload,
)
from bot.request_context import RequestContext
from bot.utils import compute_session_scope_key


def _make_plugin(tmp_path, *, allowed_plugins=None):
    resolve_mock = AsyncMock(
        return_value=["All"] if allowed_plugins is None else list(allowed_plugins)
    )
    helper = SimpleNamespace(
        resolve_allowed_plugins=resolve_mock,
        config={},
        db=None,
    )
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path))
    return plugin, helper, resolve_mock


def test_manage_subagents_spec_and_dangerous_tools(tmp_path):
    plugin, _, _ = _make_plugin(tmp_path)
    assert "manage_subagents" in AgentToolsPlugin.dangerous_tools

    spec = next(s for s in plugin.get_spec() if s["name"] == "manage_subagents")
    params = spec["parameters"]
    assert params["required"] == ["action"]
    props = params["properties"]
    assert props["action"]["enum"] == [
        "list",
        "status",
        "message",
        "result",
        "wait",
        "cancel",
        "resume",
    ]
    assert props["run_id"]["type"] == "string"
    assert props["text"]["type"] == "string"
    assert props["timeout_seconds"]["minimum"] == MANAGE_SUBAGENT_WAIT_MIN_SECONDS
    assert props["timeout_seconds"]["maximum"] == MANAGE_SUBAGENT_WAIT_MAX_SECONDS
    assert props["timeout_seconds"]["default"] == MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS
    assert props["include_finished"]["type"] == "boolean"
    assert props["include_finished"]["default"] is False


@pytest.mark.asyncio
async def test_manage_subagents_list_and_scope_isolation(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope_a = compute_session_scope_key(10, 42, "s1")
    scope_b = compute_session_scope_key(10, 42, "s2")
    ctx_a = RequestContext(chat_id=10, user_id=42, session_id="s1")

    r1 = plugin._subagent_registry.create_run(
        subagent_id="worker_1",
        role="researcher",
        task="gather facts",
        scope=scope_a,
        chat_id=10,
        user_id=42,
        session_id="s1",
        background=True,
    )
    r2 = plugin._subagent_registry.create_run(
        subagent_id="worker_2",
        role="analyst",
        task="analyze data",
        scope=scope_a,
        chat_id=10,
        user_id=42,
        session_id="s1",
        background=True,
    )
    plugin._subagent_registry.mark_finished(r2.run_id, status="completed", result="done")
    plugin._subagent_registry.create_run(
        subagent_id="other_worker",
        role="other",
        task="other session",
        scope=scope_b,
        chat_id=10,
        user_id=42,
        session_id="s2",
        background=True,
    )

    active_only = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx_a,
        action="list",
    )
    assert active_only["success"] is True
    assert active_only["action"] == "list"
    assert active_only["count"] == 1
    assert active_only["unread_finished_count"] == 1
    assert [r["run_id"] for r in active_only["runs"]] == [r1.run_id]
    assert "recent_steps" not in active_only["runs"][0]
    assert "result" not in active_only["runs"][0]

    with_finished = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx_a,
        action="list",
        include_finished=True,
    )
    assert with_finished["success"] is True
    assert with_finished["count"] == 2
    assert with_finished["unread_finished_count"] == 1
    assert {r["run_id"] for r in with_finished["runs"]} == {r1.run_id, r2.run_id}


@pytest.mark.asyncio
async def test_manage_subagents_status_preserves_unacknowledged_and_enforces_scope(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope_a = compute_session_scope_key(10, 42, "s1")
    ctx_a = RequestContext(chat_id=10, user_id=42, session_id="s1")
    ctx_b = RequestContext(chat_id=99, user_id=42, session_id="s1")

    rec = plugin._subagent_registry.create_run(
        subagent_id="w1",
        role="coder",
        task="write code",
        scope=scope_a,
        background=True,
    )
    plugin._subagent_registry.update_progress(
        rec.run_id,
        rounds_used=2,
        current_action="running tests",
        step_note="pytest passed",
    )
    plugin._subagent_registry.mark_finished(rec.run_id, status="completed", result="all green")
    assert rec.unacknowledged is True

    missing = await plugin.execute(
        "manage_subagents", helper, request_context=ctx_a, action="status"
    )
    assert missing["success"] is False

    wrong_scope = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx_b,
        action="status",
        run_id=rec.run_id,
    )
    assert wrong_scope["success"] is False
    assert "not found" in wrong_scope["error"]

    status_res = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx_a,
        action="status",
        run_id=rec.run_id,
    )
    assert status_res["success"] is True
    assert status_res["action"] == "status"
    assert status_res["run"]["run_id"] == rec.run_id
    assert len(status_res["run"]["recent_steps"]) == 1
    assert status_res["run"]["recent_steps"][0]["note"] == "pytest passed"
    assert "result" not in status_res["run"]
    assert rec.unacknowledged is True


@pytest.mark.asyncio
async def test_manage_subagents_message_inbox_and_answer(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope = compute_session_scope_key(10, 42, "s1")
    ctx = RequestContext(chat_id=10, user_id=42, session_id="s1")

    rec = plugin._subagent_registry.create_run(
        subagent_id="w1",
        role="researcher",
        task="investigate",
        scope=scope,
        background=True,
    )

    # Validation errors
    no_id = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="message", text="hi"
    )
    assert no_id["success"] is False
    no_text = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="message", run_id=rec.run_id, text="   "
    )
    assert no_text["success"] is False

    # Deliver to inbox while running
    inbox_res = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx,
        action="message",
        run_id=rec.run_id,
        text="focus on python 3.12",
    )
    assert inbox_res["success"] is True
    assert inbox_res["action"] == "message"
    assert inbox_res["delivered"] == "inbox"
    assert plugin._subagent_registry.drain_inbox(rec.run_id)[0]["text"] == "focus on python 3.12"

    # Deliver answer when waiting_input
    ask_task = asyncio.create_task(
        plugin._subagent_registry.ask_parent(
            rec.run_id,
            "Which format?",
            options=["JSON", "CSV"],
            timeout_seconds=5.0,
        )
    )
    await asyncio.sleep(0.02)
    assert rec.status == "waiting_input"

    ans_res = await plugin.execute(
        "manage_subagents",
        helper,
        request_context=ctx,
        action="message",
        run_id=rec.run_id,
        text="JSON",
    )
    assert ans_res["success"] is True
    assert ans_res["delivered"] == "answer"
    asked = await ask_task
    assert asked["answered"] is True
    assert asked["answer"] == "JSON"


@pytest.mark.asyncio
async def test_manage_subagents_result_unfinished_and_acknowledged(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope = compute_session_scope_key(10, 42, "s1")
    ctx = RequestContext(chat_id=10, user_id=42, session_id="s1")

    rec = plugin._subagent_registry.create_run(
        subagent_id="w_res",
        role="analyst",
        task="build report",
        scope=scope,
        background=True,
    )

    # While running
    not_ready = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="result", run_id=rec.run_id
    )
    assert not_ready["success"] is False
    assert not_ready["action"] == "result"
    assert not_ready["status"] == "running"
    assert "pending_question" not in not_ready

    # While waiting_input -> includes pending_question
    ask_task = asyncio.create_task(
        plugin._subagent_registry.ask_parent(rec.run_id, "Need date range?", timeout_seconds=5.0)
    )
    await asyncio.sleep(0.02)
    waiting = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="result", run_id=rec.run_id
    )
    assert waiting["success"] is False
    assert waiting["status"] == "waiting_input"
    assert waiting["pending_question"]["question"] == "Need date range?"

    # Finish run
    plugin._subagent_registry.mark_finished(
        rec.run_id,
        status="completed",
        result="Final report text",
        published=[{"path": "/tmp/report.md", "caption": "Report"}],
        partial_artifacts=["/tmp/draft.txt"],
        duration_ms=1234,
    )
    await ask_task
    assert plugin._subagent_registry.unread_finished_count(scope) == 1

    res = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="result", run_id=rec.run_id
    )
    assert res["success"] is True
    assert res["action"] == "result"
    assert res["run_id"] == rec.run_id
    assert res["id"] == "w_res"
    assert res["role"] == "analyst"
    assert res["status"] == "completed"
    assert res["result"] == "Final report text"
    assert res["published"] == [{"path": "/tmp/report.md", "caption": "Report"}]
    assert res["partial_artifacts"] == ["/tmp/draft.txt"]
    assert res["error"] is None
    assert res["duration_ms"] == 1234
    assert res["run"]["unacknowledged"] is False
    assert plugin._subagent_registry.unread_finished_count(scope) == 0


@pytest.mark.asyncio
async def test_manage_subagents_wait_and_timeout_clamping(tmp_path, monkeypatch):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope = compute_session_scope_key(10, 42, "s1")
    ctx = RequestContext(chat_id=10, user_id=42, session_id="s1")

    rec = plugin._subagent_registry.create_run(
        subagent_id="w_wait",
        role="worker",
        task="slow task",
        scope=scope,
        background=True,
    )

    # Check timeout clamping via spy
    seen_timeouts = []
    orig_wait = plugin._subagent_registry.wait_for_run

    async def spy_wait(run_id, *, scope, timeout_seconds=15.0):
        seen_timeouts.append(timeout_seconds)
        return await orig_wait(run_id, scope=scope, timeout_seconds=0.01)

    monkeypatch.setattr(plugin._subagent_registry, "wait_for_run", spy_wait)

    res_low = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=-5
    )
    assert res_low["success"] is True
    assert res_low["action"] == "wait"
    assert res_low["timed_out"] is True

    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=999
    )
    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id
    )
    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=True
    )
    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=False
    )
    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds="abc"
    )
    await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=float("inf")
    )
    assert seen_timeouts == [
        MANAGE_SUBAGENT_WAIT_MIN_SECONDS,
        MANAGE_SUBAGENT_WAIT_MAX_SECONDS,
        MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
        MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
        MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
        MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
        MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
    ]

    # Restore original wait_for_run and verify wakeup on completion
    monkeypatch.setattr(plugin._subagent_registry, "wait_for_run", orig_wait)

    async def finish_soon():
        await asyncio.sleep(0.03)
        plugin._subagent_registry.mark_finished(rec.run_id, status="completed", result="ready")

    finisher = asyncio.create_task(finish_soon())
    waited = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="wait", run_id=rec.run_id, timeout_seconds=5
    )
    await finisher
    assert waited["success"] is True
    assert waited["action"] == "wait"
    assert waited["finished"] is True
    assert waited["run"]["result"] == "ready"
    assert rec.unacknowledged is False


@pytest.mark.asyncio
async def test_manage_subagents_cancel_and_unsupported_action(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope = compute_session_scope_key(10, 42, "s1")
    ctx = RequestContext(chat_id=10, user_id=42, session_id="s1")

    rec = plugin._subagent_registry.create_run(
        subagent_id="w_cancel",
        role="worker",
        task="long job",
        scope=scope,
        background=True,
    )
    bg_task = asyncio.create_task(asyncio.sleep(60))
    plugin._subagent_registry.attach_task(rec.run_id, bg_task)

    cancelled = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="cancel", run_id=rec.run_id
    )
    assert cancelled["success"] is True
    assert cancelled["action"] == "cancel"
    assert cancelled["cancelled"] is True
    assert cancelled["status"] == "cancelled"
    with pytest.raises(asyncio.CancelledError):
        await bg_task

    again = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="cancel", run_id=rec.run_id
    )
    assert again["success"] is True
    assert again["already_finished"] is True
    assert again["cancelled"] is False

    bad = await plugin.execute(
        "manage_subagents", helper, request_context=ctx, action="explode"
    )
    assert bad["success"] is False
    assert "Unsupported action" in bad["error"]


@pytest.mark.asyncio
async def test_on_before_chat_request_subagents_fast_path_injection_idempotency_and_gating(tmp_path):
    plugin, helper, resolve_mock = _make_plugin(tmp_path, allowed_plugins=["agent_tools"])
    base_messages = [
        {"role": "system", "content": "Base prompt mentioning manage_plan_tasks."},
        {"role": "user", "content": "Hello"},
    ]
    payload = BeforeChatRequestPayload(
        chat_id=10, user_id=42, session_id="s1", request_id="req-1"
    )

    # 1. Fast-path: no runs -> returns None without calling resolve_allowed_plugins
    assert await plugin._on_before_chat_request_subagents(base_messages, payload) is None
    assert resolve_mock.await_count == 0

    # 2. Fast-path: chat_id is None -> returns None without calling resolve_allowed_plugins
    assert await plugin._on_before_chat_request_subagents(
        base_messages,
        BeforeChatRequestPayload(chat_id=None, user_id=42, session_id="s1", request_id="req-2"),
    ) is None
    assert resolve_mock.await_count == 0

    # 3. Create active run -> injects summary before last user message
    scope = compute_session_scope_key(10, 42, "s1")
    rec = plugin._subagent_registry.create_run(
        subagent_id="w1",
        role="researcher",
        task="find docs",
        scope=scope,
        background=True,
    )
    updated = await plugin.on_before_chat_request(base_messages, payload)
    assert updated is not None
    assert resolve_mock.await_count == 1
    assert len(updated) == 3
    # Inserted right before the trailing user message via _dynamic_insert_index
    assert updated[1]["role"] == "system"
    assert updated[1]["content"].startswith(_SUBAGENT_STATUS_MARKER)
    assert rec.run_id in updated[1]["content"]
    assert "agent_tools.manage_subagents" in updated[1]["content"]
    assert updated[2] == {"role": "user", "content": "Hello"}

    # 4. Idempotency: calling again on updated messages returns None without calling resolve_allowed_plugins
    resolve_mock.reset_mock()
    assert await plugin._on_before_chat_request_subagents(updated, payload) is None
    assert resolve_mock.await_count == 0

    # 5. Mode gating: agent_tools not allowed -> returns None
    resolve_mock.return_value = ["web_search"]
    assert await plugin._on_before_chat_request_subagents(base_messages, payload) is None
    assert resolve_mock.await_count == 1

    # 6. Finish and acknowledge -> no longer injects
    resolve_mock.return_value = ["agent_tools"]
    plugin._subagent_registry.mark_finished(rec.run_id, status="completed", result="done")
    assert await plugin._on_before_chat_request_subagents(base_messages, payload) is not None
    plugin._subagent_registry.acknowledge_run(rec.run_id, scope=scope)
    resolve_mock.reset_mock()
    assert await plugin._on_before_chat_request_subagents(base_messages, payload) is None
    assert resolve_mock.await_count == 0


@pytest.mark.asyncio
async def test_on_before_chat_request_subagents_empty_summary_returns_none(tmp_path, monkeypatch):
    plugin, _, resolve_mock = _make_plugin(tmp_path, allowed_plugins=["agent_tools"])
    base_messages = [
        {"role": "system", "content": "Base prompt."},
        {"role": "user", "content": "Hello"},
    ]
    payload = BeforeChatRequestPayload(
        chat_id=10, user_id=42, session_id="s1", request_id="req-empty"
    )
    monkeypatch.setattr(plugin._subagent_registry, "has_pending_summary", lambda scope: True)
    monkeypatch.setattr(plugin._subagent_registry, "format_scope_summary", lambda scope: "")

    result = await plugin._on_before_chat_request_subagents(base_messages, payload)
    assert result is None
    assert resolve_mock.await_count == 1


@pytest.mark.asyncio
async def test_manage_subagents_scope_isolation_all_actions(tmp_path):
    plugin, helper, _ = _make_plugin(tmp_path)
    scope_a = compute_session_scope_key(10, 42, "s1")
    ctx_b = RequestContext(chat_id=99, user_id=42, session_id="s1")

    running = plugin._subagent_registry.create_run(
        subagent_id="w_run", role="worker", task="run", scope=scope_a, background=True
    )
    finished = plugin._subagent_registry.create_run(
        subagent_id="w_done", role="worker", task="done", scope=scope_a, background=True
    )
    plugin._subagent_registry.mark_finished(finished.run_id, status="completed", result="secret")

    listed = await plugin.execute(
        "manage_subagents", helper, request_context=ctx_b, action="list", include_finished=True
    )
    assert listed["success"] is True
    assert listed["runs"] == []
    assert listed["count"] == 0
    assert listed["unread_finished_count"] == 0

    for action, extra in [
        ("status", {"run_id": running.run_id}),
        ("message", {"run_id": running.run_id, "text": "hello"}),
        ("result", {"run_id": finished.run_id}),
        ("wait", {"run_id": running.run_id, "timeout_seconds": 1}),
        ("cancel", {"run_id": running.run_id}),
    ]:
        res = await plugin.execute(
            "manage_subagents", helper, request_context=ctx_b, action=action, **extra
        )
        assert res["success"] is False, f"Expected scope isolation failure for action={action}"
        assert res["action"] == action
        assert "not found" in res["error"]

    # Original runs in scope_a must remain untouched
    assert running.status == "running"
    assert running.inbox == []
    assert finished.unacknowledged is True


@pytest.mark.asyncio
async def test_lifecycle_close_and_close_async_cancel_subagents(tmp_path):
    plugin, _, _ = _make_plugin(tmp_path)
    scope = compute_session_scope_key(10, 42, "s1")

    r1 = plugin._subagent_registry.create_run(
        subagent_id="w1", role="worker", task="t1", scope=scope, background=True
    )
    t1 = asyncio.create_task(asyncio.sleep(60))
    plugin._subagent_registry.attach_task(r1.run_id, t1)

    plugin.close()
    assert plugin._subagent_registry.list_runs(scope, include_finished=True) == []
    with pytest.raises(asyncio.CancelledError):
        await t1

    r2 = plugin._subagent_registry.create_run(
        subagent_id="w2", role="worker", task="t2", scope=scope, background=True
    )
    t2 = asyncio.create_task(asyncio.sleep(60))
    plugin._subagent_registry.attach_task(r2.run_id, t2)

    await plugin.close_async()
    assert plugin._subagent_registry.list_runs(scope, include_finished=True) == []
    assert t2.cancelled()


@pytest.mark.asyncio
async def test_on_session_reset_and_before_delete_cleanup_subagents(tmp_path):
    plugin, _, _ = _make_plugin(tmp_path)
    # Note: db_handle is intentionally None to verify reset runs BEFORE db_handle check
    assert plugin.db_handle is None

    scope_a = compute_session_scope_key(10, 42, "s1")
    scope_b = compute_session_scope_key(20, 42, "s1")
    r_a = plugin._subagent_registry.create_run(
        subagent_id="wa", role="worker", task="ta", scope=scope_a, background=True
    )
    t_a = asyncio.create_task(asyncio.sleep(60))
    plugin._subagent_registry.attach_task(r_a.run_id, t_a)

    r_b = plugin._subagent_registry.create_run(
        subagent_id="wb", role="worker", task="tb", scope=scope_b, background=True
    )

    # request_start must NOT cancel subagents
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, session_id="s1", reason="request_start", terminal_only=False)
    )
    assert plugin._subagent_registry.get_run(r_a.run_id, scope=scope_a) is not None
    assert not t_a.cancelled()

    # final_delivery with terminal_only=False must NOT cancel background subagents
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, session_id="s1", reason="final_delivery", terminal_only=False)
    )
    assert plugin._subagent_registry.get_run(r_a.run_id, scope=scope_a) is not None
    assert not t_a.cancelled()

    # terminal_only=True must NOT cancel subagents
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, session_id="s1", reason="final_delivery", terminal_only=True)
    )
    assert plugin._subagent_registry.get_run(r_a.run_id, scope=scope_a) is not None
    assert not t_a.cancelled()

    # Full reset (reason != request_start, terminal_only=False) cancels and clears scope_a only
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, session_id="s1", reason="new_session", terminal_only=False)
    )
    assert t_a.cancelled()
    assert plugin._subagent_registry.list_runs(scope_a, include_finished=True) == []
    assert plugin._subagent_registry.get_run(r_b.run_id, scope=scope_b) is not None

    # on_session_before_delete with is_deletion=False does nothing
    await plugin.on_session_before_delete(
        SessionBeforeDeletePayload(
            chat_id=20, user_id=42, session_id="s1", messages=[], is_deletion=False
        )
    )
    assert plugin._subagent_registry.get_run(r_b.run_id, scope=scope_b) is not None

    # on_session_before_delete with is_deletion=True clears chat scope
    await plugin.on_session_before_delete(
        SessionBeforeDeletePayload(
            chat_id=20, user_id=42, session_id="s1", messages=[], is_deletion=True
        )
    )
    assert plugin._subagent_registry.list_runs(scope_b, include_finished=True) == []

    # on_session_before_delete with chat_id=None clears user-scoped runs as well
    user_scope = compute_session_scope_key(None, 77, "s_del")
    r_u = plugin._subagent_registry.create_run(
        subagent_id="wu", role="worker", task="tu", scope=user_scope, background=True
    )
    t_u = asyncio.create_task(asyncio.sleep(60))
    plugin._subagent_registry.attach_task(r_u.run_id, t_u)

    await plugin.on_session_before_delete(
        SessionBeforeDeletePayload(
            chat_id=None, user_id=77, session_id="s_del", messages=[], is_deletion=True
        )
    )
    assert t_u.cancelled()
    assert plugin._subagent_registry.list_runs(user_scope, include_finished=True) == []


@pytest.mark.asyncio
async def test_end_to_end_background_subagent_public_api_lifecycle(tmp_path):
    """Full E2E lifecycle through AgentToolsPlugin public API:
    run_subagents(background=True) -> on_before_chat_request -> ask_parent ->
    manage_subagents(wait/list/status/message[answer]/message[inbox]) ->
    completion -> on_before_chat_request -> manage_subagents(result) ->
    on_before_chat_request returns None.
    """
    round2_entered = asyncio.Event()
    allow_round2_finish = asyncio.Event()
    seen_round_messages: list[list[dict]] = []

    def _tool_call_response(call_id: str, name: str, args: dict):
        tc = SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
        )

    def _text_response(text: str):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=[]))]
        )

    call_idx = 0

    async def fake_chat_completion(**kwargs):
        nonlocal call_idx
        call_idx += 1
        msgs = list(kwargs.get("messages") or [])
        seen_round_messages.append(msgs)
        if call_idx == 1:
            return _tool_call_response(
                "call_ask_1",
                "agent_tools_ask_parent",
                {
                    "question": "Use SQLite or JSON?",
                    "context": "Need storage format",
                    "options": ["SQLite", "JSON"],
                },
            )
        if call_idx == 2:
            round2_entered.set()
            await allow_round2_finish.wait()
            return _tool_call_response(
                "call_echo_1",
                "demo_echo",
                {"text": "step2"},
            )
        return _text_response("Final answer with SQLite and extra guidance")

    async def fake_call_function(name, arguments, helper, **kwargs):
        return json.dumps({"ok": True, "echo": name})

    plugin_manager = SimpleNamespace(
        get_subagent_function_specs=lambda *args, **kwargs: (
            [
                {
                    "type": "function",
                    "function": {
                        "name": "demo_echo",
                        "description": "Echo tool",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            {"demo.echo", "demo_echo"},
        ),
        call_function=fake_call_function,
        get_plugin=lambda _pid: None,
    )
    helper = SimpleNamespace(
        resolve_allowed_plugins=AsyncMock(return_value=["All"]),
        get_current_model=lambda _uid: "gpt-4o-mini",
        get_output_max_tokens=lambda: 512,
        chat_completion=fake_chat_completion,
        plugin_manager=plugin_manager,
        config={"model_choices": ["gpt-4o-mini"]},
        model="gpt-4o-mini",
        db=None,
    )
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path))

    ctx = RequestContext(chat_id=101, user_id=202, session_id="e2e_s1", message_id=1)
    base_messages = [
        {"role": "system", "content": "Base prompt with manage_plan_tasks."},
        {"role": "user", "content": "Check subagent status"},
    ]
    payload = BeforeChatRequestPayload(
        chat_id=101, user_id=202, session_id="e2e_s1", request_id="req_e2e"
    )

    try:
        # 1. Start background subagent via public execute()
        started = await plugin.execute(
            "run_subagents",
            helper,
            request_context=ctx,
            background=True,
            subagents=[
                {
                    "id": "researcher",
                    "role": "Researcher",
                    "task": "Pick storage format and summarize",
                }
            ],
        )
        assert started["success"] is True
        assert started["background"] is True
        assert len(started["runs"]) == 1
        run_id = started["runs"][0]["run_id"]

        # 2. Wait until subagent asks parent (waiting_input)
        waited = await plugin.execute(
            "manage_subagents",
            helper,
            request_context=ctx,
            action="wait",
            run_id=run_id,
            timeout_seconds=5,
        )
        assert waited["success"] is True
        assert waited["waiting_input"] is True
        assert waited["finished"] is False
        assert waited["run"]["pending_question"]["question"] == "Use SQLite or JSON?"

        # 3. on_before_chat_request injects [subagent-status] with waiting_input question
        mutated_waiting = await plugin.on_before_chat_request(base_messages, payload)
        assert mutated_waiting is not None
        status_msgs = [
            m["content"]
            for m in mutated_waiting
            if m.get("role") == "system"
            and str(m.get("content") or "").startswith(_SUBAGENT_STATUS_MARKER)
        ]
        assert len(status_msgs) == 1
        assert run_id in status_msgs[0]
        assert "[waiting_input]" in status_msgs[0]
        assert "Use SQLite or JSON?" in status_msgs[0]

        # 4. list & status see waiting_input and recent_steps
        listed = await plugin.execute(
            "manage_subagents", helper, request_context=ctx, action="list"
        )
        assert listed["success"] is True
        assert listed["count"] == 1
        assert listed["runs"][0]["run_id"] == run_id
        assert listed["runs"][0]["status"] == "waiting_input"

        status_res = await plugin.execute(
            "manage_subagents", helper, request_context=ctx, action="status", run_id=run_id
        )
        assert status_res["success"] is True
        assert status_res["run"]["status"] == "waiting_input"
        assert isinstance(status_res["run"]["recent_steps"], list)

        # 5. Reply to waiting_input (delivered as answer)
        reply_res = await plugin.execute(
            "manage_subagents",
            helper,
            request_context=ctx,
            action="message",
            run_id=run_id,
            text="Use SQLite",
        )
        assert reply_res["success"] is True
        assert reply_res["delivered"] == "answer"

        # Wait until round 2 starts, then send an inbox clarification while running
        await asyncio.wait_for(round2_entered.wait(), timeout=5.0)
        steer_res = await plugin.execute(
            "manage_subagents",
            helper,
            request_context=ctx,
            action="message",
            run_id=run_id,
            text="Keep summary under 3 bullets",
        )
        assert steer_res["success"] is True
        assert steer_res["delivered"] == "inbox"
        allow_round2_finish.set()

        # Wait for subagent completion (without acknowledging via result yet? wait acknowledges,
        # so wait on the underlying task directly to also verify unread on_before_chat_request)
        bg_tasks = list(plugin._background_subagent_tasks)
        if bg_tasks:
            await asyncio.wait_for(asyncio.gather(*bg_tasks), timeout=5.0)

        # Verify round 3 received [Parent clarification] from inbox
        assert len(seen_round_messages) == 3
        assert any(
            m.get("role") == "user"
            and "[Parent clarification]" in str(m.get("content") or "")
            and "Keep summary under 3 bullets" in str(m.get("content") or "")
            for m in seen_round_messages[2]
        )

        # 6. on_before_chat_request shows unread completed run before result is fetched
        mutated_done = await plugin.on_before_chat_request(base_messages, payload)
        assert mutated_done is not None
        done_status_msgs = [
            m["content"]
            for m in mutated_done
            if m.get("role") == "system"
            and str(m.get("content") or "").startswith(_SUBAGENT_STATUS_MARKER)
        ]
        assert len(done_status_msgs) == 1
        assert run_id in done_status_msgs[0]
        assert "[completed]" in done_status_msgs[0]

        # 7. Fetch result via manage_subagents(action="result") -> marks acknowledged
        result_res = await plugin.execute(
            "manage_subagents", helper, request_context=ctx, action="result", run_id=run_id
        )
        assert result_res["success"] is True
        assert result_res["status"] == "completed"
        assert "Final answer with SQLite" in result_res["result"]
        assert result_res["run"]["unacknowledged"] is False

        # 8. Subsequent on_before_chat_request returns None (nothing pending/unread)
        mutated_after = await plugin.on_before_chat_request(base_messages, payload)
        assert mutated_after is None
    finally:
        allow_round2_finish.set()
        await plugin.close_async()


def _make_persistent_plugin(tmp_path, db):
    helper = SimpleNamespace(resolve_allowed_plugins=AsyncMock(return_value=["All"]), config={}, db=db)
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(db))
    return plugin, helper


async def _manage(plugin, helper, *, chat_id=10, **kwargs):
    return await plugin.execute(
        "manage_subagents",
        helper,
        request_context=RequestContext(chat_id=chat_id, user_id=42, session_id="s1", request_id="r"),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_results_survive_restart_and_stay_scoped(tmp_path, agent_db):
    first, helper = _make_persistent_plugin(tmp_path, agent_db)
    scope = compute_session_scope_key(10, 42, "s1")
    registry = first._subagent_registry
    done = registry.create_run(subagent_id="d", role="worker", task="t", scope=scope, background=True)
    registry.mark_finished(done.run_id, status="completed", result="answer",
                           executed_checks=[{"tool": "a"}])
    live = registry.create_run(subagent_id="l", role="worker", task="t", scope=scope, background=True)
    await registry.store.flush()

    second, helper = _make_persistent_plugin(tmp_path, agent_db)
    summary = await second.on_before_chat_request(
        [{"role": "user", "content": "hi"}],
        BeforeChatRequestPayload(chat_id=10, user_id=42, session_id="s1", request_id="r"),
    )
    assert any("interrupted" in str(m.get("content")) for m in summary)

    listed = await _manage(second, helper, action="list", include_finished=True)
    assert [(r["run_id"], r["status"]) for r in listed["runs"]] == [
        (done.run_id, "completed"), (live.run_id, "interrupted"),
    ]
    assert "executed_checks" not in listed["runs"][0]
    assert listed["unread_finished_count"] == 2
    for action in ("status", "wait", "result"):
        response = await _manage(second, helper, action=action, run_id=done.run_id)
        assert response["run"]["executed_checks"] == [{"tool": "a"}]
    assert response["result"] == "answer"
    assert response["executed_checks"] == [{"tool": "a"}]

    for action in ("status", "wait", "result", "cancel"):
        foreign = await _manage(second, helper, chat_id=20, action=action, run_id=done.run_id)
        assert foreign["success"] is False and "not found" in foreign["error"]
    assert (await _manage(second, helper, chat_id=20, action="list", include_finished=True))["runs"] == []
    await second._subagent_registry.store.flush()

    third, helper = _make_persistent_plugin(tmp_path, agent_db)
    listed = await _manage(third, helper, action="list", include_finished=True)
    assert {r["run_id"]: r["unacknowledged"] for r in listed["runs"]} == {
        done.run_id: False, live.run_id: True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("hook", ["reset", "delete"])
async def test_session_cleanup_removes_stored_runs(tmp_path, agent_db, hook):
    first, _ = _make_persistent_plugin(tmp_path, agent_db)
    scope = compute_session_scope_key(10, 42, "s1")
    run = first._subagent_registry.create_run(subagent_id="d", role="w", task="t", scope=scope)
    first._subagent_registry.mark_finished(run.run_id, status="completed")
    await first._subagent_registry.store.flush()

    # После перезапуска в памяти пусто, чистить нужно и базу
    second, helper = _make_persistent_plugin(tmp_path, agent_db)
    if hook == "reset":
        await second.on_session_reset(SessionResetPayload(
            chat_id=10, user_id=42, session_id="s1", reason="new_session", terminal_only=False,
        ))
    else:
        await second.on_session_before_delete(SessionBeforeDeletePayload(
            chat_id=10, user_id=42, session_id="s1", messages=[], is_deletion=True,
        ))
    assert (await _manage(second, helper, action="list", include_finished=True))["runs"] == []


@pytest.mark.asyncio
async def test_close_async_stores_interrupted_with_late_checks(tmp_path, agent_db):
    plugin, _ = _make_persistent_plugin(tmp_path, agent_db)
    registry = plugin._subagent_registry
    run = registry.create_run(subagent_id="l", role="w", task="t", scope="sc", background=True)

    async def worker():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            registry.mark_finished(run.run_id, status="cancelled", executed_checks=[{"tool": "a"}])
            raise

    task = asyncio.create_task(worker())
    registry.attach_task(run.run_id, task)
    await asyncio.sleep(0)
    await plugin.close_async()

    with agent_db.get_connection() as conn:
        row = conn.execute("SELECT status, unacknowledged, executed_checks FROM agent_subagent_runs").fetchone()
    assert (row["status"], row["unacknowledged"]) == ("interrupted", 1)
    assert json.loads(row["executed_checks"]) == [{"tool": "a"}]


@pytest.mark.asyncio
async def test_repeated_initialize_keeps_live_runs(tmp_path, agent_db):
    plugin, helper = _make_persistent_plugin(tmp_path, agent_db)
    run = plugin._subagent_registry.create_run(subagent_id="l", role="w", task="t", scope="sc")
    await plugin._subagent_registry.store.flush()

    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    assert run.status == "running"
    row = await plugin._subagent_registry.store.fetch_run(run.run_id, "sc")
    assert row["status"] == "running"
