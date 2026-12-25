"""Сообщение в чат о конце фоновой группы субагентов."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.i18n import localized_text, reset_current_language, set_current_language
from bot.llm.history_state import HistoryStateMixin
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.agent_tools import subagent_groups as groups_mod
from bot.plugins.db_handle import DbHandle
from bot.plugins.hooks import SessionResetPayload
from tests.test_subagent_groups import SCOPE, _ctx, _Gate, _Helper, _items, _manage, _run, _settle, _status_error, _task_of, _text
from tests.test_subagent_resume import _call, _ok_tool


class _NotifyHelper(_Helper, HistoryStateMixin):
    """Замки чата настоящие, как у OpenAIHelper; бот записывает отправки."""

    def __init__(self, chat_fn, db):
        super().__init__(chat_fn)
        self.db = db
        self.bot = SimpleNamespace(send_message=AsyncMock())


async def _answer(**kwargs):
    return _text(f"done {_task_of(kwargs)}")


def _setup(tmp_path, db, chat_fn=_answer):
    helper = _NotifyHelper(chat_fn, db)
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(db))
    return plugin, helper


def _sent(helper):
    return [call.kwargs for call in helper.bot.send_message.await_args_list]


def _stored_notified(db):
    with db.get_connection() as conn:
        return [row[0] for row in conn.execute("SELECT notified FROM agent_subagent_groups")]


async def _finish(plugin):
    await _settle()
    await plugin._subagent_registry.store.flush()


@pytest.mark.asyncio
async def test_one_message_for_finished_background_group(tmp_path, agent_db):
    plugin, helper = _setup(tmp_path, agent_db)

    # Участники заканчиваются одновременно, сообщение всё равно одно
    await _run(plugin, helper, _items(3), _ctx(message_id=7, request_id="r"), background=True)
    await _finish(plugin)

    assert _sent(helper) == [{
        "chat_id": 10,
        "text": localized_text("agent_tools_subagents_finished", "en").format(
            completed=3, total=3, failed=0, cancelled=0
        ),
        "reply_to_message_id": 7,
        "allow_sending_without_reply": True,
    }]
    assert _stored_notified(agent_db) == [1]


@pytest.mark.parametrize("flags,background", [
    ({}, False),
    ({"background": True}, True),
    ({"autonomous": True}, True),
])
@pytest.mark.asyncio
async def test_no_message_for_foreground_group_or_background_turn(tmp_path, agent_db, flags, background):
    plugin, helper = _setup(tmp_path, agent_db)

    await _run(plugin, helper, _items(2), _ctx(**flags), background=background)
    await _finish(plugin)

    assert _sent(helper) == []


@pytest.mark.parametrize("state_key", [None, "side"])
@pytest.mark.parametrize("action", [None, "wait", "result"])
@pytest.mark.asyncio
async def test_message_waits_for_parent_turn(tmp_path, agent_db, state_key, action):
    plugin, helper = _setup(tmp_path, agent_db)

    async def _turn():
        async with helper.session_history_lock(10):
            started = await _run(plugin, helper, _items(2), background=True)
            await _finish(plugin)
            assert _sent(helper) == []
            if action:
                await _manage(plugin, helper, action=action, group_id=started["group_id"])

    if state_key:
        with helper.chat_state_scope(state_key):
            await _turn()
    else:
        await _turn()
    await _finish(plugin)

    assert len(_sent(helper)) == (0 if action else 1)


@pytest.mark.asyncio
async def test_truncated_group_result_counts_as_read(tmp_path, agent_db):
    async def _long(**kwargs):
        return _text("x" * 60_000)

    plugin, helper = _setup(tmp_path, agent_db, _long)
    async with helper.session_history_lock(10):
        started = await _run(plugin, helper, _items(5), background=True)
        await _finish(plugin)
        result = await _manage(plugin, helper, action="result", group_id=started["group_id"])
        assert any(entry.get("result_truncated") for entry in result["subagents"])
    await _finish(plugin)

    assert _sent(helper) == []


@pytest.mark.parametrize("read,messages", [(1, 1), (2, 0)])
@pytest.mark.asyncio
async def test_runs_read_one_by_one(tmp_path, agent_db, read, messages):
    plugin, helper = _setup(tmp_path, agent_db)
    async with helper.session_history_lock(10):
        started = await _run(plugin, helper, _items(2), background=True)
        await _finish(plugin)
        for run in started["runs"][:read]:
            await _manage(plugin, helper, action="result", run_id=run["run_id"])
    await _finish(plugin)

    assert len(_sent(helper)) == messages


@pytest.mark.parametrize("how", ["cancel", "reset", "reset_after_finish", "shutdown"])
@pytest.mark.asyncio
async def test_no_message_after_cancel_reset_or_shutdown(tmp_path, agent_db, how):
    gate = _Gate()
    if how == "reset_after_finish":
        gate.open.set()
    plugin, helper = _setup(tmp_path, agent_db, gate.chat)
    async with helper.session_history_lock(10):
        started = await _run(plugin, helper, _items(2), background=True)
        await _settle()
        if how == "cancel":
            await _manage(plugin, helper, action="cancel", group_id=started["group_id"])
        elif how == "shutdown":
            await plugin.close_async()
        else:
            await plugin.on_session_reset(SessionResetPayload(
                chat_id=10, user_id=42, session_id="s1", reason="reset", terminal_only=False,
            ))
        await _settle()
    await _settle()

    assert _sent(helper) == []


@pytest.mark.parametrize("error,mode,reason_key", [
    (_status_error(402), "critical", "agent_tools_subagents_stop_provider"),
    (RuntimeError("boom"), "any", "agent_tools_subagents_stop_error"),
    (None, "critical", "agent_tools_subagents_stop_budget"),
])
@pytest.mark.asyncio
async def test_stop_reason_in_user_language(tmp_path, agent_db, error, mode, reason_key):
    async def _chat(**kwargs):
        if error is not None:
            raise error
        return _text("done", 20_000)

    plugin, helper = _setup(tmp_path, agent_db, _chat)
    budget = {"token_budget": 10_000} if error is None else {}
    token = set_current_language("ru")
    try:
        await _run(plugin, helper, _items(12), background=True, stop_on_error=mode, **budget)
    finally:
        reset_current_language(token)
    await _finish(plugin)

    [message] = _sent(helper)
    reason, summary = message["text"].split("\n")
    assert reason == localized_text(reason_key, "ru")
    assert summary.startswith("🤖 Фоновые задачи завершены")
    assert summary.endswith("Напишите мне, чтобы получить результаты.")
    assert plugin._subagent_registry.unread_finished_count(SCOPE) > 0


@pytest.mark.asyncio
async def test_send_failure_is_logged_and_not_retried(tmp_path, agent_db, caplog):
    plugin, helper = _setup(tmp_path, agent_db)
    helper.bot.send_message.side_effect = RuntimeError("network down")

    with caplog.at_level(logging.WARNING):
        await _run(plugin, helper, _items(1), background=True)
        await _finish(plugin)

    assert helper.bot.send_message.await_count == 1
    assert "Failed to send subagent group notice" in caplog.text
    assert plugin._background_subagent_tasks == set()
    assert plugin._subagent_registry.unread_finished_count(SCOPE) == 1


@pytest.mark.asyncio
async def test_successful_send_logs_no_errors(tmp_path, agent_db, caplog):
    plugin, helper = _setup(tmp_path, agent_db)

    with caplog.at_level(logging.ERROR):
        await _run(plugin, helper, _items(1), background=True)
        await _finish(plugin)

    assert len(_sent(helper)) == 1
    assert [r.getMessage() for r in caplog.records if r.name == "asyncio"] == []


@pytest.mark.asyncio
async def test_group_with_pending_message_is_not_evicted(tmp_path, agent_db, monkeypatch):
    monkeypatch.setattr(groups_mod, "KEPT_FINISHED_GROUPS", 1)
    plugin, helper = _setup(tmp_path, agent_db)

    async with helper.session_history_lock(10):
        for request_id in ("a", "b", "c"):
            await _run(plugin, helper, _items(1), _ctx(request_id=request_id), background=True)
            await _finish(plugin)
        assert len(plugin._subagent_groups) == 3
        await plugin.on_session_reset(SessionResetPayload(
            chat_id=10, user_id=42, session_id="s1", reason="reset", terminal_only=False,
        ))
    await _finish(plugin)

    assert _sent(helper) == []


@pytest.mark.parametrize("failure", ["lock", "send"])
@pytest.mark.asyncio
async def test_failed_messages_do_not_keep_groups(tmp_path, agent_db, monkeypatch, failure):
    monkeypatch.setattr(groups_mod, "KEPT_FINISHED_GROUPS", 1)
    plugin, helper = _setup(tmp_path, agent_db)
    if failure == "lock":
        helper.session_history_lock = lambda chat_id: (_ for _ in ()).throw(RuntimeError("no lock"))
    else:
        helper.bot.send_message.side_effect = RuntimeError("network down")

    for request_id in ("a", "b", "c", "d"):
        await _run(plugin, helper, _items(1), _ctx(request_id=request_id), background=True)
        await _finish(plugin)

    # Последняя законченная и новая
    assert len(plugin._subagent_groups) == 2


@pytest.mark.asyncio
async def test_message_describes_the_latest_finish_after_resume(tmp_path, agent_db):
    steps = [_call(), RuntimeError("boom"), _text("fixed")]

    async def chat(**kwargs):
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    plugin, helper = _setup(tmp_path, agent_db, chat)
    helper.plugin_manager = _Helper(chat, _ok_tool).plugin_manager
    async with helper.session_history_lock(10):
        started = await _run(plugin, helper, _items(1), background=True)
        await _finish(plugin)
        response = await _manage(
            plugin, helper, action="resume", run_id=started["runs"][0]["run_id"]
        )
        assert response["success"], response
        await _finish(plugin)
    await _finish(plugin)

    assert [message["text"] for message in _sent(helper)] == [
        localized_text("agent_tools_subagents_finished", "en").format(
            completed=1, total=1, failed=0, cancelled=0
        )
    ]
