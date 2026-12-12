from __future__ import annotations

import asyncio
import sqlite3
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from bot.plugin_manager import PluginManager
from bot.plugins.hooks import DashboardTaskItem, TasksDashboardPayload
from bot.telegram.admin_controller import AdminPanelMixin
from bot.usage_tracker import (
    UsageTracker,
    _clear_store_cache,
    get_global_usage_summary,
    get_global_usage_summary_async,
)


def _make_message_update(user_id: int) -> SimpleNamespace:
    message = SimpleNamespace(
        reply_text=AsyncMock(),
        message_thread_id=None,
        is_topic_message=False,
        chat=SimpleNamespace(type="private"),
    )
    return SimpleNamespace(
        update_id=100,
        effective_user=SimpleNamespace(id=user_id, username=f"user{user_id}"),
        effective_chat=SimpleNamespace(id=user_id, type="private"),
        effective_message=message,
        message=message,
        callback_query=None,
    )


def _make_callback_update(user_id: int, data: str) -> SimpleNamespace:
    accessible_msg = SimpleNamespace(delete=AsyncMock())
    query = SimpleNamespace(
        data=data,
        message=accessible_msg,
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    return SimpleNamespace(
        update_id=101,
        effective_user=SimpleNamespace(id=user_id, username=f"user{user_id}"),
        effective_chat=SimpleNamespace(id=user_id, type="private"),
        effective_message=accessible_msg,
        message=None,
        callback_query=query,
    )


class _DummyAdminBot(AdminPanelMixin):
    def __init__(self, config: dict, plugin_manager=None):
        self.config = config
        self.openai = SimpleNamespace(plugin_manager=plugin_manager)
        self.db = None


# ---------------------------------------------------------------------------
# 1. UsageTracker global summary tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_global_usage_summary_missing_and_empty_db(tmp_path: Path):
    missing = tmp_path / "does_not_exist.sqlite3"
    res_missing = get_global_usage_summary(missing)
    assert res_missing == {
        "cost_today": 0.0,
        "cost_month": 0.0,
        "tokens_today": 0,
        "tokens_month": 0,
        "active_users_today": 0,
        "active_users_month": 0,
        "top_users_month": [],
    }

    empty_db = tmp_path / "empty.sqlite3"
    sqlite3.connect(str(empty_db)).close()
    res_empty = await get_global_usage_summary_async(empty_db)
    assert res_empty["cost_month"] == 0.0
    assert res_empty["top_users_month"] == []


@pytest.mark.asyncio
async def test_global_usage_summary_aggregates_multi_user_spend(tmp_path: Path):
    _clear_store_cache()
    logs_dir = tmp_path / "usage_logs"
    u1 = UsageTracker(user_id=101, user_name="@alice", logs_dir=str(logs_dir))
    u2 = UsageTracker(user_id=202, user_name="@bob", logs_dir=str(logs_dir))
    u3 = UsageTracker(user_id=303, user_name="@carol", logs_dir=str(logs_dir))

    # Fixed reference date: 2026-06-15
    today = date(2026, 6, 15)
    earlier_this_month = "2026-06-02"
    prev_month = "2026-05-20"

    # Alice: today + earlier this month + prev month
    u1.store.record_event("101", "user", "chat_tokens", 1000, 1.50, event_date=str(today))
    u1.store.record_event("101", "user", "vision_tokens", 500, 0.50, event_date=earlier_this_month)
    u1.store.record_event("101", "user", "chat_tokens", 9999, 9.99, event_date=prev_month)

    # Bob: earlier this month only (highest monthly spend)
    u2.store.record_event("202", "user", "chat_tokens", 4000, 3.25, event_date=earlier_this_month)

    # Carol: today only (lowest monthly spend)
    u3.store.record_event("303", "user", "chat_tokens", 200, 0.25, event_date=str(today))

    db_path = logs_dir / "usage.sqlite3"
    summary = await get_global_usage_summary_async(db_path, top_n=2, today=today)

    assert summary["cost_today"] == pytest.approx(1.75)
    assert summary["cost_month"] == pytest.approx(5.50)
    assert summary["tokens_today"] == 1200
    assert summary["tokens_month"] == 5700
    assert summary["active_users_today"] == 2
    assert summary["active_users_month"] == 3

    top_users = summary["top_users_month"]
    assert len(top_users) == 2
    assert top_users[0] == {
        "user_id": "202",
        "user_name": "@bob",
        "cost_month": pytest.approx(3.25),
        "tokens_month": 4000,
    }
    assert top_users[1] == {
        "user_id": "101",
        "user_name": "@alice",
        "cost_month": pytest.approx(2.00),
        "tokens_month": 1500,
    }
    _clear_store_cache()


# ---------------------------------------------------------------------------
# 2. PluginManager.get_status_summary() & load_errors tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plugin_manager_status_summary_and_load_errors(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()

    (plugins_dir / "good_plug.py").write_text(
        """
from bot.plugins.background import BackgroundTask
from bot.plugins.plugin import Plugin


class GoodPlug(Plugin):
    plugin_id = "good_plug"

    def get_source_name(self):
        return "Good Source"

    def get_spec(self):
        return [
            {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {}}},
            {"name": "pong", "description": "Pong", "parameters": {"type": "object", "properties": {}}},
        ]

    def get_commands(self):
        return [{"command": "good", "description": "Good command", "handler": self._cmd}]

    async def _cmd(self, update, context):
        return None

    def get_background_tasks(self):
        async def _tick(application=None):
            return None

        return [BackgroundTask(name="heartbeat", interval_seconds=60.0, coroutine_factory=_tick)]

    async def execute(self, function_name, helper, **kwargs):
        return {"ok": True}
""".lstrip(),
        encoding="utf-8",
    )

    (plugins_dir / "broken_plug.py").write_text(
        'raise RuntimeError("boom at import")\n',
        encoding="utf-8",
    )

    pm = PluginManager(config={}, plugins_directory=str(plugins_dir))
    assert "broken_plug" in pm.load_errors
    assert "RuntimeError: boom at import" in pm.load_errors["broken_plug"]

    summary_before = pm.get_status_summary()
    assert summary_before["loaded_count"] == 1
    assert summary_before["plugins"] == [
        {
            "name": "good_plug",
            "source_name": "Good Source",
            "tools_count": 2,
            "commands_count": 1,
            "background_tasks_count": 1,
        }
    ]
    assert "broken_plug" in summary_before["load_errors"]
    assert summary_before["active_background_tasks"] == {"count": 0, "names": []}

    await pm.start_background_tasks(application=None)
    try:
        await asyncio.sleep(0)
        summary_running = pm.get_status_summary()
        assert summary_running["active_background_tasks"] == {
            "count": 1,
            "names": ["good_plug.heartbeat"],
        }
    finally:
        await pm.stop_background_tasks(timeout=2.0)

    summary_after = pm.get_status_summary()
    assert summary_after["active_background_tasks"] == {"count": 0, "names": []}


# ---------------------------------------------------------------------------
# 3. AdminPanelMixin (/admin and admin_ui:*) tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_admin_panel_denies_non_admin_for_command_and_callbacks(tmp_path: Path):
    bot = _DummyAdminBot(
        config={
            "admin_user_ids": "1001",
            "usage_db_path": str(tmp_path / "usage.sqlite3"),
        }
    )

    # /admin denied for non-admin
    upd = _make_message_update(user_id=9999)
    await bot.admin_command(upd, None)
    upd.message.reply_text.assert_awaited_once()
    denied_text = upd.message.reply_text.call_args.kwargs["text"]
    assert "Доступ запрещён" in denied_text or "Access denied" in denied_text

    # Callbacks denied for non-admin with alert
    for cb_data in ("admin_ui:spend", "admin_ui:tasks", "admin_ui:plugins", "admin_ui:close"):
        cb_upd = _make_callback_update(user_id=9999, data=cb_data)
        await bot.handle_admin_callback(cb_upd, None)
        cb_upd.callback_query.answer.assert_awaited_once()
        assert cb_upd.callback_query.answer.call_args.kwargs.get("show_alert") is True
        cb_upd.callback_query.edit_message_text.assert_not_awaited()
        cb_upd.callback_query.message.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_admin_panel_renders_spend_tasks_plugins_and_controls(tmp_path: Path):
    _clear_store_cache()
    logs_dir = tmp_path / "usage_logs"
    tracker = UsageTracker(user_id=555, user_name="@tester", logs_dir=str(logs_dir))
    tracker.add_chat_tokens(2000, tokens_price=0.5)

    fake_pm = SimpleNamespace(
        get_status_summary=lambda: {
            "loaded_count": 2,
            "plugins": [
                {
                    "name": "alpha",
                    "source_name": "Alpha Source",
                    "tools_count": 3,
                    "commands_count": 1,
                    "background_tasks_count": 1,
                },
                {
                    "name": "beta",
                    "source_name": "beta",
                    "tools_count": 0,
                    "commands_count": 2,
                    "background_tasks_count": 0,
                },
            ],
            "load_errors": {"broken_mod": "ImportError: missing dep"},
            "active_background_tasks": {"count": 1, "names": ["alpha.worker"]},
        },
        collect_objects=AsyncMock(
            return_value=[
                {
                    "title": "Scheduled Jobs",
                    "items": [{"name": "Daily Digest", "status": "active", "schedule": "09:00"}],
                }
            ]
        ),
    )

    bot = _DummyAdminBot(
        config={
            "admin_user_ids": "1001, 1002",
            "usage_logs_dir": str(logs_dir),
        },
        plugin_manager=fake_pm,
    )

    # /admin -> Spend tab
    cmd_upd = _make_message_update(user_id=1001)
    await bot.admin_command(cmd_upd, None)
    cmd_upd.message.reply_text.assert_awaited_once()
    spend_text = cmd_upd.message.reply_text.call_args.kwargs["text"]
    assert "Расходы / Spend" in spend_text
    assert "@tester" in spend_text
    assert "$1.00" in spend_text
    markup = cmd_upd.message.reply_text.call_args.kwargs["reply_markup"]
    cb_values = [btn.callback_data for row in markup.inline_keyboard for btn in row]
    assert "admin_ui:spend" in cb_values
    assert "admin_ui:tasks" in cb_values
    assert "admin_ui:plugins" in cb_values
    assert "admin_ui:refresh:spend" in cb_values
    assert "admin_ui:close" in cb_values

    # Tasks tab
    tasks_upd = _make_callback_update(user_id=1002, data="admin_ui:tasks")
    await bot.handle_admin_callback(tasks_upd, None)
    tasks_upd.callback_query.answer.assert_awaited_once()
    tasks_text = tasks_upd.callback_query.edit_message_text.call_args.kwargs["text"]
    assert "Задачи / Tasks" in tasks_text
    assert "alpha.worker" in tasks_text
    assert "Scheduled Jobs" in tasks_text
    assert "Daily Digest" in tasks_text
    fake_pm.collect_objects.assert_awaited_once()

    # Plugins tab
    plugins_upd = _make_callback_update(user_id=1001, data="admin_ui:plugins")
    await bot.handle_admin_callback(plugins_upd, None)
    plugins_text = plugins_upd.callback_query.edit_message_text.call_args.kwargs["text"]
    assert "Плагины / Plugins" in plugins_text
    assert "alpha" in plugins_text
    assert "tools: 3, cmds: 1, bg: 1" in plugins_text
    assert "broken_mod" in plugins_text
    assert "ImportError: missing dep" in plugins_text

    # Refresh with "Message is not modified" does not crash
    refresh_upd = _make_callback_update(user_id=1001, data="admin_ui:refresh:plugins")
    refresh_upd.callback_query.edit_message_text.side_effect = BadRequest("Message is not modified")
    await bot.handle_admin_callback(refresh_upd, None)
    refresh_upd.callback_query.answer.assert_awaited_once()

    # Close deletes message
    close_upd = _make_callback_update(user_id=1001, data="admin_ui:close")
    await bot.handle_admin_callback(close_upd, None)
    close_upd.callback_query.answer.assert_awaited_once()
    close_upd.callback_query.message.delete.assert_awaited_once()
    _clear_store_cache()


@pytest.mark.asyncio
async def test_admin_tasks_tab_uses_typed_payload_and_formats_dashboard_task_items(tmp_path: Path):
    items = [
        [
            DashboardTaskItem(
                source="agent_cron",
                category="cron",
                item_id="c1",
                title="Digest <daily> & report",
                status="active",
                schedule_or_meta="09:00 UTC",
            ),
            DashboardTaskItem(
                source="reminders",
                category="reminders",
                item_id="r1",
                title="Pay bills",
                status="pending",
                schedule_or_meta="",
            ),
        ]
    ]
    fake_pm = SimpleNamespace(
        get_status_summary=lambda: {"active_background_tasks": {"count": 0, "names": []}},
        collect_objects=AsyncMock(return_value=items),
    )
    bot = _DummyAdminBot(
        config={
            "admin_user_ids": "1001",
            "bot_language": "ru",
            "usage_db_path": str(tmp_path / "usage.sqlite3"),
        },
        plugin_manager=fake_pm,
    )

    upd = _make_callback_update(user_id=1001, data="admin_ui:tasks")
    await bot.handle_admin_callback(upd, None)

    fake_pm.collect_objects.assert_awaited_once()
    slot, payload = fake_pm.collect_objects.await_args.args
    assert slot == "tasks_dashboard"
    assert fake_pm.collect_objects.await_args.kwargs == {"user_id": None}
    assert isinstance(payload, TasksDashboardPayload)
    assert payload == TasksDashboardPayload(
        user_id=1001,
        chat_id=0,
        bot_language="ru",
        is_admin=True,
        scope="all",
    )

    rendered = upd.callback_query.edit_message_text.await_args.kwargs["text"]
    assert "DashboardTaskItem(" not in rendered
    assert "<code>cron</code>" in rendered
    assert "<b>Digest &lt;daily&gt; &amp; report</b>" in rendered
    assert "[active]" in rendered
    assert "— 09:00 UTC" in rendered
    assert "<code>reminders</code>" in rendered
    assert "<b>Pay bills</b>" in rendered
    assert "[pending]" in rendered


@pytest.mark.asyncio
async def test_admin_close_swallows_bad_request_on_fallback_markup_edit(tmp_path: Path):
    bot = _DummyAdminBot(
        config={
            "admin_user_ids": "1001",
            "usage_db_path": str(tmp_path / "usage.sqlite3"),
        }
    )
    close_upd = _make_callback_update(user_id=1001, data="admin_ui:close")
    close_upd.callback_query.message.delete.side_effect = BadRequest("Message can't be deleted")
    close_upd.callback_query.edit_message_reply_markup.side_effect = BadRequest("Message is not modified")

    await bot.handle_admin_callback(close_upd, None)

    close_upd.callback_query.answer.assert_awaited_once()
    close_upd.callback_query.message.delete.assert_awaited_once()
    close_upd.callback_query.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)

@pytest.mark.asyncio
async def test_admin_group_tasks_passes_chat_id(tmp_path):
    pm = SimpleNamespace(get_status_summary=lambda: {}, collect_objects=AsyncMock(return_value=[]))
    bot = _DummyAdminBot(config={'admin_user_ids': '1001', 'bot_language': 'en'}, plugin_manager=pm)
    update = _make_callback_update(1001, 'admin_ui:tasks')
    update.effective_chat = SimpleNamespace(id=-100, type='supergroup')
    await bot.handle_admin_callback(update, None)
    assert pm.collect_objects.await_args.args[1].chat_id == -100
