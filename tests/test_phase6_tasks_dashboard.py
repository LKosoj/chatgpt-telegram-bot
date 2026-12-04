from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import InlineKeyboardMarkup

from bot.database import Database
from bot.plugin_manager import PluginManager
from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.db_handle import DbHandle
from bot.plugins.hooks import DashboardTaskItem, PromptFragmentPayload, TasksDashboardPayload
from bot.plugins.reminders import RemindersPlugin
from bot.telegram.tasks_controller import TasksDashboardMixin


@pytest.fixture()
def dashboard_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks_dashboard.db"))
    Database._reset_singleton()
    db = Database()
    with db.get_connection() as conn:
        for plugin_cls in (RemindersPlugin, AgentCronPlugin, AgentToolsPlugin):
            for stmt in plugin_cls().register_schema():
                conn.execute(stmt)
    yield db
    Database._reset_singleton()


def _flatten_callbacks(markup: InlineKeyboardMarkup) -> list[str]:
    return [btn.callback_data for row in markup.inline_keyboard for btn in row]


def _make_command_update(*, chat_id: int = 100, user_id: int = 42, message_id: int = 10):
    user = SimpleNamespace(id=user_id)
    chat = SimpleNamespace(id=chat_id)
    message = SimpleNamespace(
        from_user=user,
        chat=chat,
        chat_id=chat_id,
        message_id=message_id,
        is_topic_message=False,
        message_thread_id=None,
        text="/tasks",
        reply_to_message=None,
        reply_text=AsyncMock(),
    )
    return SimpleNamespace(
        message=message,
        effective_message=message,
        effective_chat=chat,
        effective_user=user,
        callback_query=None,
    )


def _make_callback_update(
    data: str,
    *,
    chat_id: int = 100,
    user_id: int = 42,
    origin_user_id: int | None = None,
):
    user = SimpleNamespace(id=user_id)
    chat = SimpleNamespace(id=chat_id)
    reply_to = (
        SimpleNamespace(from_user=SimpleNamespace(id=origin_user_id))
        if origin_user_id is not None
        else None
    )
    message = SimpleNamespace(
        chat=chat,
        chat_id=chat_id,
        message_id=20,
        reply_to_message=reply_to,
        reply_text=AsyncMock(),
        delete=AsyncMock(),
    )
    query = SimpleNamespace(
        data=data,
        from_user=user,
        message=message,
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    return SimpleNamespace(
        effective_user=user,
        effective_chat=chat,
        effective_message=message,
        callback_query=query,
    )


class _DummyBot(TasksDashboardMixin):
    def __init__(self, plugin_manager: PluginManager, *, allowed: bool = True):
        self.config = {"bot_language": "en", "admin_user_ids": ""}
        self.openai = SimpleNamespace(plugin_manager=plugin_manager)
        self._allowed = allowed

    async def _ensure_allowed(self, update, context, *, deny_mode="reply", answer_callback=False):
        if self._allowed:
            return True
        query = getattr(update, "callback_query", None)
        if query is not None and deny_mode == "callback_alert":
            await query.answer("Access denied", show_alert=True)
        return False


def _build_plugin_manager_with(plugins: dict[str, object]) -> PluginManager:
    pm = PluginManager.__new__(PluginManager)
    pm.plugins = dict(plugins)
    pm._plugin_instances = dict(plugins)
    pm.disabled_plugins_for_user = lambda _uid: set()
    pm.get_plugin = lambda name: pm._plugin_instances.get(name)

    class _NoopScope:
        async def __aenter__(self):
            return None

        async def __aexit__(self, exc_type, exc, tb):
            return False

    pm.user_settings_scope_async = lambda _uid: _NoopScope()
    return pm


# ---------------------------------------------------------------------------
# 1. All 4 plugin sources contribute DashboardTaskItem for tasks_dashboard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_four_sources_contribute_dashboard_items(tmp_path, dashboard_db):
    handle = DbHandle(dashboard_db)

    reminders_plugin = RemindersPlugin()
    reminders_plugin.initialize(db=handle, storage_root=str(tmp_path))
    future_time = (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    await reminders_plugin.execute(
        "set_reminder",
        helper=None,
        user_id="42",
        chat_id="100",
        time=future_time,
        message="Drink water",
        integration="telegram",
        current_time=now_str,
    )
    await reminders_plugin.execute(
        "set_reminder",
        helper=None,
        user_id="99",
        chat_id="200",
        time=future_time,
        message="Other user reminder",
        integration="telegram",
        current_time=now_str,
    )

    cron_plugin = AgentCronPlugin()
    cron_plugin.initialize(db=handle, storage_root=str(tmp_path))
    cron_job = await cron_plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:00",
        prompt="Morning digest",
        parsed=cron_plugin._parse_schedule("daily at 09:00"),
    )

    agent_plugin = AgentToolsPlugin()
    agent_plugin.initialize(db=handle, storage_root=str(tmp_path))
    bg_job = agent_plugin._create_background_job(
        chat_id=100,
        user_id=42,
        prompt="Analyze logs",
        reply_to_message_id=1,
        message_thread_id=None,
    )
    goal_res = await agent_plugin._manage_goal_runs(
        None,
        action="start",
        chat_id=100,
        user_id=42,
        prompt="Audit repository health",
        definition_of_done={
            "goal": "Audit repo",
            "success_criteria": ["Report generated"],
            "verification": "pytest passes",
        },
    )
    assert goal_res["success"] is True
    goal_run_id = goal_res["goal_run"]["run_id"]

    payload_user = TasksDashboardPayload(user_id=42, chat_id=100, bot_language="en", scope="user")

    rem_items = await reminders_plugin.contribute_prompt_fragment("tasks_dashboard", payload_user)
    assert len(rem_items) == 1
    assert isinstance(rem_items[0], DashboardTaskItem)
    assert rem_items[0].category == "reminders"
    assert rem_items[0].title == "Drink water"
    assert any(cb.startswith("rem_ui:delete:") for _, cb in rem_items[0].actions)

    payload_all = TasksDashboardPayload(user_id=42, chat_id=100, is_admin=True, scope="all")
    rem_items_all = await reminders_plugin.contribute_prompt_fragment("tasks_dashboard", payload_all)
    assert len(rem_items_all) == 2

    cron_items = await cron_plugin.contribute_prompt_fragment("tasks_dashboard", payload_user)
    assert len(cron_items) == 1
    assert cron_items[0].category == "cron"
    assert cron_items[0].item_id == cron_job["id"]
    cron_cbs = [cb for _, cb in cron_items[0].actions]
    assert f"cron_ui:pause:{cron_job['id']}" in cron_cbs
    assert f"cron_ui:run:{cron_job['id']}" in cron_cbs
    assert f"cron_ui:delete:{cron_job['id']}" in cron_cbs

    agent_items = await agent_plugin.contribute_prompt_fragment("tasks_dashboard", payload_user)
    categories = {item.category for item in agent_items}
    assert categories == {"background", "goal_runs"}

    bg_item = next(item for item in agent_items if item.category == "background")
    assert bg_item.item_id == bg_job["id"]
    assert any(cb == f"bg_ui:cancel:{bg_job['id']}" for _, cb in bg_item.actions)

    goal_item = next(item for item in agent_items if item.category == "goal_runs")
    assert goal_item.item_id == goal_run_id
    assert any(cb == f"goal_ui:cancel:{goal_run_id}" for _, cb in goal_item.actions)

    # Verify MRO delegation: AgentToolsPlugin still serves auto_mode_priority via _SkillsMixin
    agent_plugin.available_skills = {"demo-skill": {"description": "Demo skill"}}
    auto_frag = await agent_plugin.contribute_prompt_fragment(
        "auto_mode_priority",
        PromptFragmentPayload(slot="auto_mode_priority", chat_id=100, user_id=42, query="run demo"),
    )
    assert isinstance(auto_frag, str) and "demo-skill" in auto_frag


# ---------------------------------------------------------------------------
# 2. rem_ui and goal_ui callbacks enforce ownership
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rem_ui_and_goal_ui_callbacks_enforce_ownership(tmp_path, dashboard_db):
    handle = DbHandle(dashboard_db)

    reminders_plugin = RemindersPlugin()
    reminders_plugin.initialize(db=handle, storage_root=str(tmp_path))
    future_time = (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    await reminders_plugin.execute(
        "set_reminder",
        helper=None,
        user_id="42",
        chat_id="100",
        time=future_time,
        message="Take break",
        integration="telegram",
        current_time=now_str,
    )
    rem_row = await handle.fetch_one("SELECT id FROM reminders WHERE owner_id = '42'", ())
    rem_id = rem_row["id"]

    # Unauthorized user cannot delete
    upd_unauth = _make_callback_update(f"rem_ui:delete:{rem_id}", chat_id=100, user_id=999)
    await reminders_plugin.handle_rem_ui_callback(upd_unauth, SimpleNamespace())
    assert upd_unauth.callback_query.answer.await_args.kwargs.get("show_alert") is True
    assert await handle.fetch_one("SELECT id FROM reminders WHERE id = ?", (rem_id,)) is not None

    # Owner can delete
    upd_ok = _make_callback_update(f"rem_ui:delete:{rem_id}", chat_id=100, user_id=42)
    await reminders_plugin.handle_rem_ui_callback(upd_ok, SimpleNamespace())
    assert await handle.fetch_one("SELECT id FROM reminders WHERE id = ?", (rem_id,)) is None

    # Goal run cancel callback
    agent_plugin = AgentToolsPlugin()
    agent_plugin.initialize(db=handle, storage_root=str(tmp_path))
    goal_res = await agent_plugin._manage_goal_runs(
        None,
        action="start",
        chat_id=100,
        user_id=42,
        prompt="Long audit",
        definition_of_done={
            "goal": "Audit",
            "success_criteria": ["Done"],
            "verification": "Checks pass",
        },
    )
    run_id = goal_res["goal_run"]["run_id"]

    upd_goal_unauth = _make_callback_update(f"goal_ui:cancel:{run_id}", chat_id=100, user_id=999)
    await agent_plugin.handle_goal_callback(upd_goal_unauth, SimpleNamespace())
    assert upd_goal_unauth.callback_query.answer.await_args.kwargs.get("show_alert") is True
    row = await handle.fetch_one("SELECT status FROM agent_goal_runs WHERE run_id = ?", (run_id,))
    assert row["status"] == "queued"

    upd_goal_ok = _make_callback_update(f"goal_ui:cancel:{run_id}", chat_id=100, user_id=42)
    await agent_plugin.handle_goal_callback(upd_goal_ok, SimpleNamespace())
    row = await handle.fetch_one("SELECT status FROM agent_goal_runs WHERE run_id = ?", (run_id,))
    assert row["status"] == "cancelled"


# ---------------------------------------------------------------------------
# 3. TasksDashboardMixin: /tasks command & empty state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tasks_command_aggregates_all_four_categories_and_empty_state(tmp_path, dashboard_db):
    handle = DbHandle(dashboard_db)

    reminders_plugin = RemindersPlugin()
    reminders_plugin.initialize(db=handle, storage_root=str(tmp_path))
    cron_plugin = AgentCronPlugin()
    cron_plugin.initialize(db=handle, storage_root=str(tmp_path))
    agent_plugin = AgentToolsPlugin()
    agent_plugin.initialize(db=handle, storage_root=str(tmp_path))

    pm = _build_plugin_manager_with(
        {
            "reminders": reminders_plugin,
            "agent_cron": cron_plugin,
            "agent_tools": agent_plugin,
        }
    )
    bot = _DummyBot(pm)

    # Empty state first
    upd_empty = _make_command_update(chat_id=100, user_id=42)
    await bot.tasks_command(upd_empty, SimpleNamespace())
    empty_text = upd_empty.message.reply_text.await_args.args[0]
    empty_markup = upd_empty.message.reply_text.await_args.kwargs["reply_markup"]
    assert "No active tasks" in empty_text
    assert "tasks_ui:refresh:all" in _flatten_callbacks(empty_markup)
    assert "tasks_ui:close" in _flatten_callbacks(empty_markup)

    # Populate all 4 sources
    future_time = (datetime.now() + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    await reminders_plugin.execute(
        "set_reminder",
        helper=None,
        user_id="42",
        chat_id="100",
        time=future_time,
        message="Call dentist",
        integration="telegram",
        current_time=now_str,
    )
    await cron_plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="every 2 hours",
        prompt="Check server load",
        parsed=cron_plugin._parse_schedule("every 2 hours"),
    )
    agent_plugin._create_background_job(
        chat_id=100,
        user_id=42,
        prompt="Generate weekly PDF",
        reply_to_message_id=1,
        message_thread_id=None,
    )
    await agent_plugin._manage_goal_runs(
        None,
        action="start",
        chat_id=100,
        user_id=42,
        prompt="Migrate database safely",
        definition_of_done={
            "goal": "Migrate",
            "success_criteria": ["Schema updated"],
            "verification": "Tests pass",
        },
    )

    upd_full = _make_command_update(chat_id=100, user_id=42)
    await bot.tasks_command(upd_full, SimpleNamespace())
    full_text = upd_full.message.reply_text.await_args.args[0]
    full_markup = upd_full.message.reply_text.await_args.kwargs["reply_markup"]

    assert "⏰ Reminders" in full_text
    assert "🔁 Cron Schedules" in full_text
    assert "⚙️ Background Jobs" in full_text
    assert "🎯 Goal Runs" in full_text
    assert "Call dentist" in full_text
    assert "Check server load" in full_text
    assert "Generate weekly PDF" in full_text
    assert "Migrate database safely" in full_text

    cbs = _flatten_callbacks(full_markup)
    assert "tasks_ui:tab:all" in cbs
    assert "tasks_ui:tab:reminders" in cbs
    assert "tasks_ui:tab:cron" in cbs
    assert "tasks_ui:tab:background" in cbs
    assert "tasks_ui:tab:goal_runs" in cbs
    assert any(cb.startswith("rem_ui:delete:") for cb in cbs)
    assert any(cb.startswith("cron_ui:pause:") for cb in cbs)
    assert any(cb.startswith("bg_ui:cancel:") for cb in cbs)
    assert any(cb.startswith("goal_ui:cancel:") for cb in cbs)


# ---------------------------------------------------------------------------
# 4. TasksDashboardMixin callbacks: tab switch, refresh, close, authorization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tasks_callbacks_tab_refresh_close_and_auth(tmp_path, dashboard_db):
    handle = DbHandle(dashboard_db)
    cron_plugin = AgentCronPlugin()
    cron_plugin.initialize(db=handle, storage_root=str(tmp_path))
    await cron_plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:00",
        prompt="Daily standup summary",
        parsed=cron_plugin._parse_schedule("daily at 09:00"),
    )

    pm = _build_plugin_manager_with({"agent_cron": cron_plugin})
    bot = _DummyBot(pm, allowed=True)

    # Switch to Cron tab
    upd_tab = _make_callback_update("tasks_ui:tab:cron", chat_id=100, user_id=42)
    await bot.handle_tasks_callback(upd_tab, SimpleNamespace())
    upd_tab.callback_query.edit_message_text.assert_awaited_once()
    tab_text = upd_tab.callback_query.edit_message_text.await_args.args[0]
    tab_markup = upd_tab.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
    assert "🔁 Cron Schedules" in tab_text
    assert "Daily standup summary" in tab_text
    assert "tasks_ui:refresh:cron" in _flatten_callbacks(tab_markup)

    # Switch to empty Goals tab
    upd_goals = _make_callback_update("tasks_ui:tab:goal_runs", chat_id=100, user_id=42)
    await bot.handle_tasks_callback(upd_goals, SimpleNamespace())
    goals_text = upd_goals.callback_query.edit_message_text.await_args.args[0]
    assert "No items in 🎯 Goal Runs" in goals_text

    # Refresh
    upd_refresh = _make_callback_update("tasks_ui:refresh:cron", chat_id=100, user_id=42)
    await bot.handle_tasks_callback(upd_refresh, SimpleNamespace())
    upd_refresh.callback_query.edit_message_text.assert_awaited_once()

    # Close
    upd_close = _make_callback_update("tasks_ui:close", chat_id=100, user_id=42)
    await bot.handle_tasks_callback(upd_close, SimpleNamespace())
    upd_close.callback_query.message.delete.assert_awaited_once()

    # Group chat owner isolation: user 999 clicks on user 42's dashboard
    upd_other = _make_callback_update("tasks_ui:tab:cron", chat_id=-500, user_id=999, origin_user_id=42)
    await bot.handle_tasks_callback(upd_other, SimpleNamespace())
    assert upd_other.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd_other.callback_query.edit_message_text.assert_not_awaited()

    # Disallowed user rejected by _ensure_allowed
    denied_bot = _DummyBot(pm, allowed=False)
    upd_denied = _make_callback_update("tasks_ui:refresh:all", chat_id=100, user_id=42)
    await denied_bot.handle_tasks_callback(upd_denied, SimpleNamespace())
    assert upd_denied.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd_denied.callback_query.edit_message_text.assert_not_awaited()


def test_render_tasks_dashboard_truncates_output_to_3900_chars():
    pm = _build_plugin_manager_with({})
    bot = _DummyBot(pm)

    items = [
        DashboardTaskItem(
            source="test",
            category=f"cat_{idx}",
            item_id=f"id_{idx}",
            title=f"Long task title number {idx} " + ("x" * 60),
            status="running",
            schedule_or_meta="meta-" + ("m" * 200),
        )
        for idx in range(30)
    ]

    text, _markup = bot._render_tasks_dashboard(items, active_tab="all")
    assert len(text) <= 3900
    assert text.endswith("… (truncated)")
