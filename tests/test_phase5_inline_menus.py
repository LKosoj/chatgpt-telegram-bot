import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import ForceReply, InlineKeyboardMarkup, MessageEntity

from bot.database import Database
from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.db_handle import DbHandle


@pytest.fixture()
def cron_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "cron_ui.db"))
    Database._reset_singleton()
    db = Database()
    with db.get_connection() as conn:
        for stmt in AgentCronPlugin().register_schema():
            conn.execute(stmt)
    yield db
    Database._reset_singleton()


def _make_command_update(text: str, *, chat_id: int = 100, user_id: int = 42, message_id: int = 10):
    user = SimpleNamespace(id=user_id)
    first_token = text.split()[0]
    entity = MessageEntity(MessageEntity.BOT_COMMAND, 0, len(first_token))
    message = SimpleNamespace(
        from_user=user,
        chat=SimpleNamespace(id=chat_id),
        chat_id=chat_id,
        message_id=message_id,
        is_topic_message=False,
        message_thread_id=None,
        text=text,
        reply_to_message=None,
        reply_text=AsyncMock(),
        parse_entities=lambda *_: {entity: first_token} if text.startswith("/") else {},
    )
    return SimpleNamespace(
        message=message,
        effective_message=message,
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
    reply_to = (
        SimpleNamespace(from_user=SimpleNamespace(id=origin_user_id))
        if origin_user_id is not None
        else None
    )
    message = SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        chat_id=chat_id,
        message_id=20,
        reply_to_message=reply_to,
        reply_text=AsyncMock(),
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
        effective_message=message,
        callback_query=query,
    )


def _flatten_callbacks(markup: InlineKeyboardMarkup) -> list[str]:
    return [btn.callback_data for row in markup.inline_keyboard for btn in row]


# ---------------------------------------------------------------------------
# /cron inline keyboard & callbacks
# ---------------------------------------------------------------------------


def test_cron_registers_callback_and_prompt_handlers():
    plugin = AgentCronPlugin()
    commands = plugin.get_commands()
    assert any(
        cmd.get("callback_pattern") == "^cron_ui:" and cmd.get("callback_query_handler") == plugin.handle_cron_callback
        for cmd in commands
    )
    prompt_handlers = plugin.get_prompt_handlers()
    assert any(h.get("handler") == plugin.handle_cron_add_prompt for h in prompt_handlers)


@pytest.mark.asyncio
async def test_cron_no_args_renders_inline_keyboard(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))

    j1 = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:00",
        prompt="morning brief",
        parsed=plugin._parse_schedule("daily at 09:00"),
    )
    j2 = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="every 2 hours",
        prompt="status check",
        parsed=plugin._parse_schedule("every 2 hours"),
    )
    await plugin.db_handle.execute("UPDATE agent_cron_jobs SET paused = 1 WHERE id = ?", (j2["id"],))

    update = _make_command_update("/cron", chat_id=100, user_id=42)
    await plugin.handle_cron_command(update, SimpleNamespace(bot=SimpleNamespace()))

    update.message.reply_text.assert_awaited_once()
    text = update.message.reply_text.await_args.args[0]
    markup = update.message.reply_text.await_args.kwargs["reply_markup"]
    assert isinstance(markup, InlineKeyboardMarkup)
    assert "▶️" in text
    assert "⏸️" in text

    cbs = _flatten_callbacks(markup)
    assert f"cron_ui:pause:{j1['id']}" in cbs
    assert f"cron_ui:run:{j1['id']}" in cbs
    assert f"cron_ui:delete:{j1['id']}" in cbs
    assert f"cron_ui:resume:{j2['id']}" in cbs
    assert "cron_ui:add_menu" in cbs
    assert "cron_ui:refresh" in cbs


@pytest.mark.asyncio
async def test_cron_last_page_delete_returns_to_previous_page(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    for index in range(11):
        await plugin._create_job(
            chat_id=100, user_id=42, schedule="daily at 09:00", prompt=f"brief {index}",
            parsed=plugin._parse_schedule("daily at 09:00"),
        )
    jobs = await plugin._list_jobs(100, 42)
    callbacks = _flatten_callbacks(plugin._build_cron_keyboard(jobs))
    assert "cron_ui:page:1" in callbacks
    update = _make_callback_update("cron_ui:page:1")
    await plugin.handle_cron_callback(update, SimpleNamespace())
    page = update.callback_query.edit_message_text.await_args
    assert jobs[10]["id"] in page.args[0]
    delete = next(cb for cb in _flatten_callbacks(page.kwargs["reply_markup"]) if cb.startswith("cron_ui:delete:"))
    update = _make_callback_update(delete)
    await plugin.handle_cron_callback(update, SimpleNamespace())
    page = update.callback_query.edit_message_text.await_args
    assert jobs[0]["id"] in page.args[0]
    assert jobs[10]["id"] not in page.args[0]
    assert "cron_ui:page:1" not in _flatten_callbacks(page.kwargs["reply_markup"])


@pytest.mark.asyncio
async def test_cron_callbacks_pause_resume_delete_refresh(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:00",
        prompt="morning brief",
        parsed=plugin._parse_schedule("daily at 09:00"),
    )
    ctx = SimpleNamespace(bot=SimpleNamespace())

    # Pause
    upd_pause = _make_callback_update(f"cron_ui:pause:{job['id']}", chat_id=100, user_id=42)
    await plugin.handle_cron_callback(upd_pause, ctx)
    row = await plugin.db_handle.fetch_one("SELECT paused FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert row["paused"] == 1
    upd_pause.callback_query.edit_message_text.assert_awaited_once()

    # Resume
    upd_resume = _make_callback_update(f"cron_ui:resume:{job['id']}", chat_id=100, user_id=42)
    await plugin.handle_cron_callback(upd_resume, ctx)
    row = await plugin.db_handle.fetch_one("SELECT paused FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert row["paused"] == 0
    upd_resume.callback_query.edit_message_text.assert_awaited_once()

    # Refresh
    upd_refresh = _make_callback_update("cron_ui:refresh", chat_id=100, user_id=42)
    await plugin.handle_cron_callback(upd_refresh, ctx)
    upd_refresh.callback_query.edit_message_text.assert_awaited_once()

    # Delete
    upd_del = _make_callback_update(f"cron_ui:delete:{job['id']}", chat_id=100, user_id=42)
    await plugin.handle_cron_callback(upd_del, ctx)
    row = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert row is None
    upd_del.callback_query.edit_message_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_cron_add_menu_preset_and_prompt_reply(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    ctx = SimpleNamespace(bot=SimpleNamespace())

    # Open Add preset menu
    upd_menu = _make_callback_update("cron_ui:add_menu", chat_id=100, user_id=42)
    await plugin.handle_cron_callback(upd_menu, ctx)
    markup = upd_menu.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
    cbs = _flatten_callbacks(markup)
    assert "cron_ui:add_preset:every 1 hour" in cbs
    assert "cron_ui:add_preset:every 6 hours" in cbs
    assert "cron_ui:add_preset:daily 09:00" in cbs
    assert "cron_ui:add_preset:weekly mon 09:00" in cbs

    # Pick a preset -> sends ForceReply and stores pending state
    upd_preset = _make_callback_update("cron_ui:add_preset:daily 09:00", chat_id=100, user_id=42)
    upd_preset.callback_query.message.reply_text.return_value = SimpleNamespace(message_id=123)
    await plugin.handle_cron_callback(upd_preset, ctx)
    reply_kwargs = upd_preset.callback_query.message.reply_text.await_args.kwargs
    assert isinstance(reply_kwargs["reply_markup"], ForceReply)
    assert (100, 42) in plugin._pending_cron_add

    # User replies with prompt -> creates job
    upd_reply = _make_command_update("check metrics", chat_id=100, user_id=42)
    assert not await plugin.handle_cron_add_prompt(prompt="check metrics", update=upd_reply, context=ctx)
    upd_reply.message.reply_to_message = SimpleNamespace(message_id=123)
    handled = await plugin.handle_cron_add_prompt(prompt="check metrics", update=upd_reply, context=ctx)
    assert handled is True
    assert (100, 42) not in plugin._pending_cron_add
    jobs = await plugin._list_jobs(100, 42)
    assert len(jobs) == 1
    assert jobs[0]["prompt"] == "check metrics"
    assert jobs[0]["schedule"] == "daily 09:00"


@pytest.mark.asyncio
async def test_cron_callbacks_reject_unauthorized_user(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:00",
        prompt="private brief",
        parsed=plugin._parse_schedule("daily at 09:00"),
    )
    ctx = SimpleNamespace(bot=SimpleNamespace())

    # Different user attempts to delete owner's job
    upd = _make_callback_update(f"cron_ui:delete:{job['id']}", chat_id=100, user_id=999)
    await plugin.handle_cron_callback(upd, ctx)
    upd.callback_query.answer.assert_awaited_once()
    assert upd.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd.callback_query.edit_message_text.assert_not_awaited()
    still_there = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert still_there is not None

    # Different user clicks Refresh on owner's menu message in a group chat
    upd_group = _make_callback_update("cron_ui:refresh", chat_id=-500, user_id=999, origin_user_id=42)
    await plugin.handle_cron_callback(upd_group, ctx)
    assert upd_group.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd_group.callback_query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_cron_text_add_still_works(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    upd = _make_command_update("/cron add daily at 09:00 | summarize news", chat_id=100, user_id=42)
    await plugin.handle_cron_command(upd, SimpleNamespace(bot=SimpleNamespace()))
    jobs = await plugin._list_jobs(100, 42)
    assert len(jobs) == 1
    assert jobs[0]["prompt"] == "summarize news"


# ---------------------------------------------------------------------------
# /background inline keyboard & callbacks
# ---------------------------------------------------------------------------


def test_background_registers_callback_handler():
    plugin = AgentToolsPlugin()
    commands = plugin.get_commands()
    assert any(
        cmd.get("callback_pattern") == "^bg_ui:" and cmd.get("callback_query_handler") == plugin.handle_background_callback
        for cmd in commands
    )


@pytest.mark.asyncio
async def test_background_no_args_renders_inline_keyboard(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    active_job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="long task", reply_to_message_id=1, message_thread_id=None
    )
    done_job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="done task", reply_to_message_id=2, message_thread_id=None
    )
    done_job["status"] = "completed"

    update = _make_command_update("/background", chat_id=100, user_id=42)
    await plugin.handle_background_command(update, SimpleNamespace())

    update.message.reply_text.assert_awaited_once()
    markup = update.message.reply_text.await_args.kwargs["reply_markup"]
    assert isinstance(markup, InlineKeyboardMarkup)
    cbs = _flatten_callbacks(markup)
    assert f"bg_ui:status:{active_job['id']}" in cbs
    assert f"bg_ui:cancel:{active_job['id']}" in cbs
    assert f"bg_ui:cancel:{done_job['id']}" not in cbs
    assert "bg_ui:refresh" in cbs
    assert "bg_ui:clear" in cbs


@pytest.mark.asyncio
async def test_background_callbacks_status_cancel_clear_refresh(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    active_job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="running task", reply_to_message_id=1, message_thread_id=None
    )
    done_job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="finished task", reply_to_message_id=2, message_thread_id=None
    )
    done_job["status"] = "completed"
    ctx = SimpleNamespace()

    # Status
    upd_status = _make_callback_update(f"bg_ui:status:{active_job['id']}", chat_id=100, user_id=42)
    await plugin.handle_background_callback(upd_status, ctx)
    status_text = upd_status.callback_query.edit_message_text.await_args.args[0]
    assert active_job["id"] in status_text
    assert "running task" in status_text

    # Cancel
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    plugin._background_job_tasks[active_job["id"]] = dummy_task
    upd_cancel = _make_callback_update(f"bg_ui:cancel:{active_job['id']}", chat_id=100, user_id=42)
    await plugin.handle_background_callback(upd_cancel, ctx)
    assert active_job["status"] == "cancelled"
    assert dummy_task.cancelling() > 0 or dummy_task.cancelled()
    with pytest.raises(asyncio.CancelledError):
        await dummy_task

    # Refresh
    upd_refresh = _make_callback_update("bg_ui:refresh", chat_id=100, user_id=42)
    await plugin.handle_background_callback(upd_refresh, ctx)
    upd_refresh.callback_query.edit_message_text.assert_awaited_once()

    # Clear
    upd_clear = _make_callback_update("bg_ui:clear", chat_id=100, user_id=42)
    await plugin.handle_background_callback(upd_clear, ctx)
    scope = plugin._background_scope(100, 42)
    assert plugin.background_jobs[scope] == {}


@pytest.mark.asyncio
async def test_background_callbacks_enforce_scope_isolation(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="secret job", reply_to_message_id=1, message_thread_id=None
    )
    ctx = SimpleNamespace()

    # Another user tries to view status
    upd_status = _make_callback_update(f"bg_ui:status:{job['id']}", chat_id=100, user_id=999)
    await plugin.handle_background_callback(upd_status, ctx)
    assert upd_status.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd_status.callback_query.edit_message_text.assert_not_awaited()

    # Another user tries to cancel
    upd_cancel = _make_callback_update(f"bg_ui:cancel:{job['id']}", chat_id=100, user_id=999)
    await plugin.handle_background_callback(upd_cancel, ctx)
    assert upd_cancel.callback_query.answer.await_args.kwargs.get("show_alert") is True
    assert job["status"] == "queued"

    # Another user clicks Clear on owner's menu in a group chat
    upd_group = _make_callback_update("bg_ui:clear", chat_id=-500, user_id=999, origin_user_id=42)
    await plugin.handle_background_callback(upd_group, ctx)
    assert upd_group.callback_query.answer.await_args.kwargs.get("show_alert") is True
    upd_group.callback_query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_action", ["cancel", "refresh", "command", "expiry"])
async def test_cron_cancel_clears_pending(tmp_path, cron_db, exit_action):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    ctx = SimpleNamespace(bot=SimpleNamespace())
    preset = _make_callback_update("cron_ui:add_preset:daily 09:00")
    preset.callback_query.message.reply_text.return_value = SimpleNamespace(message_id=123)
    await plugin.handle_cron_callback(preset, ctx)
    assert "cron_ui:cancel" in _flatten_callbacks(preset.callback_query.edit_message_text.await_args.kwargs["reply_markup"])
    if exit_action == "command":
        await plugin.handle_cron_command(_make_command_update("/cron add daily 10:00 | new task"), ctx)
        assert len(await plugin._list_jobs(100, 42)) == 1
    elif exit_action == "expiry":
        plugin._pending_cron_add[(100, 42)] = ("daily 09:00", 0, 123)
    else:
        await plugin.handle_cron_callback(_make_callback_update(f"cron_ui:{exit_action}"), ctx)
    reply = _make_command_update("task")
    reply.message.reply_to_message = SimpleNamespace(message_id=123)
    assert not await plugin.handle_cron_add_prompt(prompt="task", update=reply, context=ctx)
    assert (100, 42) not in plugin._pending_cron_add


@pytest.mark.asyncio
async def test_cron_cancel_while_invitation_is_sending(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    ctx = SimpleNamespace(bot=SimpleNamespace())
    started, release = asyncio.Event(), asyncio.Event()
    preset = _make_callback_update("cron_ui:add_preset:daily 09:00")

    async def send(*args, **kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace(message_id=123)

    preset.callback_query.message.reply_text.side_effect = send
    task = asyncio.create_task(plugin.handle_cron_callback(preset, ctx))
    await started.wait()
    reply = _make_command_update("unrelated")
    assert not await plugin.handle_cron_add_prompt(prompt="unrelated", update=reply, context=ctx)
    await plugin.handle_cron_callback(_make_callback_update("cron_ui:cancel"), ctx)
    release.set()
    await task
    assert (100, 42) not in plugin._pending_cron_add
