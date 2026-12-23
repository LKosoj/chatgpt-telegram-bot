import asyncio
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from bot.messengers import ChatType


_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


_tiktoken = types.ModuleType("tiktoken")
_tiktoken.encoding_for_model = lambda _model: FakeEncoding()
_tiktoken.get_encoding = lambda _name: FakeEncoding()
_install_module_if_missing("tiktoken", _tiktoken)

_pydub = types.ModuleType("pydub")
_pydub.AudioSegment = object
_install_module_if_missing("pydub", _pydub)

_markdown2 = types.ModuleType("markdown2")
_markdown2.markdown = lambda text, *args, **kwargs: text
_install_module_if_missing("markdown2", _markdown2)


def _retry(*args, **kwargs):
    def decorator(func):
        return func

    return decorator


_tenacity = types.ModuleType("tenacity")
_tenacity.retry = _retry
_tenacity.stop_after_attempt = lambda *args, **kwargs: None
_tenacity.wait_fixed = lambda *args, **kwargs: None
_tenacity.retry_if_exception_type = lambda *args, **kwargs: None
_install_module_if_missing("tenacity", _tenacity)

from bot.plugins.hooks import HookEvent  # noqa: E402
from bot.telegram_bot import ChatGPTTelegramBot  # noqa: E402
from tests.fakes import FakeEncoding  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class FakeCallbackMessage:
    def __init__(self, chat_id):
        self.chat_id = chat_id
        self.message_id = 55
        self.delete = AsyncMock()
        self.reply_text = AsyncMock()
        self.reply_document = AsyncMock()


class FakeCallbackQuery:
    def __init__(self, data, user_id, chat_id):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id, name=f"user-{user_id}")
        self.message = FakeCallbackMessage(chat_id=chat_id)
        self.answer = AsyncMock()
        self.edit_message_text = AsyncMock()


class FakeCallbackUpdate:
    def __init__(self, data, user_id, chat_id, chat_type):
        self.callback_query = FakeCallbackQuery(data, user_id=user_id, chat_id=chat_id)
        self.message = None
        self.effective_chat = SimpleNamespace(id=chat_id, type=chat_type)
        self.effective_user = self.callback_query.from_user
        self.effective_message = self.callback_query.message


def _make_context():
    return SimpleNamespace(bot=SimpleNamespace(get_chat_member=AsyncMock()))


def _with_async_db_facade(db):
    for method_name in (
        "list_user_sessions",
        "create_session",
        "switch_active_session",
        "delete_session",
        "get_oldest_session_ids_for_limit",
        "count_user_sessions",
        "delete_sessions_by_ids",
        "save_conversation_context",
        "get_active_session_id",
        "get_conversation_context",
        "get_session_details",
    ):
        async def _call(*args, _method_name=method_name, **kwargs):
            return getattr(db, _method_name)(*args, **kwargs)

        setattr(db, f"{method_name}_async", AsyncMock(side_effect=_call))
    return db


def _make_db(active_sessions=None):
    return _with_async_db_facade(SimpleNamespace(
        list_user_sessions=MagicMock(return_value=active_sessions or []),
        create_session=MagicMock(return_value="session-new"),
        switch_active_session=MagicMock(),
        delete_session=MagicMock(),
        get_oldest_session_ids_for_limit=MagicMock(return_value=[]),
        count_user_sessions=MagicMock(return_value=len(active_sessions or [])),
        delete_sessions_by_ids=MagicMock(return_value=True),
        save_conversation_context=MagicMock(),
        get_active_session_id=MagicMock(return_value="session-active"),
        get_session_details=MagicMock(return_value={"version": 0, "is_active": False, "created_at": "2026-01-01 10:00:00", "context": {"messages": [{"role": "user", "content": "group history"}]}}),
        get_conversation_context=MagicMock(return_value=(
            {"messages": [{"role": "user", "content": "group history"}]},
            "HTML",
            0.1,
            80,
            "session-1",
        )),
    ))


class _FakeHindsightPlugin:
    """Stand-in for HindsightMemoryPlugin in group-flow tests.

    Bot code checks plugin.is_active and plugin.auto_save_enabled.
    """

    def __init__(self):
        self.is_active = False
        self.auto_save_enabled = True

    def bank_id_for(self, user_id):
        return f"telegram-{user_id}"


class _FakeGroupPluginManager:
    def __init__(self):
        self.hindsight = _FakeHindsightPlugin()
        self.dispatch_blocking = AsyncMock()

    def has_plugin(self, name):
        return name == "hindsight_memory"

    def get_plugin(self, name):
        return self.hindsight if name == "hindsight_memory" else None

    def is_plugin_disabled_for_user(self, name, user_id):
        return False


def _make_openai(db):
    plugin_manager = _FakeGroupPluginManager()
    conversations = {}
    loaded_conversation_sessions = {}

    def history_snapshot(chat_id):
        return conversations.get(chat_id)

    def load_session(chat_id, session_id, messages):
        conversations[chat_id] = list(messages)
        loaded_conversation_sessions[chat_id] = session_id
        return conversations[chat_id]

    async def replace_system_message(
        chat_id, content, *, mode_key=None, parse_mode='HTML',
        temperature=None, max_tokens_percent=80,
    ):
        current_context = conversations.get(chat_id) or []
        system_message = {"role": "system", "content": content}
        if mode_key is not None:
            system_message["mode_key"] = mode_key
        if current_context and current_context[0].get('role') == 'system':
            current_context[0] = system_message
        else:
            current_context.insert(0, system_message)
        conversations[chat_id] = current_context
        session_id = loaded_conversation_sessions.get(chat_id)
        if temperature is None:
            temperature = ns.config['temperature']
        return await db.save_conversation_context_async(
            chat_id, {'messages': current_context}, parse_mode, temperature,
            max_tokens_percent, session_id, ns,
        )

    ns = SimpleNamespace(
        config={"temperature": 0.1, "hindsight_auto_save": True},
        conversations=conversations,
        loaded_conversation_sessions=loaded_conversation_sessions,
        reset_chat_history=AsyncMock(),
        session_history_lock=lambda chat_id: asyncio.Lock(),
        plugin_manager=plugin_manager,
        history_snapshot=history_snapshot,
        history_session_id=lambda chat_id: loaded_conversation_sessions.get(chat_id),
        load_session=load_session,
        replace_system_message=replace_system_message,
    )
    return ns


def _make_bot(active_sessions=None):
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {
        "allowed_user_ids": "*",
        "admin_user_ids": "-",
        "bot_language": "en",
        "max_sessions": 5,
        "MAX_SESSIONS": 5,
    }
    bot.db = _make_db(active_sessions=active_sessions)
    bot.openai = _make_openai(bot.db)
    bot.usage = {}
    bot.get_chat_modes = MagicMock(return_value={
        "assistant": {
            "name": "Assistant",
            "prompt_start": "Assistant prompt",
            "parse_mode": "HTML",
            "temperature": 0.1,
            "max_tokens_percent": 80,
        }
    })
    bot._dispatch_session_before_delete = AsyncMock(return_value=10)
    bot.reset = AsyncMock()
    return bot


def _group_update(data):
    return FakeCallbackUpdate(
        data,
        user_id=42,
        chat_id=-100123,
        chat_type=ChatType.SUPERGROUP,
    )


def _private_update(data):
    return FakeCallbackUpdate(
        data,
        user_id=42,
        chat_id=42,
        chat_type=ChatType.PRIVATE,
    )


def test_session_mode_display_name_prefers_mode_key_over_prompt_text():
    bot = _make_bot()
    bot.get_chat_modes.return_value = {
        "assistant": {"name": "Assistant", "prompt_start": "Shared prompt"},
        "expert": {"name": "Expert", "prompt_start": "Shared prompt"},
    }
    session = {
        "context": {
            "messages": [
                {"role": "system", "content": "Shared prompt", "mode_key": "expert"},
            ]
        }
    }

    assert bot._session_mode_display_name(session) == "Expert"


def test_session_mode_display_name_supports_prompt_markers():
    bot = _make_bot()
    bot.get_chat_modes.return_value = {
        "legacy": {
            "name": "Legacy",
            "prompt_start": "new prompt",
            "prompt_markers": ["legacy agent", "skills"],
        },
    }
    session = {
        "context": {
            "messages": [
                {"role": "system", "content": "Old legacy agent prompt with skills."},
            ]
        }
    }

    assert bot._session_mode_display_name(session) == "Legacy"


def test_session_mode_display_name_ignores_malformed_mode_key():
    bot = _make_bot()
    bot.get_chat_modes.return_value = {
        "assistant": {"name": "Assistant", "prompt_start": "Assistant prompt"},
    }
    session = {
        "context": {
            "messages": [
                {"role": "system", "content": "Assistant prompt", "mode_key": ["bad"]},
            ]
        }
    }

    assert bot._session_mode_display_name(session) == "Assistant"


@pytest.mark.asyncio
async def test_group_prompt_selection_uses_group_conversation_key_for_session_db():
    bot = _make_bot(active_sessions=[{"session_id": "session-active", "is_active": True}])
    update = _group_update("prompt:d1c00b95b0af4bd6:a39a7ffad4a3013f")

    await bot.handle_prompt_selection(update, _make_context())

    bot.db.get_active_session_id.assert_called_once_with(-100123)
    bot.db.create_session.assert_not_called()
    bot.db.save_conversation_context.assert_called_once()
    assert bot.db.save_conversation_context.call_args.args[0] == -100123
    assert -100123 in bot.openai.conversations


@pytest.mark.asyncio
async def test_group_session_switch_uses_group_conversation_key():
    bot = _make_bot()
    update = _group_update("session:switch:session-2")

    await bot.handle_session_callback(update, _make_context())

    bot.db.switch_active_session.assert_called_once_with(-100123, "session-2")
    bot.db.get_conversation_context.assert_called_once_with(-100123, "session-2")
    assert bot.openai.conversations[-100123] == [{"role": "user", "content": "group history"}]


@pytest.mark.asyncio
async def test_group_session_new_uses_group_key_and_lowercase_max_sessions_config():
    bot = _make_bot()
    bot.config["max_sessions"] = 3
    bot.config["MAX_SESSIONS"] = 99
    update = _group_update("session:new")

    await bot.handle_session_callback(update, _make_context())

    bot.db.create_session.assert_called_once_with(
        user_id=-100123,
        max_sessions=3,
        default_model=None,
        expected_pruned_session_ids=[],
        expected_pruned_versions={},
    )
    bot.openai.reset_chat_history.assert_called_once_with(
        chat_id=-100123,
        content='',
        session_id="session-new",
    )


@pytest.mark.asyncio
async def test_session_callback_waits_for_conversation_lock():
    bot = _make_bot()
    update = _group_update("session:new")
    lock = await bot._get_conversation_lock(-100123)
    await lock.acquire()

    task = asyncio.create_task(bot.handle_session_callback(update, _make_context()))
    await asyncio.sleep(0)
    assert not bot.db.create_session.called

    lock.release()
    await task

    bot.db.create_session.assert_called_once()


@pytest.mark.asyncio
async def test_group_session_delete_uses_group_conversation_key():
    bot = _make_bot()
    update = _group_update("session:delok:session-2:5feceb66ffc8")

    await bot.handle_session_callback(update, _make_context())

    assert bot._dispatch_session_before_delete.await_args.args == (-100123, "session-2")
    assert bot._dispatch_session_before_delete.await_args.kwargs["snapshot"].messages[0]["content"] == "group history"
    bot.db.delete_session.assert_called_once_with(
        -100123,
        "session-2",
        default_model=None, expected_version=0,
    )
    bot.db.get_active_session_id.assert_called_once_with(-100123)
    bot.db.get_conversation_context.assert_called_once_with(
        -100123,
        "session-active",
        default_model=None,
    )


@pytest.mark.asyncio
async def test_group_session_delete_enqueues_hindsight_after_db_delete():
    order = []
    bot = _make_bot()
    bot._dispatch_session_before_delete = AsyncMock(side_effect=lambda *_, **_kw: order.append("enqueue") or 10)
    bot.db.delete_session.side_effect = lambda *_args, **_kwargs: order.append("delete")
    update = _group_update("session:delok:session-2:5feceb66ffc8")

    await bot.handle_session_callback(update, _make_context())

    assert order == ["delete", "enqueue"]


@pytest.mark.asyncio
async def test_group_session_delete_continues_when_hook_dispatch_fails():
    bot = _make_bot()
    bot._dispatch_session_before_delete = lambda *args, **kwargs: ChatGPTTelegramBot._dispatch_session_before_delete(bot, *args, **kwargs)
    bot.openai.plugin_manager.dispatch_blocking.side_effect = RuntimeError("dispatch failed")
    update = _group_update("session:delok:session-2:5feceb66ffc8")

    await bot.handle_session_callback(update, _make_context())

    bot.db.delete_session.assert_called_once_with(
        -100123,
        "session-2",
        default_model=None, expected_version=0,
    )


@pytest.mark.asyncio
async def test_dispatch_session_before_delete_fires_hook_with_snapshot():
    bot = _make_bot()
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "remember this"},
    ]
    bot.db.get_conversation_context.return_value = (
        {"messages": messages},
        "Markdown",
        0.1,
        50,
        "session-2",
    )

    result = await ChatGPTTelegramBot._dispatch_session_before_delete(
        bot,
        -100123,
        "session-2",
    )

    assert result == 1
    bot.openai.plugin_manager.dispatch_blocking.assert_awaited_once()
    args, kwargs = bot.openai.plugin_manager.dispatch_blocking.await_args
    # event name, payload, user_id kw
    assert args[0] == HookEvent.ON_SESSION_BEFORE_DELETE
    payload = args[1]
    assert payload.user_id == -100123
    assert payload.session_id == "session-2"
    assert list(payload.messages) == messages
    assert kwargs == {"user_id": -100123}


@pytest.mark.asyncio
async def test_dispatch_session_before_delete_swallows_snapshot_read_error():
    from bot.database import ConversationContextCorruptError

    bot = _make_bot()
    bot.db.get_conversation_context.side_effect = ConversationContextCorruptError("broken json")

    result = await ChatGPTTelegramBot._dispatch_session_before_delete(
        bot,
        -100123,
        "session-2",
    )

    assert result == 0
    bot.openai.plugin_manager.dispatch_blocking.assert_not_awaited()


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.asyncio
async def test_group_session_new_prunes_old_sessions_after_hindsight_enqueue(active):
    bot = _make_bot()
    bot.config["max_sessions"] = 1
    bot.db.count_user_sessions.return_value = 1
    bot.db.get_active_session_id.return_value = "old-1" if active else "another"
    bot.db.get_oldest_session_ids_for_limit.return_value = ["old-1"]
    bot.db.list_user_sessions.return_value = [{"session_id": "old-1", "session_name": "Old"}]
    update = _group_update("session:new")
    await bot.handle_session_callback(update, _make_context())
    bot.db.create_session.assert_not_called()
    confirm = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    order = []
    bot._dispatch_session_before_delete = ChatGPTTelegramBot._dispatch_session_before_delete.__get__(bot)
    bot.openai.plugin_manager.dispatch_blocking.side_effect = lambda *_args, **_kwargs: order.append("hook")
    bot.db.create_session.side_effect = lambda **_kwargs: order.append("create") or "session-new"
    await bot.handle_session_callback(_group_update(confirm), _make_context())
    assert order == ["create", "hook"]
    payload = bot.openai.plugin_manager.dispatch_blocking.await_args.args[1]
    assert payload.session_id == "old-1"
    assert payload.was_active is active
    assert payload.session_created_at == "2026-01-01 10:00:00"
    assert bot.db.get_session_details.call_count == 3
    bot.db.get_session_details.assert_called_with(-100123, "old-1")
    assert payload.messages == ({"role": "user", "content": "group history"},)
    assert bot.db.create_session.call_args.kwargs["expected_pruned_session_ids"] == ["old-1"]
    assert bot.db.create_session.call_args.kwargs["expected_active_session_id"] == ("old-1" if active else "another")


@pytest.mark.asyncio
async def test_busy_session_delete_replies_without_waiting_for_the_conversation_lock():
    bot = _make_bot()
    bot.config["bot_language"] = "ru"
    update = _group_update("session:delete:session-active")
    owner = update.effective_chat.id
    lock = await bot._get_conversation_lock(owner)

    async with lock:
        bot._remember_inflight_session(owner, "session-active")
        try:
            await asyncio.wait_for(bot.handle_session_callback(update, _make_context()), timeout=1)
        finally:
            bot._forget_inflight_session(owner, "session-active")

    notice = update.callback_query.message.reply_text.call_args.args[0]
    assert "Дождитесь завершения, остановите запрос или создайте новую сессию" in notice
    bot._dispatch_session_before_delete.assert_not_awaited()
    bot.db.delete_session.assert_not_called()


@pytest.mark.asyncio
async def test_new_session_can_be_created_while_another_session_runs():
    bot = _make_bot()
    update = _group_update("session:new")
    owner = update.effective_chat.id
    lock = await bot._get_conversation_lock(owner)

    async with lock:
        bot._remember_inflight_session(owner, "session-active")
        try:
            await asyncio.wait_for(bot.handle_session_callback(update, _make_context()), timeout=1)
        finally:
            bot._forget_inflight_session(owner, "session-active")

    bot.db.create_session.assert_called_once()
    bot.openai.reset_chat_history.assert_not_awaited()
    bot.reset.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_session_at_limit_excludes_busy_session_and_explains_what_to_do():
    bot = _make_bot()
    bot.config.update(bot_language="ru", max_sessions=1)
    bot.db.count_user_sessions.return_value = 1
    update = _group_update("session:new")
    owner = update.effective_chat.id
    bot._remember_inflight_session(owner, "session-active")
    try:
        await bot.handle_session_callback(update, _make_context())
    finally:
        bot._forget_inflight_session(owner, "session-active")

    bot.db.get_oldest_session_ids_for_limit.assert_called_once_with(
        owner, max_sessions=1, exclude_session_ids=["session-active"],
    )
    bot.db.delete_sessions_by_ids.assert_not_called()
    bot.db.create_session.assert_not_called()
    assert "Достигнут лимит сессий" in update.callback_query.message.reply_text.call_args.args[0]


@pytest.mark.asyncio
async def test_private_session_switch_keeps_user_id_conversation_key():
    bot = _make_bot()
    update = _private_update("session:switch:session-2")

    await bot.handle_session_callback(update, _make_context())

    bot.db.switch_active_session.assert_called_once_with(42, "session-2")
    bot.db.get_conversation_context.assert_called_once_with(42, "session-2")
    assert bot.openai.conversations[42] == [{"role": "user", "content": "group history"}]


@pytest.mark.asyncio
async def test_mode_change_does_not_copy_cached_history_from_another_session():
    bot = _make_bot(active_sessions=[{"session_id": "session-new", "is_active": True}])
    bot.openai.load_session(-100123, "session-old", [{"role": "user", "content": "old history"}])
    bot.openai.history_session_id = lambda chat_id: bot.openai.loaded_conversation_sessions.get(chat_id)
    await bot.handle_prompt_selection(_group_update("prompt:d1c00b95b0af4bd6:a39a7ffad4a3013f"), _make_context())
    assert bot.openai.conversations[-100123][-1]["content"] == "group history"


@pytest.mark.asyncio
async def test_mode_change_preserves_warm_history_of_active_session():
    bot = _make_bot(active_sessions=[{"session_id": "session-new", "is_active": True}])
    bot.db.get_active_session_id.return_value = "session-new"
    bot.openai.load_session(-100123, "session-new", [{"role": "user", "content": "warm history"}])
    bot.openai.history_session_id = lambda chat_id: bot.openai.loaded_conversation_sessions.get(chat_id)
    await bot.handle_prompt_selection(_group_update("prompt:2c1ca2e48ccf5d78:a39a7ffad4a3013f"), _make_context())
    assert bot.openai.conversations[-100123][-1]["content"] == "warm history"
    bot.db.get_conversation_context.assert_not_called()


@pytest.mark.asyncio
async def test_session_preview_keeps_recent_messages_within_telegram_limit():
    bot = _make_bot()
    bot.db.get_session_details_async = AsyncMock(return_value={"session_name": "Test", "message_count": 100, "created_at": "today"})
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "user", "content": f"message {i} " + "😀" * 180} for i in range(100)
    ]}, "HTML", 0.1, 80, "session-1")
    update = _group_update("session:preview:session-1")
    await bot.handle_session_callback(update, _make_context())
    text = update.callback_query.edit_message_text.call_args.args[0]
    assert len(text.encode("utf-16-le")) // 2 <= 4096
    assert "message 99" in text
    assert "message 0 " not in text
    assert "session_preview_hidden_messages" in text or "Hidden messages" in text


@pytest.mark.asyncio
async def test_reset_menu_keeps_steering_queue():
    bot = _make_bot()
    bot.openai.clear_steering_messages = MagicMock()
    update = _group_update("session:back")
    update.callback_query = None
    update.message = update.effective_message
    update.message.is_topic_message = False
    await ChatGPTTelegramBot.reset(bot, update, _make_context())
    bot.openai.clear_steering_messages.assert_not_called()


@pytest.mark.asyncio
async def test_session_menu_pages_and_marks_active_session():
    sessions = [{"session_id": str(i), "session_name": f"Session {i}",
                 "is_active": i == 11, "message_count": 0} for i in range(12)]
    sessions[11]["session_name"] = "Active " + "x" * 100
    bot = _make_bot(active_sessions=sessions)
    bot.openai.get_current_model_async = AsyncMock(return_value="model")
    bot.reset = ChatGPTTelegramBot.reset.__get__(bot)
    first = _group_update("session:back")
    await bot.handle_session_callback(first, _make_context())
    markup = first.callback_query.edit_message_text.call_args.kwargs["reply_markup"]
    callbacks = [button.callback_data for row in markup.inline_keyboard for button in row]
    assert "session:page:1" in callbacks
    preview = next(button for row in markup.inline_keyboard for button in row if button.callback_data == "session:preview:11")
    assert "Active " in preview.text and preview.text.endswith("…")
    assert len(preview.text) < 100
    assert "session:switch:10" not in callbacks
    second = _group_update("session:page:1")
    await bot.handle_session_callback(second, _make_context())
    markup = second.callback_query.edit_message_text.call_args.kwargs["reply_markup"]
    buttons = [button for row in markup.inline_keyboard for button in row]
    assert any(button.callback_data == "session:page:0" for button in buttons)
    assert any(button.callback_data == "session:preview:11" and "Active " in button.text for button in buttons)
    assert not any(button.callback_data == "session:switch:11" for button in buttons)

@pytest.mark.asyncio
async def test_session_menu_shows_model_choice_and_busy_state():
    sessions = [{"session_id": "s1", "session_name": "One", "is_active": True, "message_count": 0},
                {"session_id": "s2", "session_name": "Two", "is_active": False, "message_count": 0}]
    bot = _make_bot(active_sessions=sessions)
    bot.openai.config = {"model": "a", "model_choices": ["a", "b"]}
    bot.openai.get_current_model_async = AsyncMock(return_value="a")
    bot.reset = ChatGPTTelegramBot.reset.__get__(bot)
    bot._remember_inflight_session(-100123, "s2")
    try:
        update = _group_update("session:back")
        await bot.handle_session_callback(update, _make_context())
        buttons = [b for row in update.callback_query.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard for b in row]
        assert any(b.callback_data == "session:change_model" for b in buttons)
        assert "Busy" in next(b.text for b in buttons if b.callback_data == "session:switch:s2")
    finally:
        bot._forget_inflight_session(-100123, "s2")
    bot.openai.config["model_choices"] = ["a"]
    update = _group_update("session:back")
    await bot.handle_session_callback(update, _make_context())
    buttons = [b for row in update.callback_query.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard for b in row]
    assert not any(b.callback_data == "session:change_model" for b in buttons)
    assert "Busy" not in next(b.text for b in buttons if b.callback_data == "session:switch:s2")


@pytest.mark.asyncio
async def test_session_preview_counts_dialogue_and_shows_attachments():
    bot = _make_bot()
    bot.db.get_session_details_async = AsyncMock(return_value={"session_name": "Test", "message_count": 99, "created_at": "today"})
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "system", "content": "secret system"},
        {"role": "tool", "content": "secret tool"},
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {}}]},
        {"role": "assistant", "content": "answer"},
    ]}, "HTML", 0.1, 80, "session-1")
    update = _group_update("session:preview:session-1")
    await bot.handle_session_callback(update, _make_context())
    text = update.callback_query.edit_message_text.call_args.args[0]
    assert "secret" not in text
    assert "hello" in text and "[Attachment]" in text and "answer" in text
    assert "Total messages: 2" in text

@pytest.mark.asyncio
async def test_session_preview_empty_history():
    bot = _make_bot()
    bot.db.get_session_details_async = AsyncMock(return_value={"session_name": "Empty", "message_count": 99, "created_at": "today"})
    bot.db.get_conversation_context.return_value = ({"messages": [{"role": "system", "content": "hidden"}]}, "HTML", 0.1, 80, "session-1")
    update = _group_update("session:preview:session-1")
    await bot.handle_session_callback(update, _make_context())
    text = update.callback_query.edit_message_text.call_args.args[0]
    assert "Total messages: 0" in text and "hidden" not in text


@pytest.mark.asyncio
async def test_old_mode_menu_does_not_change_new_session():
    import hashlib
    from bot.i18n import localized_text

    bot = _make_bot(active_sessions=[{"session_id": "new", "is_active": True}])
    bot.db.get_active_session_id.return_value = "new"

    def token(value):
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    update = _group_update(f"prompt:{token('old')}:{token('assistant')}")
    await bot.handle_prompt_selection(update, _make_context())
    bot.db.save_conversation_context.assert_not_called()
    assert update.callback_query.edit_message_text.await_args.args[0] == localized_text("session_mode_stale", "en")


@pytest.mark.asyncio
async def test_mode_selection_creates_first_session():
    import hashlib

    bot = _make_bot()
    bot.db.get_active_session_id.return_value = None

    def token(value):
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    update = _group_update(f"prompt:{token('None')}:{token('assistant')}")
    await bot.handle_prompt_selection(update, _make_context())
    assert bot.db.create_session.call_args.kwargs["expected_active_session_id"] is None
    assert bot.db.create_session.call_args.kwargs["expected_pruned_session_ids"] == []


@pytest.mark.asyncio
async def test_session_replacement_cancel_and_changed_candidate():
    bot = _make_bot()
    bot.config["max_sessions"] = 1
    bot.db.count_user_sessions.return_value = 1
    bot.db.get_oldest_session_ids_for_limit.return_value = ["old"]
    bot.db.list_user_sessions.return_value = [{"session_id": "old", "session_name": "Old"}]
    update = _group_update("session:new")
    await bot.handle_session_callback(update, _make_context())
    buttons = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0]
    await bot.handle_session_callback(_group_update(buttons[1].callback_data), _make_context())
    bot.db.create_session.assert_not_called()
    bot.db.get_oldest_session_ids_for_limit.return_value = ["other"]
    await bot.handle_session_callback(_group_update(buttons[0].callback_data), _make_context())
    bot.db.create_session.assert_not_called()
    bot._dispatch_session_before_delete.assert_not_awaited()


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.asyncio
async def test_failed_session_replacement_does_not_notify_plugins(stale):
    bot = _make_bot()
    bot.config["max_sessions"] = 1
    bot.db.count_user_sessions.return_value = 1
    bot.db.get_oldest_session_ids_for_limit.return_value = ["old"]
    bot.db.list_user_sessions.return_value = [{"session_id": "old", "session_name": "Old"}]
    if stale:
        from bot.db.sessions_repo import SessionCandidateChanged
        bot.db.create_session.side_effect = SessionCandidateChanged()
    else:
        bot.db.create_session.return_value = None
    bot._dispatch_session_before_delete = ChatGPTTelegramBot._dispatch_session_before_delete.__get__(bot)
    update = _group_update("session:new")
    await bot.handle_session_callback(update, _make_context())
    confirm = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    await bot.handle_session_callback(_group_update(confirm), _make_context())
    bot.openai.plugin_manager.dispatch_blocking.assert_not_awaited()


@pytest.mark.parametrize("language,menu_label,preview_label", [
    ("en", "User requests: 1", "Total messages: 2 (user and bot)"),
    ("ru", "Запросов пользователей: 1", "Всего сообщений: 2 (пользователи и бот)"),
])
@pytest.mark.asyncio
async def test_session_menu_and_preview_distinguish_message_counts(language, menu_label, preview_label):
    sessions = [{"session_id": "s1", "session_name": "One", "is_active": True, "message_count": 1}]
    bot = _make_bot(active_sessions=sessions)
    bot.config["bot_language"] = language
    bot.openai.config = {"model": "model"}
    bot.openai.get_current_model_async = AsyncMock(return_value="model")
    update = _group_update("session:back")
    await ChatGPTTelegramBot.reset(bot, update, _make_context())
    assert menu_label in update.callback_query.edit_message_text.await_args.kwargs["text"]
    bot.db.get_session_details_async = AsyncMock(return_value={"session_name": "One", "created_at": "today"})
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "user", "content": "hello"}, {"role": "assistant", "content": "answer"},
    ]}, "HTML", 0.1, 80, "s1")
    update = _group_update("session:preview:s1")
    await bot.handle_session_callback(update, _make_context())
    assert preview_label in update.callback_query.edit_message_text.await_args.args[0]

@pytest.mark.asyncio
async def test_session_delete_requires_confirmation_and_rechecks_owner():
    bot = _make_bot()
    bot.db.get_session_details_async = AsyncMock(return_value={"session_name": "Test", "message_count": 4, "version": 0})
    update = _group_update("session:delete:session-2")
    await bot.handle_session_callback(update, _make_context())
    bot.db.delete_session.assert_not_called()
    args = update.callback_query.edit_message_text.await_args
    assert "Test" in args.args[0]
    buttons = args.kwargs["reply_markup"].inline_keyboard[0]
    assert buttons[0].callback_data == "session:delok:session-2:5feceb66ffc8"
    assert buttons[1].callback_data == "session:back"
    bot.db.get_session_details_async.return_value = None
    await bot.handle_session_callback(_group_update(buttons[0].callback_data), _make_context())
    bot.db.delete_session.assert_not_called()

@pytest.mark.asyncio
async def test_confirmed_session_delete_rechecks_busy():
    bot = _make_bot()
    bot._protected_session_ids = lambda _key: {"session-2"}
    update = _group_update("session:delete_confirm:session-2")
    await bot.handle_session_callback(update, _make_context())
    bot.db.delete_session.assert_not_called()
    update.callback_query.message.reply_text.assert_awaited_once()

@pytest.mark.asyncio
async def test_switch_waits_for_model_history_before_loading_other_session():
    bot = _make_bot()
    model_lock = asyncio.Lock()
    bot.openai.session_history_lock = lambda _chat: model_lock
    bot.db.switch_active_session.return_value = True
    bot.reset = AsyncMock()
    await model_lock.acquire()
    task = asyncio.create_task(bot.handle_session_callback(_group_update("session:switch:session-2"), _make_context()))
    await asyncio.sleep(0.01)
    bot.db.switch_active_session.assert_not_called()
    model_lock.release()
    await task
    bot.db.switch_active_session.assert_called_once_with(-100123, "session-2")
    assert bot.openai.history_session_id(-100123) == "session-2"


@pytest.mark.asyncio
async def test_delete_stale_confirmation_does_not_dispatch_or_delete():
    bot = _make_bot()
    update = _group_update("session:delok:session-2:stale")
    await bot.handle_session_callback(update, _make_context())
    bot.db.delete_session.assert_not_called()
    bot._dispatch_session_before_delete.assert_not_awaited()
    buttons = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0]
    assert buttons[0].callback_data == "session:delok:session-2:5feceb66ffc8"

@pytest.mark.asyncio
async def test_first_model_choice_creates_session():
    import hashlib

    bot = _make_bot()
    bot.db.get_active_session_id.return_value = None
    bot._configured_openai_models = lambda: ["model-a"]
    bot.db.save_user_model = MagicMock()
    bot.db.save_user_model_async = AsyncMock(side_effect=bot.db.save_user_model)
    bot.reset = AsyncMock()
    session_token = hashlib.sha256(b"None").hexdigest()[:16]
    model_token = hashlib.sha256(b"model-a").hexdigest()[:16]
    await bot.handle_session_callback(_group_update(f"session:set_model_id:{session_token}:{model_token}"), _make_context())
    bot.db.create_session.assert_called_once()
    bot.db.save_user_model.assert_called_once_with(-100123, "model-a")

@pytest.mark.asyncio
async def test_real_helper_keeps_both_histories_when_switch_waits_for_model():
    import copy
    from tests.test_openai_helper_tool_calls import DummyDB, DummyPluginManager, _make_helper

    class SessionDB(DummyDB):
        def __init__(self):
            super().__init__()
            self.histories = {
                "A": [{"role": "user", "content": "history A"}],
                "B": [{"role": "user", "content": "history B"}],
            }
            self.active = "A"

        async def get_conversation_context_async(self, chat_id, session_id=None, **kwargs):
            session_id = session_id or self.active
            return {"messages": copy.deepcopy(self.histories[session_id])}, "HTML", 0.1, 80, session_id

        async def save_conversation_context_async(self, chat_id, context, parse_mode, temperature, percent, session_id, helper):
            self.histories[session_id] = copy.deepcopy(context["messages"])
            return None

        async def switch_active_session_async(self, chat_id, session_id):
            self.active = session_id
            return True

    db = SessionDB()
    helper = _make_helper(DummyPluginManager({}), db=db)
    helper.load_session(-100123, "A", db.histories["A"])
    started, release = asyncio.Event(), asyncio.Event()

    async def model_reply(chat_id, query, session_id, **kwargs):
        await helper._add_to_history(chat_id, "user", query, session_id)
        if session_id == "A":
            started.set()
            await release.wait()
        answer = f"answer {session_id}"
        await helper._add_to_history(chat_id, "assistant", answer, session_id)
        return answer, 1

    helper._get_chat_response_locked = model_reply
    bot = _make_bot()
    bot.openai = helper
    bot.db = db
    bot.reset = AsyncMock()
    response = asyncio.create_task(helper.get_chat_response(-100123, "question A", user_id=42, session_id="A"))
    await started.wait()
    switch = asyncio.create_task(bot.handle_session_callback(_group_update("session:switch:B"), _make_context()))
    await asyncio.sleep(0.01)
    assert db.active == "A"
    release.set()
    await response
    await switch
    assert [m["content"] for m in db.histories["A"]] == ["history A", "question A", "answer A"]
    assert [m["content"] for m in db.histories["B"]] == ["history B"]
    assert helper.history_session_id(-100123) == "B"
    await helper.get_chat_response(-100123, "question B", user_id=42, session_id="B")
    assert [m["content"] for m in db.histories["A"]] == ["history A", "question A", "answer A"]
    assert [m["content"] for m in db.histories["B"]] == ["history B", "question B", "answer B"]

@pytest.mark.asyncio
async def test_delete_waits_for_model_before_reading_version_and_dispatching():
    bot = _make_bot()
    model_lock = asyncio.Lock()
    bot.openai.session_history_lock = lambda _chat: model_lock
    await model_lock.acquire()
    task = asyncio.create_task(bot.handle_session_callback(_group_update("session:delok:session-2:5feceb66ffc8"), _make_context()))
    await asyncio.sleep(0.01)
    bot.db.get_session_details.assert_not_called()
    bot._dispatch_session_before_delete.assert_not_awaited()
    model_lock.release()
    await task
    bot._dispatch_session_before_delete.assert_awaited_once()
    bot.db.delete_session.assert_called_once()


@pytest.mark.asyncio
async def test_replacement_confirmation_rejects_changed_history():
    bot = _make_bot()
    bot.db.get_oldest_session_ids_for_limit.return_value = ["old"]
    bot.db.count_user_sessions.return_value = 5
    bot.db.list_user_sessions.return_value = [{"session_id": "old", "session_name": "Old"}]
    bot.db.get_session_details.return_value = {"version": 1}
    first = _group_update("session:new")
    await bot.handle_session_callback(first, _make_context())
    button = first.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
    bot.db.get_session_details.return_value = {"version": 2}
    await bot.handle_session_callback(_group_update(button.callback_data), _make_context())
    bot.db.create_session.assert_not_called()

@pytest.mark.asyncio
async def test_mode_selection_waits_for_model_history():
    bot = _make_bot()
    model_lock = asyncio.Lock()
    bot.openai.session_history_lock = lambda _chat: model_lock
    await model_lock.acquire()
    update = _group_update("prompt:d1c00b95b0af4bd6:a39a7ffad4a3013f")
    task = asyncio.create_task(bot.handle_prompt_selection(update, _make_context()))
    await asyncio.sleep(0.01)
    bot.db.get_conversation_context.assert_not_called()
    model_lock.release()
    await task
    bot.db.get_conversation_context.assert_called()

@pytest.mark.asyncio
async def test_delete_conflict_does_not_notify_plugins():
    from bot.db.sessions_repo import SessionCandidateChanged
    bot = _make_bot()
    bot.db.delete_session.side_effect = SessionCandidateChanged()
    await bot.handle_session_callback(_group_update('session:delok:session-2:5feceb66ffc8'), _make_context())
    bot._dispatch_session_before_delete.assert_not_awaited()

@pytest.mark.asyncio
async def test_session_buttons_show_activity_and_request_count():
    from bot.i18n import localized_text
    sessions = [{'session_id': 's1', 'session_name': 'One', 'is_active': True, 'message_count': 3},
                {'session_id': 's2', 'session_name': 'Two', 'is_active': False, 'message_count': 4}]
    bot = _make_bot(active_sessions=sessions)
    bot.openai.config = {'model': 'model'}
    bot.openai.get_current_model_async = AsyncMock(return_value='model')
    bot._protected_session_ids = lambda _: {'s2'}
    update = _group_update('session:back')
    await ChatGPTTelegramBot.reset(bot, update, _make_context())
    rows = update.callback_query.edit_message_text.await_args.kwargs['reply_markup'].inline_keyboard
    buttons = {button.callback_data: button.text for row in rows for button in row}
    assert buttons['session:switch:s1'].startswith('✓ One')
    assert '3' in buttons['session:switch:s1']
    assert buttons['session:switch:s2'].startswith(localized_text('session_busy', bot.config['bot_language']))
    assert '4' in buttons['session:switch:s2']
