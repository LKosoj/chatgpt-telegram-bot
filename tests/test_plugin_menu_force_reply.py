import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bot.messengers import ForceReply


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

from bot.i18n import localized_text  # noqa: E402
from bot.telegram_bot import ChatGPTTelegramBot  # noqa: E402
from tests.fakes import FakeEncoding  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class FakeCallbackMessage:
    def __init__(self):
        self.reply_text = AsyncMock(return_value=SimpleNamespace(message_id=777))
        self.delete = AsyncMock()


class FakeCallbackQuery:
    def __init__(self):
        self.data = "pluginmenu:input:notes:0"
        self.message = FakeCallbackMessage()
        self.answer = AsyncMock()
        self.edit_message_text = AsyncMock()


class FakePluginManager:
    def __init__(self, disabled_plugins=None):
        self._disabled_plugins = disabled_plugins or set()

    def is_plugin_disabled_for_user(self, plugin_name, user_id):
        return plugin_name in self._disabled_plugins

    def disabled_plugins_for_user(self, user_id):
        return set()


def _make_bot(disabled_plugins=None):
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {"allowed_user_ids": "*", "bot_language": "en"}
    bot.openai = SimpleNamespace(plugin_manager=FakePluginManager(disabled_plugins))
    bot.plugin_menu_page_size = 6
    bot.plugin_menu_entries = [
        {
            "plugin_name": "notes",
            "command": "note",
            "args": "title body",
            "description": "Create a note",
        }
    ]
    bot._user_plugin_menu_entries = {}
    return bot


@pytest.mark.asyncio
async def test_plugin_menu_input_imports_force_reply():
    bot = _make_bot()
    update = SimpleNamespace(callback_query=FakeCallbackQuery())
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    query = update.callback_query
    query.answer.assert_awaited_once()
    query.edit_message_text.assert_not_called()
    query.message.reply_text.assert_awaited_once()

    reply_args = query.message.reply_text.await_args.args
    reply_kwargs = query.message.reply_text.await_args.kwargs
    assert reply_args == ("Enter parameters for /note title body",)
    reply_markup = reply_kwargs["reply_markup"]
    assert isinstance(reply_markup, ForceReply)
    assert reply_markup.force_reply is True
    assert reply_markup.selective is True
    assert context.user_data["plugin_menu_pending"] == {
        (None, None, 777): {"plugin": "notes", "cmd_id": "0", "menu_id": None},
    }


@pytest.mark.asyncio
async def test_plugin_menu_close_preserves_pending_state():
    bot = _make_bot()
    query = FakeCallbackQuery()
    query.data = "pluginmenu:close"
    update = SimpleNamespace(callback_query=query)
    context = SimpleNamespace(user_data={"plugin_menu_pending": {"plugin": "notes"}})

    await bot.handle_plugin_menu_callback(update, context)

    query.answer.assert_awaited_once()
    query.message.delete.assert_awaited_once()
    query.edit_message_text.assert_not_called()
    assert context.user_data["plugin_menu_pending"] == {"plugin": "notes"}


def test_plugins_menu_markup_has_close_button():
    bot = _make_bot()

    markup = bot._build_plugins_menu(page=0, plugin=None)

    close_button = markup.inline_keyboard[-1][0]
    assert close_button.text == "❌ Close"
    assert close_button.callback_data == "pluginmenu:close"


@pytest.mark.asyncio
async def test_plugin_menu_command_usage_view_has_close_button():
    bot = _make_bot()
    query = FakeCallbackQuery()
    query.data = "pluginmenu:cmd:notes:0"
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    reply_markup = query.edit_message_text.await_args.kwargs["reply_markup"]
    close_button = reply_markup.inline_keyboard[-1][0]
    assert close_button.text == "❌ Close"
    assert close_button.callback_data == "pluginmenu:close"


@pytest.mark.asyncio
async def test_plugin_menu_input_unavailable_command_replies_and_returns():
    """B7 (C15): action='input' with an unknown cmd_id replies with the
    'unavailable' message and does not prompt for a ForceReply."""
    bot = _make_bot()
    query = FakeCallbackQuery()
    query.data = "pluginmenu:input:notes:99"
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    query.edit_message_text.assert_awaited_once_with(
        localized_text('plugins_menu_command_unavailable', 'en')
    )
    query.message.reply_text.assert_not_called()
    assert "plugin_menu_pending" not in context.user_data


@pytest.mark.asyncio
async def test_plugin_menu_input_disabled_plugin_replies_and_returns():
    """B7 (C15): action='input' for a disabled plugin replies with the
    'disabled' message and does not prompt for a ForceReply."""
    bot = _make_bot(disabled_plugins={"notes"})
    query = FakeCallbackQuery()
    query.data = "pluginmenu:input:notes:0"
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    query.edit_message_text.assert_awaited_once_with(
        localized_text('settings_plugin_disabled', 'en').format(plugin="notes")
    )
    query.message.reply_text.assert_not_called()
    assert "plugin_menu_pending" not in context.user_data


@pytest.mark.asyncio
async def test_plugin_menu_cmd_unavailable_command_replies_and_returns():
    """B7 (C15): action='cmd' with an unknown cmd_id replies with the
    'unavailable' message."""
    bot = _make_bot()
    query = FakeCallbackQuery()
    query.data = "pluginmenu:cmd:notes:99"
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    query.edit_message_text.assert_awaited_once_with(
        localized_text('plugins_menu_command_unavailable', 'en')
    )


@pytest.mark.asyncio
async def test_plugin_menu_cmd_disabled_plugin_replies_and_returns():
    """B7 (C15): action='cmd' for a disabled plugin replies with the
    'disabled' message."""
    bot = _make_bot(disabled_plugins={"notes"})
    query = FakeCallbackQuery()
    query.data = "pluginmenu:cmd:notes:0"
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    context = SimpleNamespace(user_data={})

    await bot.handle_plugin_menu_callback(update, context)

    query.edit_message_text.assert_awaited_once_with(
        localized_text('settings_plugin_disabled', 'en').format(plugin="notes")
    )


def test_resolve_menu_entries_falls_back_to_global():
    """_resolve_menu_entries returns global entries when no per-user entry exists."""
    bot = _make_bot()
    assert bot._resolve_menu_entries(user_id=999) is bot.plugin_menu_entries
    assert bot._resolve_menu_entries(user_id=None) is bot.plugin_menu_entries


def test_resolve_menu_entries_returns_per_user():
    """_resolve_menu_entries returns user-specific entries when available."""
    bot = _make_bot()
    user_entries = [{"plugin_name": "reminders", "command": "remind", "description": "Set reminder"}]
    bot._user_plugin_menu_entries[42] = user_entries
    assert bot._resolve_menu_entries(user_id=42) is user_entries
    # Another user still gets global fallback
    assert bot._resolve_menu_entries(user_id=99) is bot.plugin_menu_entries


def test_get_plugins_list_uses_per_user_entries():
    """_get_plugins_list scopes to the calling user's entries."""
    bot = _make_bot()
    # user 42 has only "reminders"
    bot._user_plugin_menu_entries[42] = [
        {"plugin_name": "reminders", "command": "remind", "description": "remind"}
    ]
    assert bot._get_plugins_list(user_id=42) == ["reminders"]
    # user 99 falls back to global which has "notes"
    assert bot._get_plugins_list(user_id=99) == ["notes"]


def test_get_plugin_command_uses_per_user_entries():
    """_get_plugin_command resolves against the correct user's entries."""
    bot = _make_bot()
    private_entry = {"plugin_name": "private_plugin", "command": "secret", "description": "secret cmd"}
    bot._user_plugin_menu_entries[7] = [private_entry]
    # user 7 can find their private command
    assert bot._get_plugin_command("private_plugin", "0", user_id=7) is private_entry
    # user 5 falls back to global (notes plugin), not private_plugin
    assert bot._get_plugin_command("private_plugin", "0", user_id=5) is None

@pytest.mark.asyncio
async def test_parameter_replies_are_scoped_and_consumed_individually():
    bot = _make_bot()
    bot.handle_plugin_command = AsyncMock()
    context = SimpleNamespace(user_data={})
    for chat_id, message_id in [(1, 777), (1, 778), (2, 777)]:
        query = FakeCallbackQuery()
        query.message.reply_text.return_value.message_id = message_id
        update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=chat_id))
        await bot.handle_plugin_menu_callback(update, context)
    assert len(context.user_data["plugin_menu_pending"]) == 3
    message = SimpleNamespace(reply_to_message=SimpleNamespace(message_id=777), text="one two", reply_text=AsyncMock())
    update = SimpleNamespace(message=message, effective_message=message, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=2))
    await bot.handle_plugin_menu_args_reply(update, context)
    assert context.args == ["one", "two"]
    assert set(context.user_data["plugin_menu_pending"]) == {(42, 1, 777), (42, 1, 778)}
    bot.handle_plugin_command.assert_awaited_once()

@pytest.mark.asyncio
async def test_closing_one_plugin_menu_clears_only_its_prompts():
    bot = _make_bot()
    query = FakeCallbackQuery()
    query.data = "pluginmenu:close"
    query.message.message_id = 12
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=1))
    pending = {(42, 1, 100): {"menu_id": 12}, (42, 1, 101): {"menu_id": 13}, (42, 2, 100): {"menu_id": 12}}
    context = SimpleNamespace(user_data={"plugin_menu_pending": pending})
    await bot.handle_plugin_menu_callback(update, context)
    assert set(pending) == {(42, 1, 101), (42, 2, 100)}
