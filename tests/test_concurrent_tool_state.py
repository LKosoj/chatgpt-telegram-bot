import asyncio
import importlib.util
import json
import sys
import types
from types import SimpleNamespace

import pytest


_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


_markdown2 = types.ModuleType("markdown2")
_markdown2.markdown = lambda text, *args, **kwargs: text
_install_module_if_missing("markdown2", _markdown2)

from bot.database import Database  # noqa: E402
from bot.openai_tool_handler import handle_function_call  # noqa: E402
from bot.plugins.db_handle import DbHandle  # noqa: E402
from bot.plugins.reminders import RemindersPlugin  # noqa: E402
from bot.request_context import RequestContext  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class ForbiddenLegacyHelper:
    @property
    def user_id(self):
        raise AssertionError("helper.user_id must not be read")

    @property
    def message_id(self):
        raise AssertionError("helper.message_id must not be read")


class FakeToolCall:
    def __init__(self, name, arguments):
        self.function = SimpleNamespace(name=name, arguments=arguments)


class FakeMessage:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.content = ""


class FakeChoice:
    def __init__(self, tool_calls):
        self.message = FakeMessage(tool_calls)


class FakeResponse:
    def __init__(self, tool_name, arguments):
        self.choices = [FakeChoice([FakeToolCall(tool_name, json.dumps(arguments))])]


class RacingPluginManager:
    def __init__(self, reminder_plugin=None):
        self.plugins = {}
        if reminder_plugin is not None:
            self.plugins["reminders.set_reminder"] = reminder_plugin
        self.first_call_started = asyncio.Event()
        self.second_call_started = asyncio.Event()
        self.call_count = 0

    def filter_allowed_plugins(self, allowed_plugins):
        return allowed_plugins

    def is_function_allowed(self, function_name, allowed_plugins):
        return True

    def set_db(self, db):
        self.db = db

    def disabled_plugins_for_user(self, user_id):
        return set()

    def is_plugin_disabled_for_user(self, plugin_name, user_id):
        return False

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.call_count += 1
        if self.call_count == 1:
            self.first_call_started.set()
            await self.second_call_started.wait()
        else:
            self.second_call_started.set()

        args = json.loads(arguments)
        if request_context is not None:
            args["request_context"] = request_context
        plugin = self.plugins[function_name]
        base_name = function_name.split(".", 1)[1]
        await plugin.execute(base_name, helper, **args)
        return json.dumps({
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "ok",
            }
        })


class SharedHelper:
    def __init__(self, plugin_manager):
        self.plugin_manager = plugin_manager
        self.config = {"bot_language": "en", "functions_max_consecutive_calls": 1}
        self.user_id = None
        self.message_id = None
        self.history = []

    def get_current_model(self, user_id, session_id=None):
        return "gpt-test"

    async def get_current_model_async(self, user_id, session_id=None):
        return "gpt-test"

    def _add_function_call_to_history(self, chat_id, function_name, content, **_kwargs):
        self.history.append((chat_id, function_name, content))

    def _localized_text(self, key, bot_language):
        return key


@pytest.fixture()
def reminders_db(tmp_path, monkeypatch):
    """Local fixture (only used by the reminders tests below): temp SQLite DB with
    the reminders schema applied, matching the pattern in test_reminders_fixes.py."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    Database._reset_singleton()
    db = Database()
    with db.get_connection() as conn:
        for stmt in RemindersPlugin().register_schema():
            conn.execute(stmt)
    yield db
    Database._reset_singleton()


@pytest.mark.asyncio
async def test_reminder_uses_request_context_message_id_not_shared_helper(tmp_path, reminders_db):
    plugin = RemindersPlugin()
    plugin.initialize(storage_root=str(tmp_path), db=DbHandle(reminders_db))
    request_context = RequestContext(
        chat_id=555,
        user_id=777,
        message_id=123,
        session_id="session-1",
    )
    helper = ForbiddenLegacyHelper()

    await plugin.execute(
        "set_reminder",
        helper,
        chat_id=request_context.plugin_chat_id,
        time="2030-01-01 12:30",
        message="check state",
        integration="telegram",
        current_time="2026-05-04 10:00",
        request_context=request_context,
    )

    reminder = await plugin.db_handle.fetch_one(
        "SELECT * FROM reminders WHERE owner_id = ?", (str(request_context.plugin_chat_id),)
    )
    assert reminder is not None
    assert reminder["reply_to_message_id"] == request_context.message_id


@pytest.mark.asyncio
async def test_concurrent_reminder_calls_keep_reply_message_ids_separate(tmp_path, reminders_db):
    plugin = RemindersPlugin()
    plugin.initialize(storage_root=str(tmp_path), db=DbHandle(reminders_db))
    plugin_manager = RacingPluginManager(reminder_plugin=plugin)
    helper = SharedHelper(plugin_manager)
    first_context = RequestContext(
        chat_id=1001,
        user_id=101,
        message_id=111,
        session_id="session-1",
    )
    second_context = RequestContext(
        chat_id=1002,
        user_id=202,
        message_id=222,
        session_id="session-2",
    )

    first = asyncio.create_task(handle_function_call(
        helper,
        chat_id=first_context.chat_id,
        response=FakeResponse(
            "reminders.set_reminder",
            {
                "time": "2030-01-01 12:30",
                "message": "first reminder",
                "integration": "telegram",
                "current_time": "2026-05-04 10:00",
            },
        ),
        allowed_plugins=["All"],
        user_id=first_context.user_id,
        request_context=first_context,
    ))
    await plugin_manager.first_call_started.wait()
    second = asyncio.create_task(handle_function_call(
        helper,
        chat_id=second_context.chat_id,
        response=FakeResponse(
            "reminders.set_reminder",
            {
                "time": "2030-01-01 12:45",
                "message": "second reminder",
                "integration": "telegram",
                "current_time": "2026-05-04 10:00",
            },
        ),
        allowed_plugins=["All"],
        user_id=second_context.user_id,
        request_context=second_context,
    ))

    await asyncio.gather(first, second)

    first_reminder = await plugin.db_handle.fetch_one(
        "SELECT * FROM reminders WHERE owner_id = ?", (str(first_context.user_id),)
    )
    second_reminder = await plugin.db_handle.fetch_one(
        "SELECT * FROM reminders WHERE owner_id = ?", (str(second_context.user_id),)
    )
    assert first_reminder["reply_to_message_id"] == first_context.message_id
    assert second_reminder["reply_to_message_id"] == second_context.message_id


@pytest.mark.asyncio
async def test_reminder_uses_explicit_message_id_without_request_context(tmp_path, reminders_db):
    plugin = RemindersPlugin()
    plugin.initialize(storage_root=str(tmp_path), db=DbHandle(reminders_db))
    helper = ForbiddenLegacyHelper()

    await plugin.execute(
        "set_reminder",
        helper,
        chat_id="555",
        time="2030-01-01 12:30",
        message="explicit reminder",
        integration="telegram",
        current_time="2026-05-04 10:00",
        message_id=444,
    )

    reminder = await plugin.db_handle.fetch_one("SELECT * FROM reminders WHERE owner_id = ?", ("555",))
    assert reminder is not None
    assert reminder["reply_to_message_id"] == 444


@pytest.mark.asyncio
async def test_reminder_list_tool_returns_empty_state(tmp_path, reminders_db):
    plugin = RemindersPlugin()
    plugin.initialize(storage_root=str(tmp_path), db=DbHandle(reminders_db))

    result = await plugin.execute(
        "list_reminders",
        ForbiddenLegacyHelper(),
        chat_id="555",
    )

    assert result == {
        "direct_result": {
            "kind": "text",
            "format": "markdown",
            "value": "You have no active reminders.",
        }
    }


@pytest.mark.asyncio
async def test_reminder_list_tool_returns_saved_reminders(tmp_path, reminders_db):
    plugin = RemindersPlugin()
    plugin.initialize(storage_root=str(tmp_path), db=DbHandle(reminders_db))
    await plugin.db_handle.execute(
        '''INSERT INTO reminders (id, owner_id, target_chat_id, time, message, integration, created_at)
           VALUES (?,?,?,?,?,?,?)''',
        ("rem-1", "555", "555", "2030-01-01T12:30:00", "check state", "telegram",
         "2020-01-01T00:00:00"),
    )

    result = await plugin.execute(
        "list_reminders",
        ForbiddenLegacyHelper(),
        chat_id="555",
    )

    value = result["direct_result"]["value"]
    assert result["direct_result"]["kind"] == "text"
    assert result["direct_result"]["format"] == "markdown"
    assert "Your reminders:" in value
    assert "01.01.2030 12:30" in value
    assert "check state" in value
    assert "rem-1" in value
