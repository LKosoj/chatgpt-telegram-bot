import json
import importlib.util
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

from bot.openai_tool_handler import handle_function_call  # noqa: E402
from bot.plugin_manager import PluginManager  # noqa: E402
from bot.plugins.reminders import RemindersPlugin  # noqa: E402
from bot.request_context import RequestContext  # noqa: E402
from tests.fakes import FakeChoice  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class FakeToolCall:
    def __init__(self, name, arguments):
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))


class FakeResponse:
    def __init__(self, tool_name=None, arguments=None, content="done"):
        tool_calls = None
        if tool_name is not None:
            tool_calls = [FakeToolCall(tool_name, arguments or {})]
        self.choices = [FakeChoice(tool_calls=tool_calls, content=content)]


class RecordingPluginManager:
    def __init__(self):
        self.calls = []

    def filter_allowed_plugins(self, allowed_plugins):
        return allowed_plugins

    def is_function_allowed(self, function_name, allowed_plugins):
        return True

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.calls.append((function_name, json.loads(arguments), request_context))
        return json.dumps({
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "ok",
            }
        })


class FakeDB:
    def list_user_sessions(self, user_id, is_active=1):
        return []

    async def list_user_sessions_async(self, user_id, is_active=1):
        return self.list_user_sessions(user_id, is_active=is_active)


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        return FakeResponse(content="done")


class FakeHelper:
    def __init__(self, plugin_manager):
        self.plugin_manager = plugin_manager
        self.config = {"bot_language": "en", "functions_max_consecutive_calls": 1}
        self.db = FakeDB()
        self.client = FakeClient()
        self.conversations = {1234: []}
        self.history = []

    def get_current_model(self, user_id, session_id=None):
        return "gpt-test"

    async def get_current_model_async(self, user_id, session_id=None):
        return "gpt-test"

    async def chat_completion(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)

    def _add_function_call_to_history(self, chat_id, function_name, content, **_kwargs):
        self.history.append((chat_id, function_name, content))

    async def _apply_before_chat_request_mutators(self, **kwargs):
        return []

    def get_max_tokens(self, model_to_use, max_tokens_percent, chat_id):
        return 100

    def _localized_text(self, key, bot_language):
        return key


@pytest.mark.asyncio
async def test_tool_injected_chat_id_is_plugin_string():
    plugin_manager = RecordingPluginManager()
    helper = FakeHelper(plugin_manager)
    request_context = RequestContext(chat_id=1234, user_id=42, message_id=99)

    await handle_function_call(
        helper,
        chat_id=1234,
        response=FakeResponse("text_document_qa.list_documents", {}),
        allowed_plugins=["All"],
        user_id=42,
        request_context=request_context,
    )

    function_name, arguments, call_context = plugin_manager.calls[0]
    assert function_name == "text_document_qa.list_documents"
    assert arguments["chat_id"] == 1234
    assert isinstance(arguments["chat_id"], int)
    assert arguments["user_id"] == 42
    assert arguments["message_id"] == 99
    assert call_context is request_context


@pytest.mark.asyncio
async def test_legacy_tool_injected_chat_id_is_plugin_string():
    plugin_manager = RecordingPluginManager()
    helper = FakeHelper(plugin_manager)

    await handle_function_call(
        helper,
        chat_id=1234,
        response=FakeResponse("text_document_qa.list_documents", {
            "chat_id": 999,
            "user_id": 999,
            "message_id": 999,
            "request_context": {"user_id": 999},
        }),
        allowed_plugins=["All"],
        user_id=42,
    )

    _function_name, arguments, _call_context = plugin_manager.calls[0]
    assert arguments["chat_id"] == 1234
    assert isinstance(arguments["chat_id"], int)
    assert arguments["user_id"] == 42
    assert "message_id" not in arguments
    assert "request_context" not in arguments


def test_model_visible_required_args_exclude_internal_chat_id(tmp_path):
    plugin_manager = object.__new__(PluginManager)
    plugin_manager.plugins = {"reminders": RemindersPlugin}
    plugin_manager.plugin_instances = {}
    plugin_manager.openai = None
    plugin_manager.bot = None
    plugin_manager.storage_root = str(tmp_path)
    plugin_manager.strict_validation = False

    specs = plugin_manager.get_functions_specs(
        helper=None,
        model_to_use="gpt-test",
        allowed_plugins=["reminders"],
    )
    set_reminder_spec = next(
        item["function"]
        for item in specs
        if item["function"]["name"] == "reminders_set_reminder"
    )

    required = set_reminder_spec["parameters"].get("required", [])
    assert "chat_id" not in required
    assert "user_id" not in required
    assert "message_id" not in required
