"""Tests for the reflection-step (T3) injected after failed tool calls.

When one or more tools in a batch fail (returning either an error payload or a
validation error before execution), `handle_function_call` appends exactly one
short `user`-role reflection note to the conversation that names the failed
tools and instructs the model to articulate the failure before retrying.
The note must NOT appear when all tools succeed nor when a direct result
short-circuits the loop.
"""

import importlib.util
import json
import sys
import types
from types import SimpleNamespace



_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


_markdown2 = types.ModuleType("markdown2")
_markdown2.markdown = lambda text, *args, **kwargs: text
_install_module_if_missing("markdown2", _markdown2)

from bot.openai_tool_handler import (  # noqa: E402
    REFLECTION_NOTE_PREFIX,
    REPEATED_FAILURE_NOTE_PREFIX,
    handle_function_call,
)
from tests.fakes import FakeChoice  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class FakeToolCall:
    def __init__(self, name, arguments, call_id=None):
        self.id = call_id or f"call_{name}"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))


class FakeResponse:
    def __init__(self, tool_calls=None, content="done"):
        self.choices = [FakeChoice(tool_calls=tool_calls, content=content)]


class ScriptedPluginManager:
    """Returns pre-configured tool responses keyed by function name."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def filter_allowed_plugins(self, allowed_plugins):
        return allowed_plugins

    def is_function_allowed(self, function_name, allowed_plugins):
        return True

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.calls.append(function_name)
        payload = self.responses.get(function_name, {"result": "ok"})
        return json.dumps(payload, ensure_ascii=False)

    def get_functions_specs(self, helper, model_to_use, allowed_plugins):
        return []


class FakeDB:
    def list_user_sessions(self, user_id, is_active=1):
        return []

    async def list_user_sessions_async(self, user_id, is_active=1):
        return self.list_user_sessions(user_id, is_active=is_active)


class FakeClient:
    def __init__(self):
        self.create_kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.create_kwargs.append(kwargs)
        return FakeResponse(content="done")


class RepeatingFailureClient:
    def __init__(self, tool_call):
        self.tool_call = tool_call
        self.calls = 0
        self.create_kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.create_kwargs.append(kwargs)
        self.calls += 1
        if self.calls == 1:
            return FakeResponse(tool_calls=[self.tool_call])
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

    def _mutable_history(self, chat_id):
        # T11: openai_tool_handler._conversation_messages() now calls this
        # instead of helper.conversations.setdefault(...) directly.
        return self.conversations.setdefault(chat_id, [])

    async def _apply_before_chat_request_mutators(self, **kwargs):
        return []

    def get_max_tokens(self, model_to_use, max_tokens_percent, chat_id):
        return 100


def _matching_messages(messages, prefix):
    return [
        m for m in messages
        if isinstance(m, dict)
        and m.get("role") == "user"
        and isinstance(m.get("content"), str)
        and m["content"].startswith(prefix)
    ]


def _reflection_messages(helper):
    return [
        m
        for call in helper.client.create_kwargs
        for m in _matching_messages(call.get("messages", []), REFLECTION_NOTE_PREFIX)
    ]


def _repeated_failure_messages(helper):
    return [
        m
        for call in helper.client.create_kwargs
        for m in _matching_messages(call.get("messages", []), REPEATED_FAILURE_NOTE_PREFIX)
    ]


def _assert_no_synthetic_notes_in_history(helper):
    history = helper.conversations[1234]
    assert _matching_messages(history, REFLECTION_NOTE_PREFIX) == []
    assert _matching_messages(history, REPEATED_FAILURE_NOTE_PREFIX) == []


async def _run(helper, tool_calls):
    return await handle_function_call(
        helper,
        chat_id=1234,
        response=FakeResponse(tool_calls=tool_calls),
        allowed_plugins=["All"],
        user_id=42,
    )


async def test_reflection_injected_on_failed_tool():
    pm = ScriptedPluginManager({"alpha.fail": {"error": "boom"}})
    helper = FakeHelper(pm)

    await _run(helper, [FakeToolCall("alpha.fail", {})])

    notes = _reflection_messages(helper)
    assert len(notes) == 1, helper.client.create_kwargs
    content = notes[0]["content"]
    assert "alpha.fail" in content
    assert "следующим действием" in content
    assert len(content) <= 400
    _assert_no_synthetic_notes_in_history(helper)


async def test_reflection_injected_on_ok_false_tool():
    pm = ScriptedPluginManager({"alpha.fail": {"ok": False, "code": "REMOTE_BLOCKED", "message": "blocked"}})
    helper = FakeHelper(pm)

    await _run(helper, [FakeToolCall("alpha.fail", {})])

    notes = _reflection_messages(helper)
    assert len(notes) == 1, helper.client.create_kwargs
    assert "alpha.fail" in notes[0]["content"]
    _assert_no_synthetic_notes_in_history(helper)


async def test_no_reflection_on_empty_success():
    pm = ScriptedPluginManager({"alpha.search": {"results": []}})
    helper = FakeHelper(pm)

    await _run(helper, [FakeToolCall("alpha.search", {})])

    assert _reflection_messages(helper) == []
    _assert_no_synthetic_notes_in_history(helper)


async def test_no_reflection_on_direct_result():
    pm = ScriptedPluginManager({
        "alpha.deliver": {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "ok",
            }
        }
    })
    helper = FakeHelper(pm)

    await _run(helper, [FakeToolCall("alpha.deliver", {})])

    assert _reflection_messages(helper) == []
    _assert_no_synthetic_notes_in_history(helper)


async def test_reflection_only_for_failed_in_batch():
    pm = ScriptedPluginManager({
        "alpha.ok1": {"result": "a"},
        "alpha.ok2": {"result": "b"},
        "alpha.ok3": {"result": "c"},
        "alpha.ok4": {"result": "d"},
        "alpha.broken": {"error": "kaboom"},
    })
    helper = FakeHelper(pm)

    await _run(
        helper,
        [
            FakeToolCall("alpha.ok1", {}),
            FakeToolCall("alpha.ok2", {}),
            FakeToolCall("alpha.broken", {}),
            FakeToolCall("alpha.ok3", {}),
            FakeToolCall("alpha.ok4", {}),
        ],
    )

    notes = _reflection_messages(helper)
    assert len(notes) == 1
    content = notes[0]["content"]
    assert "alpha.broken" in content
    for ok_name in ("alpha.ok1", "alpha.ok2", "alpha.ok3", "alpha.ok4"):
        assert ok_name not in content
    _assert_no_synthetic_notes_in_history(helper)


async def test_repeated_identical_failed_tool_adds_escalation_note():
    tool_call = FakeToolCall("alpha.fail", {"query": "same"})
    pm = ScriptedPluginManager({"alpha.fail": {"error": "boom"}})
    helper = FakeHelper(pm)
    helper.config["functions_max_consecutive_calls"] = 2
    helper.client = RepeatingFailureClient(tool_call)

    await _run(helper, [tool_call])

    notes = _repeated_failure_messages(helper)
    assert len(notes) == 1
    assert "alpha.fail" in notes[0]["content"]
    assert "same arguments" in notes[0]["content"]
    second_call_messages = helper.client.create_kwargs[1]["messages"]
    assert second_call_messages[0]["content"].startswith(REPEATED_FAILURE_NOTE_PREFIX)
    assert second_call_messages[1]["content"].startswith(REFLECTION_NOTE_PREFIX)
    _assert_no_synthetic_notes_in_history(helper)


async def test_same_batch_duplicate_failed_tools_do_not_add_escalation_note():
    pm = ScriptedPluginManager({"alpha.fail": {"error": "boom"}})
    helper = FakeHelper(pm)

    await _run(
        helper,
        [
            FakeToolCall("alpha.fail", {"query": "same"}, call_id="call_1"),
            FakeToolCall("alpha.fail", {"query": "same"}, call_id="call_2"),
        ],
    )

    assert _repeated_failure_messages(helper) == []
    _assert_no_synthetic_notes_in_history(helper)


async def test_repeated_failure_note_in_skills_agent_mentions_plan_update():
    tool_call = FakeToolCall("alpha.fail", {"query": "same"})
    pm = ScriptedPluginManager({"alpha.fail": {"error": "boom"}})
    helper = FakeHelper(pm)
    helper.config["functions_max_consecutive_calls"] = 2
    helper.client = RepeatingFailureClient(tool_call)
    helper.conversations[1234] = [
        {"role": "system", "content": "skills agent", "mode_key": "skills_agent"}
    ]

    await _run(helper, [tool_call])

    notes = _repeated_failure_messages(helper)
    assert len(notes) == 1
    assert "active plan" in notes[0]["content"]
    _assert_no_synthetic_notes_in_history(helper)
