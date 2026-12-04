from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.chat_modes_registry import ChatModesRegistry
from bot.conversation_state import ChatStateRegistry
from bot.openai_helper import OpenAIHelper
from bot.plugin_manager import PluginManager
from bot.plugins.hindsight_memory import HindsightMemoryPlugin
from bot.plugins.hooks import BeforeChatRequestPayload


class _SpyHindsightPlugin(HindsightMemoryPlugin):
    """HindsightMemoryPlugin subclass that records on_before_chat_request calls."""

    def __init__(self):
        super().__init__()
        self.calls: list[BeforeChatRequestPayload] = []

    async def on_before_chat_request(self, messages, payload):
        self.calls.append(payload)
        return [
            {"role": "system", "content": "[HINDSIGHT_MEMORY_CONTEXT]\nremembered"},
            *messages,
        ]


def _make_manager_with_hindsight() -> tuple[PluginManager, _SpyHindsightPlugin]:
    pm = PluginManager.__new__(PluginManager)
    pm.config = {}
    pm.db = None
    pm.db_handle = None
    pm.openai = None
    pm.bot = None
    pm.storage_root = None
    pm.strict_validation = False
    pm._user_settings_override = None
    pm.plugin_instances = {}
    pm.plugins = {"hindsight_memory": _SpyHindsightPlugin}
    plugin = _SpyHindsightPlugin()
    pm.plugin_instances["hindsight_memory"] = plugin
    return pm, plugin


def test_hindsight_memory_plugin_declares_mode_scoped_hooks():
    assert HindsightMemoryPlugin.mode_scoped_hooks is True
    assert HindsightMemoryPlugin().mode_scoped_hooks is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed_plugins",
    [
        ["weather", "codeinterpreter"],
        ["None"],
        [],
    ],
)
async def test_apply_mutators_skips_hindsight_when_not_in_allowed_plugins(allowed_plugins):
    pm, plugin = _make_manager_with_hindsight()
    payload = BeforeChatRequestPayload(chat_id=1, user_id=42, request_id="r1")
    base = [{"role": "user", "content": "hello"}]

    result = await pm.apply_mutators(
        "on_before_chat_request",
        payload,
        base,
        user_id=42,
        allowed_plugins=allowed_plugins,
    )

    assert plugin.calls == []
    assert result == base


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed_plugins",
    [
        ["All"],
        ["hindsight_memory"],
        ["weather", "hindsight_memory"],
    ],
)
async def test_apply_mutators_invokes_hindsight_when_allowed(allowed_plugins):
    pm, plugin = _make_manager_with_hindsight()
    payload = BeforeChatRequestPayload(chat_id=1, user_id=42, request_id="r2")
    base = [{"role": "user", "content": "hello"}]

    result = await pm.apply_mutators(
        "on_before_chat_request",
        payload,
        base,
        user_id=42,
        allowed_plugins=allowed_plugins,
    )

    assert len(plugin.calls) == 1
    assert result[0]["content"].startswith("[HINDSIGHT_MEMORY_CONTEXT]")


def _make_minimal_helper(pm: PluginManager) -> OpenAIHelper:
    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper.config = {"bot_language": "ru", "show_plugins_used": False}
    helper.plugin_manager = pm
    helper.chat_modes_registry = ChatModesRegistry("bot/chat_modes.yml")
    helper.db = SimpleNamespace(list_session_files=AsyncMock(return_value=[]))
    helper._chat_states = ChatStateRegistry()
    helper.session_logger = None
    return helper


@pytest.mark.asyncio
async def test_openai_helper_passes_allowed_plugins_to_apply_mutators_and_skips_in_tutor_mode():
    pm, plugin = _make_manager_with_hindsight()
    recorded_allowed: list[object] = []
    real_apply = pm.apply_mutators

    async def spy_apply(event_name, payload, value, *, user_id=None, allowed_plugins=None):
        recorded_allowed.append(allowed_plugins)
        return await real_apply(
            event_name,
            payload,
            value,
            user_id=user_id,
            allowed_plugins=allowed_plugins,
        )

    pm.apply_mutators = spy_apply  # type: ignore[method-assign]
    helper = _make_minimal_helper(pm)

    tutor_mode = helper.chat_modes_registry.get_mode_by_key("school_tutor")
    assert tutor_mode is not None
    assert "hindsight_memory" not in tutor_mode["tools"]

    helper.conversations[10] = [
        {"role": "system", "content": tutor_mode["prompt_start"], "mode_key": "school_tutor"},
        {"role": "user", "content": "Помоги решить уравнение"},
    ]

    result = await helper._apply_before_chat_request_mutators(
        chat_id=10,
        user_id=42,
        session_id="s-tutor",
        request_id="req-1",
        persist=False,
    )

    assert len(recorded_allowed) == 1
    assert isinstance(recorded_allowed[0], list)
    assert "hindsight_memory" not in recorded_allowed[0]
    assert "All" not in recorded_allowed[0]
    assert plugin.calls == []
    assert all("[HINDSIGHT_MEMORY_CONTEXT]" not in m.get("content", "") for m in result)


@pytest.mark.asyncio
async def test_openai_helper_runs_hindsight_mutator_in_assistant_mode():
    pm, plugin = _make_manager_with_hindsight()
    recorded_allowed: list[object] = []
    real_apply = pm.apply_mutators

    async def spy_apply(event_name, payload, value, *, user_id=None, allowed_plugins=None):
        recorded_allowed.append(allowed_plugins)
        return await real_apply(
            event_name,
            payload,
            value,
            user_id=user_id,
            allowed_plugins=allowed_plugins,
        )

    pm.apply_mutators = spy_apply  # type: ignore[method-assign]
    helper = _make_minimal_helper(pm)

    assistant_mode = helper.chat_modes_registry.get_mode_by_key("assistant")
    assert assistant_mode is not None
    assert "All" in assistant_mode["tools"]

    helper.conversations[11] = [
        {"role": "system", "content": assistant_mode["prompt_start"], "mode_key": "assistant"},
        {"role": "user", "content": "Что мы обсуждали вчера?"},
    ]

    result = await helper._apply_before_chat_request_mutators(
        chat_id=11,
        user_id=42,
        session_id="s-assistant",
        request_id="req-2",
        persist=False,
    )

    assert recorded_allowed == [["All"]]
    assert len(plugin.calls) == 1
    assert any("[HINDSIGHT_MEMORY_CONTEXT]" in m.get("content", "") for m in result)
