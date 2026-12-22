"""Tests for Task 0 lightweight harness telemetry logging."""
from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from bot.chat_modes_registry import ChatModesRegistry
from bot.llm.compaction import _log_summarization_trigger
from bot.llm.provider_calls import _tool_specs_footprint
from bot.openai_helper import OpenAIHelper
from bot.openai_tool_handler import (
    _call_function_bounded,
    _detect_tool_output_truncated,
    _resolve_chat_mode,
    _resolve_tool_plugin_id,
)
from bot.tool_result import normalize_tool_result


# ---------------------------------------------------------------------------
# 1. Tool execution telemetry
# ---------------------------------------------------------------------------


class _FakePluginManager:
    def __init__(self, *, return_value=None, raise_exc=None, plugin_map=None):
        self._return_value = return_value if return_value is not None else json.dumps({"result": "ok"})
        self._raise_exc = raise_exc
        self._plugin_map = plugin_map or {}

    def get_plugin_name_by_function_name(self, function_name):
        return self._plugin_map.get(function_name)

    async def call_function(self, name, helper, args, request_context=None):
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._return_value


class _MinimalPluginManager:
    """No get_plugin_name_by_function_name method."""

    def __init__(self, return_value):
        self._return_value = return_value

    async def call_function(self, name, helper, args, request_context=None):
        return self._return_value


async def test_tool_execution_telemetry_normal(caplog):
    helper = SimpleNamespace(
        plugin_manager=_FakePluginManager(
            return_value=json.dumps({"result": "hello"}),
            plugin_map={"weather.get_forecast": "weather"},
        ),
        conversations={
            101: [
                {"role": "system", "content": "You are helpful.", "mode_key": "assistant"},
                {"role": "user", "content": "hi"},
            ]
        },
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        result = await _call_function_bounded(
            helper,
            "weather.get_forecast",
            json.dumps({"chat_id": 101}),
            None,
            asyncio.Semaphore(1),
        )

    assert result == json.dumps({"result": "hello"})
    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    msg = messages[0]
    assert "function_name=weather.get_forecast" in msg
    assert "plugin_id=weather" in msg
    assert "chat_mode=assistant" in msg
    assert "ok=True" in msg
    assert f"output_chars={len(result)}" in msg
    assert "truncated=False" in msg
    assert "duration_ms=" in msg


async def test_tool_execution_telemetry_resolves_mode_via_fallback(caplog):
    class _FakeRegistry:
        def get_mode_key_by_system_prompt(self, system_content):
            return "custom_mode" if system_content == "Custom prompt" else None

    helper = SimpleNamespace(
        plugin_manager=_FakePluginManager(
            return_value=json.dumps({"result": "ok"}),
            plugin_map={"calc.add": "calc"},
        ),
        conversations={
            202: [{"role": "system", "content": "Custom prompt"}],
        },
        chat_modes_registry=_FakeRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        await _call_function_bounded(
            helper,
            "calc.add",
            json.dumps({"chat_id": 202}),
            None,
            asyncio.Semaphore(1),
        )

    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    assert "chat_mode=custom_mode" in messages[0]


@pytest.mark.parametrize(
    "payload",
    [
        {"truncated": True, "text": "abc"},
        {"output_truncated": True, "output": "abc"},
        {"stdout_truncated": True, "stdout": "abc"},
        {"stderr_truncated": True, "stderr": "abc"},
    ],
)
async def test_tool_execution_telemetry_truncated_dict(caplog, payload):
    helper = SimpleNamespace(
        plugin_manager=_FakePluginManager(return_value=json.dumps(payload)),
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        await _call_function_bounded(
            helper,
            "shell.exec",
            "{}",
            None,
            asyncio.Semaphore(1),
        )

    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    assert "truncated=True" in messages[0]
    assert "plugin_id=shell" in messages[0]


@pytest.mark.parametrize(
    "text",
    [
        "some output... [truncated]",
        "some output...[truncated 500 chars]",
    ],
)
def test_detect_tool_output_truncated_text_markers(text):
    normalized = normalize_tool_result(text, tool_name="reader.read")
    assert _detect_tool_output_truncated(normalized) is True


async def test_tool_execution_telemetry_minimal_helper_non_string_result(caplog):
    helper = SimpleNamespace(
        plugin_manager=_MinimalPluginManager(return_value={"count": 42}),
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        result = await _call_function_bounded(
            helper,
            "plain_tool",
            {},
            None,
            asyncio.Semaphore(1),
        )

    assert result == {"count": 42}
    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    msg = messages[0]
    assert "function_name=plain_tool" in msg
    assert "plugin_id=None" in msg
    assert "chat_mode=None" in msg
    assert "ok=True" in msg
    assert f"output_chars={len(json.dumps({'count': 42}))}" in msg
    assert "truncated=False" in msg


async def test_tool_execution_telemetry_exception_path(caplog):
    helper = SimpleNamespace(
        plugin_manager=_FakePluginManager(
            raise_exc=RuntimeError("boom"),
            plugin_map={"alpha.fail": "alpha"},
        ),
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        with pytest.raises(RuntimeError, match="boom"):
            await _call_function_bounded(
                helper,
                "alpha.fail",
                "{}",
                None,
                asyncio.Semaphore(1),
            )

    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    msg = messages[0]
    assert "function_name=alpha.fail" in msg
    assert "plugin_id=alpha" in msg
    assert "ok=False" in msg
    assert "output_chars=0" in msg
    assert "truncated=False" in msg


async def test_tool_execution_telemetry_cancelled_error_logs_ok_false(caplog):
    helper = SimpleNamespace(
        plugin_manager=_FakePluginManager(
            raise_exc=asyncio.CancelledError(),
            plugin_map={"alpha.cancel": "alpha"},
        ),
    )

    with caplog.at_level(logging.INFO, logger="bot.openai_tool_handler"):
        with pytest.raises(asyncio.CancelledError):
            await _call_function_bounded(
                helper,
                "alpha.cancel",
                "{}",
                None,
                asyncio.Semaphore(1),
            )

    messages = [r.getMessage() for r in caplog.records if "Tool execution " in r.getMessage()]
    assert len(messages) == 1
    msg = messages[0]
    assert "function_name=alpha.cancel" in msg
    assert "plugin_id=alpha" in msg
    assert "ok=False" in msg
    assert "output_chars=0" in msg
    assert "truncated=False" in msg


def test_resolve_chat_mode_uses_public_registry_method_without_all_modes(tmp_path, monkeypatch):
    modes_file = tmp_path / "chat_modes.yml"
    modes_file.write_text(
        "strict_mode:\n  prompt_start: Mode prompt\n",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(modes_file))

    def _forbid_all_modes():
        raise AssertionError("all_modes() must not be called")

    monkeypatch.setattr(registry, "all_modes", _forbid_all_modes)

    helper = SimpleNamespace(
        conversations={303: [{"role": "system", "content": "Mode prompt"}]},
        chat_modes_registry=registry,
    )
    assert _resolve_chat_mode(helper, 303) == "strict_mode"
    assert registry.get_mode_key_by_system_prompt("Unknown prompt") is None


def test_resolve_tool_plugin_id_handles_resolver_exception():
    class _BrokenPM:
        def get_plugin_name_by_function_name(self, name):
            raise ValueError("broken")

    helper = SimpleNamespace(plugin_manager=_BrokenPM())
    assert _resolve_tool_plugin_id(helper, "demo.op") == "demo"
    assert _resolve_tool_plugin_id(helper, "bare") is None


def test_resolve_chat_mode_handles_broken_helper():
    class _BrokenHelper:
        @property
        def conversations(self):
            raise RuntimeError("boom")

    assert _resolve_chat_mode(_BrokenHelper(), 123) is None
    assert _resolve_chat_mode(SimpleNamespace(), None) is None


# ---------------------------------------------------------------------------
# 2. Summarization trigger telemetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exceeded_tokens", "exceeded_history", "expected_reason"),
    [
        (True, False, "tokens"),
        (False, True, "history_size"),
        (True, True, "both"),
    ],
)
def test_log_summarization_trigger_reasons_and_counts(
    caplog, exceeded_tokens, exceeded_history, expected_reason
):
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "res1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": "{}"}},
        {"role": "function", "name": "f", "content": "res2"},
        {"role": "assistant", "content": "a2"},
    ]

    with caplog.at_level(logging.INFO, logger="bot"):
        _log_summarization_trigger(
            chat_id=42,
            session_id="sess-1",
            path="chat",
            exceeded_max_tokens=exceeded_tokens,
            exceeded_max_history_size=exceeded_history,
            token_count=9500,
            context_window=10000,
            messages=messages,
        )

    records = [r.getMessage() for r in caplog.records if "Summarization triggered " in r.getMessage()]
    assert len(records) == 1
    msg = records[0]
    assert "chat_id=42" in msg
    assert "session_id=sess-1" in msg
    assert "path=chat" in msg
    assert f"reason={expected_reason}" in msg
    assert "token_count=9500" in msg
    assert "context_window=10000" in msg
    assert "total_messages=9" in msg
    # conversational: u1, a1, u2, a2 -> 4 (excludes system, tool, function, assistant tool_calls/function_call)
    assert "conversational_messages=4" in msg
    # tool_messages: assistant(tool_calls), tool, assistant(function_call), function -> 4
    assert "tool_messages=4" in msg


def test_log_summarization_trigger_does_not_double_count_mixed_assistant(caplog):
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {
            "role": "assistant",
            "content": "Checking...",
            "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "res1"},
        {"role": "user", "content": "Function legacy.tool returned: ok"},
        {"role": "assistant", "content": "Done."},
    ]

    with caplog.at_level(logging.INFO, logger="bot"):
        _log_summarization_trigger(
            chat_id=42,
            session_id="sess-2",
            path="chat",
            exceeded_max_tokens=True,
            exceeded_max_history_size=False,
            token_count=5000,
            context_window=8000,
            messages=messages,
        )

    records = [r.getMessage() for r in caplog.records if "Summarization triggered " in r.getMessage()]
    assert len(records) == 1
    msg = records[0]
    # total=6: sys(1) + conversational(u1, mixed assistant "Checking...", "Done." = 3) + tool(tool, legacy user = 2)
    assert "total_messages=6" in msg
    assert "conversational_messages=3" in msg
    assert "tool_messages=2" in msg


# ---------------------------------------------------------------------------
# 3. Tool spec prefix footprint
# ---------------------------------------------------------------------------


def test_tool_specs_footprint_empty():
    assert _tool_specs_footprint(None) == (0, 0, 0)
    assert _tool_specs_footprint([]) == (0, 0, 0)


def test_tool_specs_footprint_non_empty():
    tools = [
        {"type": "function", "function": {"name": "a.one", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "b.two", "parameters": {"type": "object"}}},
    ]
    expected_chars = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":"), default=str))
    count, chars, approx_tokens = _tool_specs_footprint(tools)
    assert count == 2
    assert chars == expected_chars
    assert approx_tokens == expected_chars // 4


async def test_timed_provider_stream_logs_tool_spec_footprint(caplog):
    class _FakeProvider:
        async def stream_response(self, request):
            if False:
                yield None

    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper._provider = _FakeProvider()
    helper.session_logger = None
    helper._resolve_usage_attribution = lambda **kw: (1, "chat")

    tools = [
        {"type": "function", "function": {"name": "demo.ping", "description": "Ping"}},
    ]
    expected_count, expected_chars, expected_tokens = _tool_specs_footprint(tools)

    with caplog.at_level(logging.INFO, logger="bot"):
        events = []
        async for ev in helper._timed_provider_stream(
            kind="main",
            request=object(),
            kwargs={"model": "test-model", "stream": True, "tools": tools},
        ):
            events.append(ev)

    assert events == []
    records = [r.getMessage() for r in caplog.records if "LLM request request_id=" in r.getMessage()]
    assert len(records) == 1
    msg = records[0]
    assert f"tools_count={expected_count}" in msg
    assert f"tools_chars={expected_chars}" in msg
    assert f"tools_approx_tokens={expected_tokens}" in msg
