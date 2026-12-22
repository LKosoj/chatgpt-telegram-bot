import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.context_compaction import encoding_for_model_or_default
from bot.llm.runtime_context import _TURN_STATS, _USAGE_CONTEXT
from bot.openai_helper import OpenAIHelper
from bot.request_context import GoalTokenBudgetExceeded


@pytest.mark.asyncio
async def test_goal_budget_checks_input_tools_and_limits_each_response():
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    helper._timed_create_via_ai_provider = AsyncMock(side_effect=[
        SimpleNamespace(usage=SimpleNamespace(total_tokens=30), text="ok", tool_calls=()),
        SimpleNamespace(usage=SimpleNamespace(total_tokens=20), text="ok", tool_calls=()),
    ])
    tools = [{"type": "function", "function": {"name": "f"}}]
    tools_tokens = len(encoding_for_model_or_default("test").encode(json.dumps(tools, ensure_ascii=False)))
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 80, "goal_token_usage": usage})
    try:
        await helper._create_chat_response_completion(kind="main", model="test", messages=[], tools=tools, max_tokens=100)
        assert helper._timed_create_via_ai_provider.await_args.kwargs["max_tokens"] == 80 - 10 - tools_tokens
        await helper._create_chat_response_completion(kind="chat_completion", model="test", messages=[], tools=tools, max_tokens=100)
        assert helper._timed_create_via_ai_provider.await_args.kwargs["max_tokens"] == 50 - 10 - tools_tokens
        assert usage["used"] == 50
        with pytest.raises(GoalTokenBudgetExceeded):
            await helper._create_chat_response_completion(kind="empty_retry", model="test", messages=[], tools=tools * 10, max_tokens=100)
        assert helper._timed_create_via_ai_provider.await_count == 2
    finally:
        _TURN_STATS.reset(token)


@pytest.mark.asyncio
async def test_goal_budget_estimates_missing_usage_and_excludes_plugin_calls():
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    helper._timed_create_via_ai_provider = AsyncMock(return_value=SimpleNamespace(usage=None, text="hello", tool_calls=()))
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 100, "goal_token_usage": usage})
    try:
        await helper._create_chat_response_completion(kind="main", model="test", messages=[], max_tokens=5)
        assert usage["used"] == 10 + len(encoding_for_model_or_default("test").encode("hello"))
        context = _USAGE_CONTEXT.set((42, "plugin"))
        try:
            await helper._create_chat_response_completion(kind="chat_completion", model="test", messages=[], max_tokens=99)
        finally:
            _USAGE_CONTEXT.reset(context)
        assert usage["used"] == 10 + len(encoding_for_model_or_default("test").encode("hello"))
        assert helper._timed_create_via_ai_provider.await_args.kwargs["max_tokens"] == 99
    finally:
        _TURN_STATS.reset(token)

@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["auto_chat_mode", "summary"])
async def test_goal_budget_includes_preparatory_calls(kind):
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    helper._timed_create_via_ai_provider = AsyncMock(return_value=SimpleNamespace(usage=SimpleNamespace(total_tokens=14)))
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 20, "goal_token_usage": usage})
    try:
        await helper._create_chat_response_completion(kind=kind, model="test", messages=[], max_tokens=50)
        assert helper._timed_create_via_ai_provider.await_args.kwargs["max_tokens"] == 10
        assert usage["used"] == 14
    finally:
        _TURN_STATS.reset(token)
