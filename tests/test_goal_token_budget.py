import asyncio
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


@pytest.mark.asyncio
async def test_goal_budget_counts_subagent_calls_inside_plugin_context():
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    helper._timed_create_via_ai_provider = AsyncMock(return_value=SimpleNamespace(usage=SimpleNamespace(total_tokens=30)))
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 100, "goal_token_usage": usage})
    context = _USAGE_CONTEXT.set((42, "plugin"))
    try:
        await helper.chat_completion(model="test", messages=[], max_tokens=99, usage_source="subagent")
        assert helper._timed_create_via_ai_provider.await_args.kwargs["max_tokens"] == 90
        assert usage["used"] == 30
    finally:
        _USAGE_CONTEXT.reset(context)
        _TURN_STATS.reset(token)


@pytest.mark.asyncio
async def test_goal_budget_reserves_input_of_parallel_calls():
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    release = asyncio.Event()
    limits = []

    async def create(**kwargs):
        limits.append(kwargs["max_tokens"])
        await release.wait()
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=12))

    helper._timed_create_via_ai_provider = create
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 25, "goal_token_usage": usage})
    try:
        calls = [
            asyncio.create_task(helper.chat_completion(model="test", messages=[], usage_source="subagent"))
            for _ in range(3)
        ]
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(*calls, return_exceptions=True)
        assert limits == [15, 5]
        assert isinstance(results[2], GoalTokenBudgetExceeded)
        assert usage == {"used": 24, "reserved": 0}
    finally:
        _TURN_STATS.reset(token)


@pytest.mark.asyncio
async def test_goal_budget_waits_for_parallel_reservation_instead_of_failing():
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    running = 0

    async def create(**kwargs):
        nonlocal running
        running += 1
        assert running == 1
        await asyncio.sleep(0)
        running -= 1
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=2))

    helper._timed_create_via_ai_provider = create
    usage = {}
    token = _TURN_STATS.set({"goal_token_budget": 20, "goal_token_usage": usage})
    try:
        await asyncio.gather(*[
            helper.chat_completion(model="test", messages=[], usage_source="subagent") for _ in range(4)
        ])
        assert usage == {"used": 8, "reserved": 0}
    finally:
        _TURN_STATS.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_goal_budget_releases_reservation_on_failure(error):
    helper = object.__new__(OpenAIHelper)
    helper.count_tokens = lambda messages, model: 10
    usage = {}
    reserved = []

    async def create(**kwargs):
        reserved.append(usage.get("reserved"))
        raise error()

    helper._timed_create_via_ai_provider = create
    token = _TURN_STATS.set({"goal_token_budget": 100, "goal_token_usage": usage})
    try:
        with pytest.raises(error):
            await helper.chat_completion(model="test", messages=[])
        assert reserved == [10]
        assert usage == {"reserved": 0}
    finally:
        _TURN_STATS.reset(token)
