from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.config import load_runtime_config
from bot.openai_tool_handler import (
    DELIVERY_GRACE_ROUNDS,
    TOOL_LOOP_METER_PREFIX,
    ToolLoopState,
    _format_elapsed_seconds,
    _format_tool_loop_meter,
    _request_reentry_completion,
)
from bot.steering import SteeringMessage


def _make_fake_helper(
    *,
    tool_loop_meter_enabled: bool | None = True,
    with_context_window: bool = True,
    with_count_tokens: bool = True,
    steering_items: list[SteeringMessage] | None = None,
):
    captured_calls: list[dict] = []
    config: dict = {
        "functions_max_consecutive_calls": 10,
        "max_tokens": 4096,
    }
    if tool_loop_meter_enabled is not None:
        config["tool_loop_meter_enabled"] = tool_loop_meter_enabled

    conversations = {
        1: [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Do the task"},
            {"role": "assistant", "content": "Working on it"},
        ]
    }

    async def _apply_mutators(*, chat_id, user_id=None, session_id=None, request_id=None, persist=False):
        return [dict(m) for m in conversations[chat_id]]

    async def _chat_completion(**kwargs):
        captured_calls.append(kwargs)
        return SimpleNamespace(choices=[])

    attrs = {
        "config": config,
        "conversations": conversations,
        "db": SimpleNamespace(
            list_user_sessions_async=AsyncMock(return_value=[]),
        ),
        "plugin_manager": SimpleNamespace(
            get_functions_specs=lambda helper, model, allowed: [
                {"type": "function", "function": {"name": "demo.run", "parameters": {}}}
            ]
        ),
        "_apply_before_chat_request_mutators": _apply_mutators,
        "_mutable_history": lambda chat_id: conversations[chat_id],
        "get_max_tokens": lambda model, max_tokens_percent, chat_id: 2048,
        "chat_completion": _chat_completion,
        "get_current_model": AsyncMock(return_value="gpt-test"),
        "captured_calls": captured_calls,
    }
    if with_context_window:
        attrs["_context_window"] = lambda model: 128000
    if with_count_tokens:
        attrs["count_tokens"] = lambda messages, model=None: 1234
    if steering_items is not None:
        items = list(steering_items)

        def _drain(chat_id, session_id=None):
            drained = list(items)
            items.clear()
            return drained

        attrs["drain_steering_messages"] = _drain

    return SimpleNamespace(**attrs)


class TestFormatToolLoopMeter:
    def test_full_output_with_usage_accumulator(self):
        line = _format_tool_loop_meter(
            step=2,
            max_steps=10,
            elapsed_seconds=12.34,
            context_tokens=4500,
            context_window=128000,
            usage_accumulator=[
                {"prompt": 1000, "completion": 250},
                {"prompt": 500, "completion": 100},
                {"prompt": -50, "completion": -10},
                {"prompt": True, "completion": False},
                "ignored",
            ],
            token_accumulator=[9999],
        )
        assert line == (
            f"{TOOL_LOOP_METER_PREFIX} step 2/10 | "
            "context ~4500/128000 tokens | "
            "elapsed 12.3s | "
            "spent 1500+350 tok"
        )

    def test_elapsed_formatting_sub_minute_and_over_minute(self):
        assert _format_elapsed_seconds(-5.0) == "0.0s"
        assert _format_elapsed_seconds(0.0) == "0.0s"
        assert _format_elapsed_seconds(59.94) == "59.9s"
        assert _format_elapsed_seconds(59.96) == "1m00s"
        assert _format_elapsed_seconds(60.0) == "1m00s"
        assert _format_elapsed_seconds(125.7) == "2m05s"

    def test_token_accumulator_fallback(self):
        line = _format_tool_loop_meter(
            step=3,
            max_steps=8,
            elapsed_seconds=65.0,
            context_tokens=900,
            context_window=32000,
            usage_accumulator=None,
            token_accumulator=[400, 250, True, 0, -10],
        )
        assert line == (
            f"{TOOL_LOOP_METER_PREFIX} step 3/8 | "
            "context ~900/32000 tokens | "
            "elapsed 1m05s | "
            "spent 650 tok"
        )

    def test_missing_window_and_missing_tokens(self):
        line_no_window = _format_tool_loop_meter(
            step=2,
            max_steps=10,
            elapsed_seconds=1.5,
            context_tokens=321,
            context_window=None,
        )
        assert line_no_window == (
            f"{TOOL_LOOP_METER_PREFIX} step 2/10 | context ~321 tokens | elapsed 1.5s"
        )

        line_no_tokens = _format_tool_loop_meter(
            step=2,
            max_steps=10,
            elapsed_seconds=1.5,
            context_tokens=None,
            context_window=128000,
        )
        assert line_no_tokens == f"{TOOL_LOOP_METER_PREFIX} step 2/10 | elapsed 1.5s"


class TestRequestReentryMeterGating:
    @pytest.mark.asyncio
    async def test_no_meter_on_first_reentry_times_zero(self):
        helper = _make_fake_helper()
        state = ToolLoopState(chat_id=1, times=0, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        sent = helper.captured_calls[0]["messages"]
        assert not any(
            isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
            for m in sent
        )

    @pytest.mark.asyncio
    async def test_meter_appended_ephemerally_on_times_ge_one(self):
        helper = _make_fake_helper()
        initial_history = [dict(m) for m in helper.conversations[1]]
        state = ToolLoopState(
            chat_id=1,
            times=1,
            model_to_use="gpt-test",
            usage_accumulator=[{"prompt": 300, "completion": 50}],
        )

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=2,
        )

        sent = helper.captured_calls[0]["messages"]
        assert sent[-1]["role"] == "user"
        assert sent[-1]["content"].startswith(f"{TOOL_LOOP_METER_PREFIX} step 2/10 | ")
        assert "context ~1234/128000 tokens" in sent[-1]["content"]
        assert "spent 300+50 tok" in sent[-1]["content"]
        # Ephemeral only: conversation history must remain untouched
        assert helper.conversations[1] == initial_history

    @pytest.mark.asyncio
    async def test_no_meter_when_disabled_in_config(self):
        helper = _make_fake_helper(tool_loop_meter_enabled=False)
        state = ToolLoopState(chat_id=1, times=2, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        sent = helper.captured_calls[0]["messages"]
        assert not any(
            isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
            for m in sent
        )

    @pytest.mark.asyncio
    async def test_lightweight_helper_without_optional_methods_succeeds(self):
        helper = _make_fake_helper(
            tool_loop_meter_enabled=None,
            with_context_window=False,
            with_count_tokens=False,
        )
        state = ToolLoopState(chat_id=1, times=1, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        sent = helper.captured_calls[0]["messages"]
        assert sent[-1]["role"] == "user"
        assert sent[-1]["content"].startswith(f"{TOOL_LOOP_METER_PREFIX} step 2/10 | ")
        assert "elapsed " in sent[-1]["content"]

    @pytest.mark.asyncio
    async def test_no_meter_on_repair_retry(self):
        helper = _make_fake_helper()
        state = ToolLoopState(chat_id=1, times=2, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            ephemeral_messages=[{"role": "user", "content": "Please retry properly."}],
            completed_tool_calls_count=None,
        )

        sent = helper.captured_calls[0]["messages"]
        assert sent[-1]["content"] == "Please retry properly."
        assert not any(
            isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
            for m in sent
        )

    @pytest.mark.asyncio
    async def test_no_meter_when_steering_injected(self):
        helper = _make_fake_helper(
            steering_items=[
                SteeringMessage(
                    text="Actually use JSON output.",
                    raw_text="Actually use JSON output.",
                    chat_id=1,
                    user_id=42,
                    session_id=None,
                )
            ]
        )
        state = ToolLoopState(chat_id=1, times=2, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        sent = helper.captured_calls[0]["messages"]
        assert not any(
            isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
            for m in sent
        )

    @pytest.mark.asyncio
    async def test_no_meter_when_budget_exhausted_tool_choice_none(self):
        helper = _make_fake_helper()
        state = ToolLoopState(chat_id=1, times=10, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        assert helper.captured_calls[0]["tool_choice"] == "none"
        sent = helper.captured_calls[0]["messages"]
        assert not any(
            isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
            for m in sent
        )

    @pytest.mark.asyncio
    async def test_final_delivery_required_reflects_grace_rounds_in_max_steps(self):
        helper = _make_fake_helper()
        state = ToolLoopState(
            chat_id=1,
            times=1,
            model_to_use="gpt-test",
            final_delivery_required=True,
        )

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        expected_max = 10 + DELIVERY_GRACE_ROUNDS
        sent = helper.captured_calls[0]["messages"]
        assert sent[-1]["content"].startswith(f"{TOOL_LOOP_METER_PREFIX} step 2/{expected_max} | ")

    @pytest.mark.asyncio
    async def test_meter_does_not_accumulate_across_consecutive_reentries(self):
        helper = _make_fake_helper()
        initial_history = [dict(m) for m in helper.conversations[1]]
        state = ToolLoopState(chat_id=1, times=1, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )
        state.times += 1
        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        step2_messages = helper.captured_calls[0]["messages"]
        step3_messages = helper.captured_calls[1]["messages"]
        step3_meters = [
            m["content"]
            for m in step3_messages
            if isinstance(m.get("content"), str) and m["content"].startswith(TOOL_LOOP_METER_PREFIX)
        ]
        assert len(step3_meters) == 1
        assert step3_meters[0].startswith(f"{TOOL_LOOP_METER_PREFIX} step 3/10 | ")
        assert step2_messages[-1]["content"].startswith(f"{TOOL_LOOP_METER_PREFIX} step 2/10 | ")
        assert helper.conversations[1] == initial_history

    @pytest.mark.asyncio
    async def test_meter_merges_into_trailing_user_ephemeral_message(self):
        helper = _make_fake_helper()
        initial_history = [dict(m) for m in helper.conversations[1]]
        state = ToolLoopState(chat_id=1, times=1, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            ephemeral_messages=[{"role": "user", "content": "Tool error(s) in last batch: demo.run"}],
            completed_tool_calls_count=1,
        )

        sent = helper.captured_calls[0]["messages"]
        assert sent[-1]["role"] == "user"
        assert sent[-2]["role"] == "assistant"
        assert sent[-1]["content"].startswith("Tool error(s) in last batch: demo.run\n\n")
        assert f"\n\n{TOOL_LOOP_METER_PREFIX} step 2/10 | " in sent[-1]["content"]
        assert helper.conversations[1] == initial_history

    @pytest.mark.asyncio
    async def test_meter_reuses_precomputed_token_count_for_budget_check(self):
        helper = _make_fake_helper()
        budget_calls: list[dict] = []

        def _fake_count(messages, model=None):
            return 1000 if len(messages) > 1 else 25

        def _fake_budget(messages, tools, model, max_tokens, *, token_count=None):
            budget_calls.append({"token_count": token_count, "max_tokens": max_tokens})
            return max_tokens

        helper.count_tokens = _fake_count
        helper.check_chat_request_budget = _fake_budget
        state = ToolLoopState(chat_id=1, times=1, model_to_use="gpt-test")

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        assert len(budget_calls) == 1
        assert budget_calls[0]["token_count"] == 1025

    @pytest.mark.asyncio
    async def test_meter_includes_runtime_limit_from_request_context(self):
        from bot.request_context import RequestContext

        helper = _make_fake_helper(tool_loop_meter_enabled=True)
        state = ToolLoopState(
            chat_id=1,
            times=1,
            model_to_use="gpt-test",
            request_context=RequestContext(
                chat_id=1,
                user_id=7,
                background=True,
                runtime_limit_seconds=300,
            ),
        )

        await _request_reentry_completion(
            helper,
            state,
            completed_tool_calls_count=1,
        )

        sent_messages = helper.captured_calls[0]["messages"]
        meter_msg = sent_messages[-1]["content"]
        assert meter_msg.startswith(TOOL_LOOP_METER_PREFIX)
        assert "/ limit 5m00s (remaining " in meter_msg


class TestToolLoopMeterRuntimeLimit:
    def test_format_with_runtime_limit_shows_limit_and_remaining(self):
        line = _format_tool_loop_meter(
            step=2,
            max_steps=10,
            elapsed_seconds=90.0,
            runtime_limit_seconds=300.0,
        )
        assert line == (
            f"{TOOL_LOOP_METER_PREFIX} step 2/10 | "
            "elapsed 1m30s / limit 5m00s (remaining 3m30s)"
        )

    def test_format_clamps_remaining_at_zero(self):
        line = _format_tool_loop_meter(
            step=5,
            max_steps=10,
            elapsed_seconds=350.0,
            runtime_limit_seconds=300.0,
        )
        assert "elapsed 5m50s / limit 5m00s (remaining 0.0s)" in line


class TestToolLoopMeterConfig:
    def test_default_enabled_and_false_override(self):
        base_env = {
            "TELEGRAM_BOT_TOKEN": "123456:test-token",
            "OPENAI_API_KEY": "sk-test-key",
            "OPENAI_MODEL": "llmgateway/high",
        }
        default_cfg = load_runtime_config(
            env=base_env,
            are_functions_available_fn=lambda model: True,
            default_max_tokens_fn=lambda model: 4096,
        )
        assert default_cfg.openai.tool_loop_meter_enabled is True
        default_openai_dict, _ = default_cfg.to_dicts()
        assert default_openai_dict["tool_loop_meter_enabled"] is True

        disabled_cfg = load_runtime_config(
            env={**base_env, "TOOL_LOOP_METER_ENABLED": "false"},
            are_functions_available_fn=lambda model: True,
            default_max_tokens_fn=lambda model: 4096,
        )
        assert disabled_cfg.openai.tool_loop_meter_enabled is False
        disabled_openai_dict, _ = disabled_cfg.to_dicts()
        assert disabled_openai_dict["tool_loop_meter_enabled"] is False

@pytest.mark.asyncio
async def test_goal_budget_exception_propagates_through_reentry():
    from bot.request_context import GoalTokenBudgetExceeded
    helper = _make_fake_helper()
    async def exhausted(**kwargs):
        raise GoalTokenBudgetExceeded("exhausted")
    helper.chat_completion = exhausted
    state = ToolLoopState(chat_id=1, times=0, model_to_use="gpt-test")
    with pytest.raises(GoalTokenBudgetExceeded):
        await _request_reentry_completion(helper, state, completed_tool_calls_count=1)
