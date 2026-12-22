import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import openai_tool_handler
from bot.config import load_runtime_config
from bot.llm.history_state import SIDE_QUESTION_SYSTEM_PROMPT
from bot.openai_helper import OpenAIHelper
from bot.request_context import RequestContext
from bot.steering import SideExchange, SideExchangeBuffer, SteeringMessage, SteeringQueue
from bot.steering_router import (
    SteeringDecision,
    classify_mid_run_message,
)


def _minimal_env(**overrides: str) -> dict[str, str]:
    base = {
        "TELEGRAM_BOT_TOKEN": "123456:test-token",
        "OPENAI_API_KEY": "sk-test-key",
        "OPENAI_MODEL": "llmgateway/high",
    }
    base.update(overrides)
    return base


def _make_completion_response(content: str | None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_router_helper(content: str | None = None, *, side_effect=None, config: dict | None = None):
    helper = SimpleNamespace(config={"model": "gpt-4o-mini"} if config is None else config)
    if side_effect is not None:
        helper.chat_completion = AsyncMock(side_effect=side_effect)
    else:
        helper.chat_completion = AsyncMock(return_value=_make_completion_response(content))
    return helper


# ---------------------------------------------------------------------------
# 1. SteeringQueue mode + session_id filtering & FIFO
# ---------------------------------------------------------------------------

def test_steering_queue_mode_and_session_filtering_fifo():
    q = SteeringQueue()
    items = [
        SteeringMessage(text="s1-steer-1", raw_text="s1-steer-1", chat_id=10, session_id="s1", mode="steer"),
        SteeringMessage(text="s1-queue-1", raw_text="s1-queue-1", chat_id=10, session_id="s1", mode="queue"),
        SteeringMessage(text="s2-steer-1", raw_text="s2-steer-1", chat_id=10, session_id="s2", mode="steer"),
        SteeringMessage(text="any-steer", raw_text="any-steer", chat_id=10, session_id=None, mode="steer"),
        SteeringMessage(text="s1-steer-2", raw_text="s1-steer-2", chat_id=10, session_id="s1", mode="steer"),
        SteeringMessage(text="any-queue", raw_text="any-queue", chat_id=10, session_id=None, mode="queue"),
        SteeringMessage(text="s1-queue-2", raw_text="s1-queue-2", chat_id=10, session_id="s1", mode="queue"),
        SteeringMessage(text="s2-queue-1", raw_text="s2-queue-1", chat_id=10, session_id="s2", mode="queue"),
    ]
    for idx, item in enumerate(items, start=1):
        assert q.enqueue(10, item) == idx

    assert q.has_pending(10, session_id="s1", mode="steer") is True
    assert q.has_pending(10, session_id="s1", mode="queue") is True
    assert q.has_pending(10, session_id="s1", mode=None) is True
    assert q.has_pending(10, session_id="s2", mode="steer") is True
    assert q.has_pending(10, session_id="s2", mode="queue") is True
    assert q.has_pending(999, mode="steer") is False

    # Drain only s1 + steer (includes session_id=None steer items, FIFO preserved)
    drained_s1_steer = q.drain(10, session_id="s1", mode="steer")
    assert [m.text for m in drained_s1_steer] == ["s1-steer-1", "any-steer", "s1-steer-2"]
    assert q.has_pending(10, session_id="s1", mode="steer") is False
    assert q.has_pending(10, session_id="s1", mode="queue") is True
    assert q.has_pending(10, session_id="s2", mode="steer") is True

    # Drain only s1 + queue (includes session_id=None queue items, FIFO preserved)
    drained_s1_queue = q.drain(10, session_id="s1", mode="queue")
    assert [m.text for m in drained_s1_queue] == ["s1-queue-1", "any-queue", "s1-queue-2"]
    assert q.has_pending(10, session_id="s1", mode="queue") is False
    assert q.has_pending(10, session_id="s1", mode=None) is False
    assert q.has_pending(10, session_id="s2", mode=None) is True

    # Drain remaining with mode=None and session_id=None -> drains both s2 items in FIFO and cleans key
    drained_rest = q.drain(10, mode=None)
    assert [m.text for m in drained_rest] == ["s2-steer-1", "s2-queue-1"]
    assert q.has_pending(10, mode=None) is False
    assert 10 not in q._queues


# ---------------------------------------------------------------------------
# 2. SideExchangeBuffer
# ---------------------------------------------------------------------------

def test_side_exchange_buffer_append_drain_clear_and_cleanup():
    buf = SideExchangeBuffer()
    assert buf.drain(10) == []

    assert buf.append(10, SideExchange(user_text="q1", assistant_text="a1", session_id="s1")) == 1
    assert buf.append(10, SideExchange(user_text="q2", assistant_text="a2", session_id="s2")) == 2
    assert buf.append(10, SideExchange(user_text="q3", assistant_text="a3", session_id=None)) == 3
    assert buf.append(10, SideExchange(user_text="q4", assistant_text="a4", session_id="s1")) == 4

    # Drain for s1 gets s1 + session_id=None items in order; s2 stays buffered
    drained_s1 = buf.drain(10, session_id="s1")
    assert [(x.user_text, x.assistant_text) for x in drained_s1] == [
        ("q1", "a1"),
        ("q3", "a3"),
        ("q4", "a4"),
    ]
    assert 10 in buf._buffers

    # Drain without session_id drains remaining and removes empty key
    drained_all = buf.drain(10)
    assert [(x.user_text, x.assistant_text) for x in drained_all] == [("q2", "a2")]
    assert 10 not in buf._buffers

    # clear() removes key cleanly
    buf.append(20, SideExchange(user_text="qx", assistant_text="ax", session_id="s1"))
    assert 20 in buf._buffers
    buf.clear(20)
    assert 20 not in buf._buffers
    assert buf.drain(20) == []


# ---------------------------------------------------------------------------
# 3. classify_mid_run_message
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_text",
    [
        "стоп",
        "СТОП!",
        "  stop...  ",
        "Cancel?",
        "отмена!",
        "«Хватит!»",
        "не надо.",
        "  ABORT  ",
        "остановись —",
    ],
)
async def test_classify_pure_stop_words_zero_llm_calls(raw_text):
    helper = _make_router_helper('{"action": "steer"}')
    decision = await classify_mid_run_message(helper=helper, user_message=raw_text)

    assert decision == SteeringDecision(action="interrupt", follow_up=False, reason="stop_keyword")
    helper.chat_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_classify_multiword_stop_with_instruction_invokes_llm():
    helper = _make_router_helper(
        '{"action": "interrupt", "follow_up": true, "reason": "switch to Python"}'
    )
    decision = await classify_mid_run_message(
        helper=helper,
        user_message="стоп, лучше сделай на Python",
        current_task_summary="Write a bash script",
        recent_tool_activity="tool_step_active",
    )

    assert decision == SteeringDecision(action="interrupt", follow_up=True, reason="switch to Python")
    helper.chat_completion.assert_awaited_once()
    sent_messages = helper.chat_completion.await_args.kwargs["messages"]
    assert "Current task:\nWrite a bash script" in sent_messages[1]["content"]
    assert "Recent tool activity:\ntool_step_active" in sent_messages[1]["content"]
    assert "стоп, лучше сделай на Python" in sent_messages[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "raw_follow_up", "expected_follow_up"),
    [
        ("side_question", True, False),
        ("steer", True, False),
        ("queue_next", True, False),
        ("interrupt", True, True),
        ("interrupt", False, False),
    ],
)
async def test_classify_all_four_actions_and_follow_up_normalization(action, raw_follow_up, expected_follow_up):
    helper = _make_router_helper(
        f'{{"action": "{action}", "follow_up": {"true" if raw_follow_up else "false"}, "reason": "ok"}}'
    )
    decision = await classify_mid_run_message(helper=helper, user_message="some mid-run message")

    assert decision == SteeringDecision(action=action, follow_up=expected_follow_up, reason="ok")


@pytest.mark.asyncio
async def test_classify_markdown_fenced_json():
    fenced = '```json\n{"action": "queue_next", "follow_up": false, "reason": "after current"}\n```'
    helper = _make_router_helper(fenced)
    decision = await classify_mid_run_message(helper=helper, user_message="а потом обнови README")

    assert decision == SteeringDecision(action="queue_next", follow_up=False, reason="after current")


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_content", ['["steer"]', '"steer"', "123", "null"])
async def test_classify_non_dict_json_rejected_to_steer_fallback(raw_content):
    helper = _make_router_helper(raw_content)
    decision = await classify_mid_run_message(helper=helper, user_message="use JSON")

    assert decision == SteeringDecision(action="steer", follow_up=False, reason="fallback")


@pytest.mark.asyncio
async def test_classify_string_boolean_follow_up_handling():
    helper_false = _make_router_helper('{"action": "interrupt", "follow_up": "false", "reason": "just stop"}')
    d_false = await classify_mid_run_message(helper=helper_false, user_message="stop doing this please")
    assert d_false == SteeringDecision(action="interrupt", follow_up=False, reason="just stop")

    helper_true = _make_router_helper('{"action": "interrupt", "follow_up": "TRUE", "reason": "pivot"}')
    d_true = await classify_mid_run_message(helper=helper_true, user_message="stop and do Y instead")
    assert d_true == SteeringDecision(action="interrupt", follow_up=True, reason="pivot")


@pytest.mark.asyncio
async def test_classify_safe_fallbacks():
    # 1. Timeout
    async def slow_completion(**_kwargs):
        await asyncio.sleep(5)
        return _make_completion_response('{"action": "interrupt"}')

    slow_helper = _make_router_helper(side_effect=slow_completion)
    d_timeout = await classify_mid_run_message(
        helper=slow_helper,
        user_message="change approach",
        timeout_seconds=0.02,
    )
    assert d_timeout == SteeringDecision(action="steer", follow_up=False, reason="fallback")

    # 2. Exception
    err_helper = _make_router_helper(side_effect=RuntimeError("network down"))
    d_err = await classify_mid_run_message(helper=err_helper, user_message="change approach")
    assert d_err == SteeringDecision(action="steer", follow_up=False, reason="fallback")

    # 3. None response
    none_helper = _make_router_helper(side_effect=AsyncMock(return_value=None))
    d_none = await classify_mid_run_message(helper=none_helper, user_message="change approach")
    assert d_none == SteeringDecision(action="steer", follow_up=False, reason="fallback")

    # 4. Invalid JSON
    bad_json_helper = _make_router_helper("not json at all")
    d_bad_json = await classify_mid_run_message(helper=bad_json_helper, user_message="change approach")
    assert d_bad_json == SteeringDecision(action="steer", follow_up=False, reason="fallback")

    # 5. Unknown action
    unknown_helper = _make_router_helper('{"action": "explode", "follow_up": true}')
    d_unknown = await classify_mid_run_message(helper=unknown_helper, user_message="change approach")
    assert d_unknown == SteeringDecision(action="steer", follow_up=False, reason="fallback")

    # 6. enabled=False (0 LLM calls, even for pure stop word)
    disabled_helper = _make_router_helper('{"action": "interrupt"}')
    d_disabled = await classify_mid_run_message(helper=disabled_helper, user_message="стоп", enabled=False)
    assert d_disabled == SteeringDecision(action="steer", follow_up=False, reason="disabled")
    disabled_helper.chat_completion.assert_not_awaited()

    # 7. helper=None
    d_no_helper = await classify_mid_run_message(helper=None, user_message="use python instead")
    assert d_no_helper == SteeringDecision(action="steer", follow_up=False, reason="no_helper")

    # 8. Minimal helper without .config attribute (works normally and falls back cleanly on error)
    minimal_ok = SimpleNamespace(
        chat_completion=AsyncMock(
            return_value=_make_completion_response('{"action": "side_question", "reason": "asking status"}')
        )
    )
    d_min_ok = await classify_mid_run_message(helper=minimal_ok, user_message="how far along are you?")
    assert d_min_ok == SteeringDecision(action="side_question", follow_up=False, reason="asking status")

    minimal_fail = SimpleNamespace(chat_completion=AsyncMock(side_effect=RuntimeError("boom")))
    d_min_fail = await classify_mid_run_message(helper=minimal_fail, user_message="how far along are you?")
    assert d_min_fail == SteeringDecision(action="steer", follow_up=False, reason="fallback")


# ---------------------------------------------------------------------------
# 4. Config parsing via load_runtime_config()
# ---------------------------------------------------------------------------

def test_load_runtime_config_steering_router_defaults_and_overrides():
    default_cfg = load_runtime_config(env=_minimal_env())
    assert default_cfg.openai.steering_router_enabled is True
    assert default_cfg.openai.steering_router_model == ""
    assert default_cfg.openai.steering_router_timeout_seconds == 4.0

    for raw_true in ("1", "yes"):
        cfg = load_runtime_config(env=_minimal_env(STEERING_ROUTER_ENABLED=raw_true))
        assert cfg.openai.steering_router_enabled is True

    for raw_false in ("0", "no"):
        cfg = load_runtime_config(env=_minimal_env(STEERING_ROUTER_ENABLED=raw_false))
        assert cfg.openai.steering_router_enabled is False

    custom_cfg = load_runtime_config(
        env=_minimal_env(
            STEERING_ROUTER_MODEL="gpt-4o-mini",
            STEERING_ROUTER_TIMEOUT_SECONDS="2.5",
        )
    )
    assert custom_cfg.openai.steering_router_model == "gpt-4o-mini"
    assert custom_cfg.openai.steering_router_timeout_seconds == 2.5


# ---------------------------------------------------------------------------
# 5. OpenAIHelper additions
# ---------------------------------------------------------------------------

def _make_bare_openai_helper() -> OpenAIHelper:
    helper = object.__new__(OpenAIHelper)
    helper.config = {"model": "gpt-4o"}
    return helper


@pytest.mark.asyncio
async def test_answer_side_question_readonly_strips_incomplete_tools_and_uses_active_model():
    helper = _make_bare_openai_helper()
    state = helper._get_chat_states().get_or_create(1234)
    state.history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "run migration"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "shell.run", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "shell.check", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "shell.run", "content": "ok"},
    ]
    original_history_copy = [dict(m) for m in state.history]
    helper._chat_request_models = {1234: "claude-sonnet-4"}

    captured = {}

    async def fake_chat_completion(**kwargs):
        captured.update(kwargs)
        return _make_completion_response("  Currently running shell.check.  ")

    helper.chat_completion = AsyncMock(side_effect=fake_chat_completion)

    answer = await helper.answer_side_question(
        1234,
        "what are you doing right now?",
        user_id=42,
        session_id="s1",
    )

    assert answer == "Currently running shell.check."
    # Never mutates state.history
    assert state.history == original_history_copy
    # Active session model resolved from _chat_request_models
    assert captured["model"] == "claude-sonnet-4"
    assert captured["stream"] is False
    assert captured["kind"] == "side_question"
    assert "tools" not in captured
    assert "tool_choice" not in captured
    # Trailing incomplete assistant(tool_calls) + partial tool result stripped from the copy
    assert captured["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "run migration"},
        {"role": "system", "content": SIDE_QUESTION_SYSTEM_PROMPT},
        {"role": "user", "content": "what are you doing right now?"},
    ]


@pytest.mark.asyncio
async def test_answer_side_question_exception_returns_empty_string():
    helper = _make_bare_openai_helper()
    helper.chat_completion = AsyncMock(side_effect=RuntimeError("provider 500"))

    answer = await helper.answer_side_question(1234, "status?", user_id=42, session_id="s1")
    assert answer == ""

    # Blank question returns "" without calling LLM
    helper.chat_completion.reset_mock()
    assert await helper.answer_side_question(1234, "   ") == ""
    helper.chat_completion.assert_not_awaited()


def test_sanitize_incomplete_tool_calls_cases():
    # 1. Zero tool results after assistant(tool_calls)
    h1 = _make_bare_openai_helper()
    s1 = h1._get_chat_states().get_or_create(1)
    s1.history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
        },
    ]
    assert h1.sanitize_incomplete_tool_calls(1) == 1
    assert s1.history == [{"role": "user", "content": "go"}]

    # 2. Partial (1 of 2 tool results)
    h2 = _make_bare_openai_helper()
    s2 = h2._get_chat_states().get_or_create(2)
    s2.history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "t1", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "t2", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "t1", "content": "res1"},
    ]
    assert h2.sanitize_incomplete_tool_calls(2) == 2
    assert s2.history == [{"role": "user", "content": "go"}]

    # 3. Complete tool results -> returns 0, untouched
    h3 = _make_bare_openai_helper()
    s3 = h3._get_chat_states().get_or_create(3)
    complete_history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "t1", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "t2", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "t1", "content": "res1"},
        {"role": "tool", "tool_call_id": "c2", "name": "t2", "content": "res2"},
    ]
    s3.history = list(complete_history)
    assert h3.sanitize_incomplete_tool_calls(3) == 0
    assert s3.history == complete_history

    # 4. Orphan trailing tool messages (no preceding assistant tool_calls)
    h4 = _make_bare_openai_helper()
    s4 = h4._get_chat_states().get_or_create(4)
    s4.history = [
        {"role": "user", "content": "go"},
        {"role": "tool", "tool_call_id": "orphan1", "name": "t1", "content": "res1"},
        {"role": "tool", "tool_call_id": "orphan2", "name": "t2", "content": "res2"},
    ]
    assert h4.sanitize_incomplete_tool_calls(4) == 2
    assert s4.history == [{"role": "user", "content": "go"}]

    # 5. Nested incomplete tool turns (two consecutive incomplete tool tails)
    h5 = _make_bare_openai_helper()
    s5 = h5._get_chat_states().get_or_create(5)
    s5.history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "ok1", "type": "function", "function": {"name": "ok", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "ok1", "name": "ok", "content": "done"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "inc1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "inc2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "inc1", "name": "a", "content": "partial"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "inc3", "type": "function", "function": {"name": "c", "arguments": "{}"}}],
        },
    ]
    assert h5.sanitize_incomplete_tool_calls(5) == 3
    assert len(s5.history) == 3
    assert s5.history[-1]["tool_call_id"] == "ok1"


@pytest.mark.asyncio
async def test_flush_side_exchanges_db_and_in_memory_fallback():
    # 1. With db + record_plugin_exchange: preserves item.session_id when session_id=None, skips half-empty
    helper = _make_bare_openai_helper()
    helper.db = object()
    helper.record_plugin_exchange = AsyncMock()

    helper.append_side_exchange(10, "  why python?  ", "  it's simpler  ", session_id="sess-A")
    helper.append_side_exchange(10, "", "missing user", session_id="sess-A")
    helper.append_side_exchange(10, "missing assistant", "   ", session_id="sess-B")
    helper.append_side_exchange(10, "eta?", "2 min", session_id="sess-B")

    flushed = await helper.flush_side_exchanges(10, session_id=None)
    assert len(flushed) == 4
    assert helper.record_plugin_exchange.await_count == 2
    first_call = helper.record_plugin_exchange.await_args_list[0]
    second_call = helper.record_plugin_exchange.await_args_list[1]
    assert first_call.args == (10, "why python?", "it's simpler")
    assert first_call.kwargs == {"session_id": "sess-A"}
    assert second_call.args == (10, "eta?", "2 min")
    assert second_call.kwargs == {"session_id": "sess-B"}

    # 2. Without db (db is None): falls back to in-memory history and skips half-empty
    helper_mem = _make_bare_openai_helper()
    helper_mem.db = None
    helper_mem.append_side_exchange(20, "q1", "a1", session_id="s1")
    helper_mem.append_side_exchange(20, "q_empty", "   ", session_id="s1")

    flushed_mem = await helper_mem.flush_side_exchanges(20, session_id="s1")
    assert len(flushed_mem) == 2
    assert helper_mem.history_snapshot(20) == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    assert helper_mem._get_chat_states().get_or_create(20).message_seq == 2


def test_mark_tool_batch_start_end_and_active_flag():
    helper = _make_bare_openai_helper()
    assert helper.is_tool_batch_active(1234) is False

    helper.mark_tool_batch_start(1234)
    assert helper.is_tool_batch_active(1234) is True

    # Nested batch counting
    helper.mark_tool_batch_start(1234)
    assert helper.is_tool_batch_active(1234) is True

    helper.mark_tool_batch_end(1234)
    assert helper.is_tool_batch_active(1234) is True

    helper.mark_tool_batch_end(1234)
    assert helper.is_tool_batch_active(1234) is False
    assert 1234 not in helper._get_active_tool_batches()

    # Extra end is a safe no-op
    helper.mark_tool_batch_end(1234)
    assert helper.is_tool_batch_active(1234) is False


def _make_tool_loop_helper_for_batch_flag(call_function_side_effect):
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "model": "gpt-4o",
        "max_tokens": 1000,
        "functions_max_consecutive_calls": 5,
        "bot_language": "en",
    }
    helper._steering_queue = SteeringQueue()
    helper.chat_modes_registry = SimpleNamespace(
        get_mode_by_key=lambda _k: None,
        get_mode_by_system_prompt=lambda _p: None,
    )
    helper.db = SimpleNamespace(
        get_active_session_id=MagicMock(return_value="session-1"),
        get_active_session_id_async=AsyncMock(return_value="session-1"),
        get_conversation_context=MagicMock(return_value=({"messages": []}, "MARKDOWN", 0.7, 80, "session-1")),
        get_conversation_context_async=AsyncMock(return_value=({"messages": []}, "MARKDOWN", 0.7, 80, "session-1")),
    )
    helper._get_current_model = AsyncMock(return_value="gpt-4o")
    helper._uses_structured_tool_history = MagicMock(return_value=True)
    helper._defer_direct_tool_results = MagicMock(return_value=False)

    state = helper._get_chat_states().get_or_create(1234)
    state.history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    state.session_id = "session-1"

    helper._add_assistant_tool_calls_to_history = lambda chat_id, tool_calls: helper._mutable_history(chat_id).append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
            for tc in tool_calls
        ],
    })
    helper._add_function_call_to_history = lambda chat_id, function_name, content, tool_call_id=None, model_to_use=None: helper._mutable_history(chat_id).append({
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": function_name,
        "content": str(content),
    })

    async def _apply_mutators(*, chat_id, user_id=None, session_id=None, request_id=None, persist=False):
        return list(helper._mutable_history(chat_id))

    helper._apply_before_chat_request_mutators = _apply_mutators
    helper.session_logger = SimpleNamespace(record=lambda _event: None)
    helper.plugin_manager = SimpleNamespace(
        filter_allowed_plugins=lambda allowed: allowed,
        is_function_allowed=lambda name, allowed: True,
        get_functions_specs=MagicMock(return_value=[{
            "type": "function",
            "function": {"name": "demo.fetch", "parameters": {"type": "object", "properties": {}}},
        }]),
        call_function=AsyncMock(side_effect=call_function_side_effect),
        get_plugin=MagicMock(return_value=None),
    )
    final_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=None), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    helper.chat_completion = AsyncMock(return_value=final_response)
    return helper


def _initial_tool_response(call_id: str = "call_1"):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id=call_id,
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


@pytest.mark.asyncio
async def test_run_tool_loop_clears_batch_flag_on_cancelled_error(monkeypatch):
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))
    observed_active_during_tool = []

    async def cancelling_tool(name, _helper, args, request_context=None):
        observed_active_during_tool.append(_helper.is_tool_batch_active(1234))
        raise asyncio.CancelledError()

    helper = _make_tool_loop_helper_for_batch_flag(cancelling_tool)
    assert helper.is_tool_batch_active(1234) is False

    with pytest.raises(asyncio.CancelledError):
        await openai_tool_handler.handle_function_call(
            helper,
            1234,
            _initial_tool_response("call_cancel"),
            stream=False,
            times=0,
            tools_used=[],
            allowed_plugins=["All"],
            user_id=42,
            request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
            model_to_use="gpt-4o",
        )

    assert observed_active_during_tool == [True]
    assert helper.is_tool_batch_active(1234) is False


@pytest.mark.asyncio
async def test_run_tool_loop_ignores_background_runs_for_batch_flag(monkeypatch):
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))
    observed_active_during_tool = []

    async def bg_tool(name, _helper, args, request_context=None):
        observed_active_during_tool.append(_helper.is_tool_batch_active(1234))
        return '{"ok": true}'

    helper = _make_tool_loop_helper_for_batch_flag(bg_tool)

    await openai_tool_handler.handle_function_call(
        helper,
        1234,
        _initial_tool_response("call_bg"),
        stream=False,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1", background=True),
        model_to_use="gpt-4o",
    )

    assert observed_active_during_tool == [False]
    assert helper.is_tool_batch_active(1234) is False


# ---------------------------------------------------------------------------
# Decisions path
# ---------------------------------------------------------------------------

def _make_decisions_gateway(choice=None, *, side_effect=None):
    gateway = SimpleNamespace(base_url="http://gateway.test")
    if side_effect is not None:
        gateway.decisions = AsyncMock(side_effect=side_effect)
    else:
        gateway.decisions = AsyncMock(
            return_value={"answers": {"action": {"choice": choice, "confidence": 0.9}}}
        )
    return gateway


@pytest.mark.parametrize(
    "choice, expected_action, expected_follow_up",
    [
        ("side_question", "side_question", False),
        ("side_task", "side_task", False),
        ("steer", "steer", False),
        ("queue_next", "queue_next", False),
        ("interrupt", "interrupt", False),
        ("interrupt_redirect", "interrupt", True),
    ],
)
async def test_decisions_choice_maps_to_steering_decision(choice, expected_action, expected_follow_up):
    helper = _make_router_helper('{"action": "steer"}')
    gateway = _make_decisions_gateway(choice)

    decision = await classify_mid_run_message(
        helper=helper,
        user_message="а почему ты выбрал X?",
        current_task_summary="refactor module",
        gateway_client=gateway,
    )

    assert decision.action == expected_action
    assert decision.follow_up is expected_follow_up
    assert decision.reason == "decisions"
    helper.chat_completion.assert_not_awaited()
    state, questions = gateway.decisions.await_args.args
    assert "refactor module" in state and "а почему ты выбрал X?" in state
    assert set(questions["action"]["criteria"]) == {
        "side_question", "side_task", "steer", "queue_next", "interrupt", "interrupt_redirect",
    }
    assert gateway.decisions.await_args.kwargs["model"] == "llmgateway/decision"


@pytest.mark.parametrize(
    "gateway",
    [
        _make_decisions_gateway(side_effect=RuntimeError("boom")),
        _make_decisions_gateway("unknown_action"),
        SimpleNamespace(base_url=""),
    ],
)
async def test_decisions_unavailable_falls_back_to_llm_router(gateway):
    helper = _make_router_helper('{"action": "queue_next", "follow_up": false, "reason": "r"}')

    decision = await classify_mid_run_message(
        helper=helper,
        user_message="а потом обнови README",
        gateway_client=gateway,
    )

    assert decision.action == "queue_next"
    helper.chat_completion.assert_awaited_once()


async def test_decisions_timeout_falls_back_to_llm_router():
    async def _slow(*_args, **_kwargs):
        await asyncio.sleep(1)

    helper = _make_router_helper('{"action": "steer", "follow_up": false, "reason": "r"}')
    gateway = _make_decisions_gateway(side_effect=_slow)

    decision = await classify_mid_run_message(
        helper=helper,
        user_message="только не трогай тесты",
        gateway_client=gateway,
        timeout_seconds=0.05,
    )

    assert decision.action == "steer"
    helper.chat_completion.assert_awaited_once()


async def test_stop_keyword_skips_decisions():
    gateway = _make_decisions_gateway("steer")

    decision = await classify_mid_run_message(
        helper=_make_router_helper(), user_message="стоп", gateway_client=gateway,
    )

    assert decision.action == "interrupt"
    gateway.decisions.assert_not_awaited()
