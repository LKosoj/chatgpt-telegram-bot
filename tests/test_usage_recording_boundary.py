from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
import logging
import sqlite3
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

if importlib.util.find_spec("markdown2") is None:
    _markdown2 = types.ModuleType("markdown2")
    _markdown2.__spec__ = importlib.machinery.ModuleSpec("markdown2", loader=None)
    _markdown2.markdown = lambda text, *args, **kwargs: text
    sys.modules["markdown2"] = _markdown2

from bot.ai_events import AIResponseEnd, AITextDelta, AIUsage
from bot.ai_provider import AIProviderRequest
from bot.llm.runtime_context import _SUPPRESS_AUTO_USAGE_RECORDING, _USAGE_CONTEXT
from bot.openai_helper import OpenAIHelper
from bot.openai_tool_handler import _call_function_bounded
from bot.request_context import RequestContext
from bot.session_logger import clear_trace
from bot.telegram_bot import ChatGPTTelegramBot
from bot.usage_tracker import UsageTracker
from bot.utils import _resolve_chat_token_charge, record_chat_tokens, record_chat_tokens_async


def _make_config(allowed: str = "42") -> dict:
    return {
        "allowed_user_ids": allowed,
        "token_price": 0.002,
        "image_prices": [0.016, 0.018, 0.02],
        "vision_token_price": 0.01,
        "tts_prices": [0.015, 0.030],
        "transcription_price": 0.006,
        "model": "gpt-test",
        "light_model": "gpt-light",
        "max_tokens": 1024,
    }


def _usage_db_rows(tmp_path, query, params=()):
    conn = sqlite3.connect(tmp_path / "usage.sqlite3")
    try:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query, params).fetchall()]
    finally:
        conn.close()


class _FakeProvider:
    provider_name = "fake-provider"

    def __init__(self, *, text="hello", prompt_tokens=10, completion_tokens=5, total_tokens=15, fail=False):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.fail = fail
        self.requests: list[AIProviderRequest] = []

    async def create_response(self, request: AIProviderRequest):
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("provider down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.text, tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.total_tokens,
            ),
        )

    async def stream_response(self, request: AIProviderRequest):
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("provider stream down")
        yield AITextDelta(delta=self.text)
        yield AIResponseEnd(
            finish_reason="stop",
            usage=AIUsage(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.total_tokens,
            ),
        )


def _make_bare_helper(provider: _FakeProvider) -> OpenAIHelper:
    helper = object.__new__(OpenAIHelper)
    helper._provider = provider
    helper.config = _make_config()
    helper.session_logger = MagicMock()
    helper._usage_recorder = None
    helper.get_max_tokens = lambda model, pct, uid: 512
    return helper


# 1. Metadata `source` in bot/utils.py
@pytest.mark.asyncio
async def test_metadata_source_omitted_when_none_and_included_when_set(tmp_path):
    cfg = _make_config()
    _, meta_none = _resolve_chat_token_charge(cfg, "gpt-test", 100, 60, 40)
    assert meta_none == {
        "model": "gpt-test",
        "prompt_tokens": 60,
        "completion_tokens": 40,
        "price_source": "legacy_fallback",
    }
    assert "source" not in meta_none

    _, meta_src = _resolve_chat_token_charge(cfg, "gpt-test", 100, 60, 40, source="hindsight")
    assert meta_src["source"] == "hindsight"

    tracker = UsageTracker(42, "owner", logs_dir=str(tmp_path), token_price=0.002)
    usage = {42: tracker}
    assert record_chat_tokens(usage, cfg, 42, 50, model="gpt-test", prompt_tokens=30, completion_tokens=20) is True
    assert await record_chat_tokens_async(
        usage, cfg, 42, 70, model="gpt-test", prompt_tokens=40, completion_tokens=30, source="cron",
    ) is True

    rows = _usage_db_rows(tmp_path, "SELECT amount, metadata FROM usage_events ORDER BY id ASC")
    assert len(rows) == 2
    first_meta = json.loads(rows[0]["metadata"])
    second_meta = json.loads(rows[1]["metadata"])
    assert "source" not in first_meta
    assert second_meta["source"] == "cron"


# 2. Auto-recording on ask() and chat_completion()
@pytest.mark.asyncio
async def test_auto_recording_on_ask_and_chat_completion():
    provider = _FakeProvider(text="ok", prompt_tokens=12, completion_tokens=8, total_tokens=0)
    helper = _make_bare_helper(provider)
    recorded = []

    async def recorder(user_id, total_tokens, **kwargs):
        recorded.append((user_id, total_tokens, kwargs))

    helper.set_usage_recorder(recorder)

    # chat_completion with explicit usage_user_id and usage_source; total_tokens=0 falls back to 12+8=20
    await helper.chat_completion(
        model="gpt-test",
        messages=[{"role": "user", "content": "hi"}],
        usage_user_id=99,
        usage_source="hindsight",
    )
    assert len(recorded) == 1
    assert recorded[0][0] == 99
    assert recorded[0][1] == 20
    assert recorded[0][2]["source"] == "hindsight"
    assert recorded[0][2]["prompt_tokens"] == 12
    assert recorded[0][2]["completion_tokens"] == 8

    # ask() sets kind='ask' -> inferred source='plugin' and usage_user_id=user_id
    with helper.usage_recording_scope(user_id=None, source=None):
        # Skip history writes by setting chat state scope
        from bot.llm.runtime_context import _CHAT_STATE_SCOPE_KEY
        tok = _CHAT_STATE_SCOPE_KEY.set("scope-1")
        try:
            answer, total = await helper.ask("ping", user_id=55)
        finally:
            _CHAT_STATE_SCOPE_KEY.reset(tok)
    assert answer == "ok"
    assert len(recorded) == 2
    assert recorded[1][0] == 55
    assert recorded[1][1] == 20
    assert recorded[1][2]["source"] == "plugin"
    assert recorded[1][2]["kind"] == "ask"


# 3. Interactive turn suppression (zero double-counting)
@pytest.mark.asyncio
async def test_interactive_turn_suppression_prevents_double_counting():
    provider = _FakeProvider(text="reply", prompt_tokens=20, completion_tokens=10, total_tokens=30)
    helper = _make_bare_helper(provider)
    recorded = []

    async def recorder(user_id, total_tokens, **kwargs):
        recorded.append((user_id, total_tokens, kwargs))

    helper.set_usage_recorder(recorder)

    with helper.suppress_auto_usage_recording():
        await helper.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "hi"}],
            usage_user_id=42,
            usage_source="chat",
        )
        await helper._timed_create(
            kind="main",
            model="gpt-test",
            messages=[{"role": "user", "content": "hi"}],
            usage_user_id=42,
        )

    assert recorded == []
    assert _SUPPRESS_AUTO_USAGE_RECORDING.get() is False


# 4. Nested plugin call inside suppressed turn recorded once
@pytest.mark.asyncio
async def test_nested_plugin_call_inside_suppressed_turn_recorded_once():
    provider = _FakeProvider(text="plugin answer", prompt_tokens=7, completion_tokens=3, total_tokens=10)
    helper = _make_bare_helper(provider)
    recorded = []

    async def recorder(user_id, total_tokens, **kwargs):
        recorded.append((user_id, total_tokens, kwargs))

    helper.set_usage_recorder(recorder)

    async def fake_call_function(name, h, args, request_context=None):
        await h.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "sub-call"}],
        )
        return json.dumps({"ok": True})

    helper.plugin_manager = SimpleNamespace(call_function=fake_call_function)
    req_ctx = RequestContext(chat_id=100, user_id=42, session_id="s1")

    with helper.suppress_auto_usage_recording():
        # Outer interactive call is suppressed
        await helper.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "outer"}],
            usage_user_id=42,
        )
        assert recorded == []

        # Tool call unsuppresses for the plugin scope and records once
        await _call_function_bounded(
            helper,
            "my_plugin.do_work",
            json.dumps({"chat_id": 100}),
            req_ctx,
            asyncio.Semaphore(1),
        )
        assert len(recorded) == 1
        assert recorded[0][0] == 42
        assert recorded[0][1] == 10
        assert recorded[0][2]["source"] == "plugin"

        # After tool call exits, suppression is restored for re-entry
        await helper.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "re-entry"}],
            usage_user_id=42,
        )
        assert len(recorded) == 1


# 5. Autonomous cron run + lazy UsageTracker creation in ChatGPTTelegramBot
@pytest.mark.asyncio
async def test_autonomous_cron_context_and_lazy_usage_tracker(tmp_path, monkeypatch):
    provider = _FakeProvider(text="cron done", prompt_tokens=15, completion_tokens=5, total_tokens=20)
    helper = _make_bare_helper(provider)

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = _make_config(allowed="777")
    bot.usage = {}
    bot.openai = helper

    monkeypatch.setattr(
        "bot.telegram_bot.make_usage_tracker",
        lambda cfg, uid, name: UsageTracker(uid, name, logs_dir=str(tmp_path), token_price=cfg["token_price"]),
    )
    helper.set_usage_recorder(bot._record_background_usage)

    # Simulate _begin_turn with autonomous=True
    state_key, token, turn_id, trace_token, stats_token, usage_ctx_token, slog = helper._begin_turn(
        chat_id=777,
        query="cron job",
        request_id="req-cron",
        session_id="sess-cron",
        user_id=777,
        conversation_state_key=777,
        autonomous=True,
    )
    try:
        assert _USAGE_CONTEXT.get() == (777, "cron")
        await helper.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "run cron"}],
        )
    finally:
        _USAGE_CONTEXT.reset(usage_ctx_token)
        clear_trace(trace_token)
        from bot.llm.runtime_context import _CHAT_STATE_KEY, _TURN_STATS
        _TURN_STATS.reset(stats_token)
        _CHAT_STATE_KEY.reset(token)

    assert 777 in bot.usage
    rows = _usage_db_rows(tmp_path, "SELECT subject_id, event_type, amount, metadata FROM usage_events")
    assert len(rows) == 1
    assert rows[0]["subject_id"] == "777"
    assert rows[0]["event_type"] == "chat_tokens"
    assert rows[0]["amount"] == 20
    assert json.loads(rows[0]["metadata"])["source"] == "cron"

    # Numeric string user_id normalization + vision routing (by source or kind)
    await bot._record_background_usage("888", 33, source="vision", kind="vision")
    assert 888 in bot.usage
    existing_tracker = bot.usage[888]
    await bot._record_background_usage(888, 17, source="plugin", kind="vision")
    assert bot.usage[888] is existing_tracker
    vision_rows = _usage_db_rows(
        tmp_path,
        "SELECT subject_id, event_type, amount FROM usage_events WHERE subject_id = '888' ORDER BY id ASC",
    )
    assert vision_rows == [
        {"subject_id": "888", "event_type": "vision_tokens", "amount": 33},
        {"subject_id": "888", "event_type": "vision_tokens", "amount": 17},
    ]

    # Non-ASCII digit string (e.g. '²' where str.isdigit() is True but int() raises ValueError) must not crash
    await bot._record_background_usage("²", 11, source="plugin")
    assert "²" in bot.usage

    # setdefault preserves an already-present tracker if inserted concurrently before to_thread returns
    preexisting = UsageTracker(999, "preexisting", logs_dir=str(tmp_path), token_price=0.002)
    def orig_make(cfg, uid, name):
        return bot.usage.setdefault(uid, preexisting) and UsageTracker(
            uid, "race", logs_dir=str(tmp_path), token_price=cfg["token_price"]
        )
    monkeypatch.setattr("bot.telegram_bot.make_usage_tracker", orig_make)
    await bot._record_background_usage(999, 25, source="cron")
    assert bot.usage[999] is preexisting


# 6. Recorder exception resilience + stripping usage_user_id/usage_source from provider request
@pytest.mark.asyncio
async def test_recorder_exception_does_not_fail_llm_call_and_usage_kwargs_stripped():
    provider = _FakeProvider(text="safe", prompt_tokens=5, completion_tokens=5, total_tokens=10)
    helper = _make_bare_helper(provider)

    async def broken_recorder(*args, **kwargs):
        raise RuntimeError("usage storage failed")

    helper.set_usage_recorder(broken_recorder)

    response = await helper.chat_completion(
        model="gpt-test",
        messages=[{"role": "user", "content": "hello"}],
        usage_user_id=42,
        usage_source="hindsight",
    )
    assert response.text == "safe"
    assert len(provider.requests) == 1
    assert "usage_user_id" not in provider.requests[0].extra
    assert "usage_source" not in provider.requests[0].extra

    # Direct _ai_provider_request_from_kwargs defense-in-depth
    req = helper._ai_provider_request_from_kwargs({
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "hi"}],
        "usage_user_id": 42,
        "usage_source": "plugin",
        "seed": 7,
    })
    assert "usage_user_id" not in req.extra
    assert "usage_source" not in req.extra
    assert req.extra == {"seed": 7}


# 7. Background LLM log without session_logger event
@pytest.mark.asyncio
async def test_background_llm_telemetry_logs_without_session_logger(caplog):
    provider = _FakeProvider(text="bg", prompt_tokens=11, completion_tokens=9, total_tokens=20)
    helper = _make_bare_helper(provider)

    with caplog.at_level(logging.INFO, logger="bot"):
        await helper.chat_completion(
            model="gpt-test",
            messages=[{"role": "user", "content": "background"}],
            usage_user_id=123,
            usage_source="hindsight",
        )

    assert helper.session_logger.record.call_count == 0
    bg_logs = [r.getMessage() for r in caplog.records if "background=True" in r.getMessage()]
    assert len(bg_logs) == 1
    assert "user_id=123" in bg_logs[0]
    assert "source=hindsight" in bg_logs[0]
    assert "total_tokens=20" in bg_logs[0]
    assert "duration_ms=" in bg_logs[0]

    # Error path when trace is None also logs background=True and does not call session_logger
    failing_provider = _FakeProvider(fail=True)
    failing_helper = _make_bare_helper(failing_provider)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="bot"):
        with pytest.raises(RuntimeError, match="provider stream down"):
            await failing_helper.chat_completion(
                model="gpt-test",
                messages=[{"role": "user", "content": "fail"}],
                usage_user_id=123,
                usage_source="hindsight",
            )
    assert failing_helper.session_logger.record.call_count == 0
    err_logs = [r.getMessage() for r in caplog.records if "background=True" in r.getMessage()]
    assert len(err_logs) == 1
    assert "user_id=123" in err_logs[0]
    assert "source=hindsight" in err_logs[0]

def test_small_media_costs_are_preserved(tmp_path):
    short = UsageTracker(41, "short", logs_dir=str(tmp_path))
    minute = UsageTracker(42, "minute", logs_dir=str(tmp_path))
    for _ in range(6):
        short.add_transcription_seconds(10)
    minute.add_transcription_seconds(60)
    assert short.get_current_cost()["cost_all_time"] == pytest.approx(0.006)
    assert minute.get_current_cost()["cost_all_time"] == pytest.approx(0.006)
    short.add_vision_tokens(10)
    short.add_tts_request(10, "tts-1")
    assert short.get_current_cost()["cost_all_time"] == pytest.approx(0.00625)


@pytest.mark.asyncio
async def test_media_usage_records_user_and_guest(tmp_path, monkeypatch):
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = dict(_make_config(allowed="777"), admin_user_ids="", user_budgets="1", budget_period="monthly", guest_budget=1)
    bot.usage = {}
    monkeypatch.setattr("bot.telegram_bot.make_usage_tracker", lambda cfg, uid, name: UsageTracker(uid, name, logs_dir=str(tmp_path)))
    monkeypatch.setattr("bot.utils.make_usage_tracker", lambda cfg, uid, name: UsageTracker(uid, name, logs_dir=str(tmp_path)))
    await bot._record_background_usage(42, 1, kind="image", model="1024x1024")
    await bot._record_background_usage(42, 10, kind="tts", model="tts-1")
    assert bot.usage[42].get_current_cost()["cost_all_time"] == pytest.approx(0.02015)
    assert bot.usage["guests"].get_current_cost()["cost_all_time"] == pytest.approx(0.02015)

def test_legacy_all_time_media_cost_keeps_six_decimal_places(tmp_path):
    tracker = UsageTracker(43, "legacy", logs_dir=str(tmp_path))
    tracker.usage["usage_history"]["transcription_seconds"] = {"2020-01-01": 10}
    tracker.usage["usage_history"]["vision_tokens"] = {"2020-01-01": 10}
    tracker.usage["usage_history"]["tts_characters"] = {"tts-1": {"2020-01-01": 10}}
    assert tracker.initialize_all_time_cost() == pytest.approx(0.00125)


async def test_background_transcription_is_charged_as_transcription(monkeypatch):
    recorder = AsyncMock(return_value=True)
    monkeypatch.setattr("bot.telegram_bot.record_transcription_seconds_async", recorder)
    monkeypatch.setattr("bot.telegram_bot.get_remaining_budget_for_user_async", AsyncMock())
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config, bot.usage = {}, {}
    bot._ensure_usage_tracker = AsyncMock()

    await bot._record_background_usage(42, 300, kind="transcription", model="llmgateway/whisper")

    recorder.assert_awaited_once_with({}, {}, 42, 300)
