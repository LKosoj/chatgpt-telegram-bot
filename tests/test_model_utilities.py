"""Tests for ``ModelUtilities`` (bot/model_utilities.py): the shared thin
layer over ``OpenAIHelper.chat_completion`` used by the cheap one-shot model
calls (``classify_reply_intent``, ``generate_session_name``,
``_summarise_window``).

Exercised against a minimal hand-rolled helper double -- exactly the shape
the class contract promises to support: only ``chat_completion(**kwargs)``
and ``config`` are touched, nothing else on the helper.
"""

from __future__ import annotations

import asyncio
import logging
import types

import pytest

from bot.model_utilities import ModelUtilities


class FakeHelper:
    """Minimal helper double: only ``config`` + ``chat_completion(**kwargs)``."""

    def __init__(self, config: dict, *, response=None, delay: float = 0.0, error: Exception | None = None):
        self.config = config
        self._response = response
        self._delay = delay
        self._error = error
        self.calls: list[dict] = []

    async def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self._response


def _response(content: str, *, total_tokens: int = 7):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
        usage=types.SimpleNamespace(total_tokens=total_tokens),
    )


# --- model selection fallback ------------------------------------------------

@pytest.mark.asyncio
async def test_one_shot_falls_back_light_model_then_model():
    helper = FakeHelper({"light_model": "cheap", "model": "big"}, response=_response("ok"))
    mu = ModelUtilities(helper)

    await mu.one_shot(kind="k", messages=[], timeout_seconds=5)

    assert helper.calls[0]["model"] == "cheap"


@pytest.mark.asyncio
async def test_one_shot_falls_back_to_model_when_light_model_missing():
    helper = FakeHelper({"light_model": "", "model": "big"}, response=_response("ok"))
    mu = ModelUtilities(helper)

    await mu.one_shot(kind="k", messages=[], timeout_seconds=5)

    assert helper.calls[0]["model"] == "big"


@pytest.mark.asyncio
async def test_one_shot_explicit_model_overrides_fallback():
    helper = FakeHelper({"light_model": "cheap", "model": "big"}, response=_response("ok"))
    mu = ModelUtilities(helper)

    await mu.one_shot(kind="k", messages=[], timeout_seconds=5, model="explicit")

    assert helper.calls[0]["model"] == "explicit"


@pytest.mark.asyncio
async def test_summarize_window_uses_three_tier_fallback():
    helper = FakeHelper(
        {"summary_model": "", "light_model": "cheap", "model": "big"},
        response=_response("summary text"),
    )
    mu = ModelUtilities(helper)

    result = await mu.summarize_window(messages=[], timeout_seconds=5)

    assert result == "summary text"
    assert helper.calls[0]["model"] == "cheap"
    assert helper.calls[0]["kind"] == "summary"


@pytest.mark.asyncio
async def test_summary_budget_error_prevents_request():
    helper = FakeHelper({"model": "m"}, response=_response("unused"))
    def reject(*args):
        raise ValueError("too large")
    helper.check_chat_request_budget = reject
    with pytest.raises(ValueError, match="too large"):
        await ModelUtilities(helper).summarize_window(messages=[], timeout_seconds=5)
    assert not helper.calls


# --- timeout / degradation ----------------------------------------------------

@pytest.mark.asyncio
async def test_one_shot_returns_none_on_timeout():
    helper = FakeHelper({"model": "m"}, delay=0.05)
    mu = ModelUtilities(helper)

    result = await mu.one_shot(kind="k", messages=[], timeout_seconds=0.01)

    assert result is None


@pytest.mark.asyncio
async def test_classify_json_returns_none_on_timeout():
    helper = FakeHelper({"model": "m"}, delay=0.05)
    mu = ModelUtilities(helper)

    result = await mu.classify_json(kind="k", messages=[], timeout_seconds=0.01)

    assert result is None


@pytest.mark.asyncio
async def test_generate_title_returns_none_and_zero_tokens_on_timeout():
    helper = FakeHelper({"model": "m"}, delay=0.05)
    mu = ModelUtilities(helper)

    text, tokens = await mu.generate_title(messages=[], timeout_seconds=0.01)

    assert text is None
    assert tokens == 0


@pytest.mark.asyncio
async def test_summarize_window_raises_on_timeout():
    helper = FakeHelper({"model": "m"}, delay=0.05)
    mu = ModelUtilities(helper)

    with pytest.raises(asyncio.TimeoutError):
        await mu.summarize_window(messages=[], timeout_seconds=0.01)


@pytest.mark.asyncio
async def test_summarize_window_raises_on_transport_error():
    helper = FakeHelper({"model": "m"}, error=RuntimeError("boom"))
    mu = ModelUtilities(helper)

    with pytest.raises(RuntimeError):
        await mu.summarize_window(messages=[], timeout_seconds=5)


@pytest.mark.asyncio
async def test_one_shot_returns_none_on_transport_error():
    helper = FakeHelper({"model": "m"}, error=RuntimeError("boom"))
    mu = ModelUtilities(helper)

    result = await mu.one_shot(kind="k", messages=[], timeout_seconds=5)

    assert result is None


# --- successful extraction shapes --------------------------------------------

@pytest.mark.asyncio
async def test_classify_json_returns_raw_content_text():
    helper = FakeHelper({"model": "m"}, response=_response('{"intent": "text_reply"}'))
    mu = ModelUtilities(helper)

    result = await mu.classify_json(kind="reply_intent", messages=[], timeout_seconds=5)

    assert result == '{"intent": "text_reply"}'
    assert helper.calls[0]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_generate_title_returns_text_and_tokens():
    helper = FakeHelper({"model": "m"}, response=_response("My Title", total_tokens=42))
    mu = ModelUtilities(helper)

    text, tokens = await mu.generate_title(messages=[], timeout_seconds=5)

    assert text == "My Title"
    assert tokens == 42


@pytest.mark.asyncio
async def test_generate_title_returns_none_on_empty_content():
    helper = FakeHelper({"model": "m"}, response=_response(""))
    mu = ModelUtilities(helper)

    text, tokens = await mu.generate_title(messages=[], timeout_seconds=5)

    assert text is None
    assert tokens == 0


# --- logging: exactly one log line per error ---------------------------------

@pytest.mark.asyncio
async def test_one_shot_logs_exactly_once_on_timeout(caplog):
    helper = FakeHelper({"model": "m"}, delay=0.05)
    mu = ModelUtilities(helper)

    with caplog.at_level(logging.ERROR, logger="bot.model_utilities"):
        await mu.one_shot(kind="k", messages=[], timeout_seconds=0.01)

    assert len(caplog.records) == 1


@pytest.mark.asyncio
async def test_summarize_window_kind_is_always_summary_regardless_of_caller():
    helper = FakeHelper({"model": "m"}, response=_response("s"))
    mu = ModelUtilities(helper)

    await mu.summarize_window(messages=[], timeout_seconds=5)

    assert helper.calls[0]["kind"] == "summary"


# --- _maybe_apply_auto_chat_mode via ModelUtilities.one_shot -----------------


def _make_auto_mode_helper(*, config: dict, response=None, delay: float = 0.0, modes: dict | None = None):
    from bot.conversation_state import ChatStateRegistry
    from bot.openai_helper import OpenAIHelper

    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper.config = {
        "auto_chat_modes": True,
        "light_model": "cheap",
        "model": "big",
        **config,
    }
    helper._chat_states = ChatStateRegistry()
    state_key = helper._chat_state_key(42)
    helper.conversations[state_key] = [{"role": "system", "content": "original prompt"}]
    helper._calls = []
    helper._persisted = []

    async def fake_build_prompt(query, *, chat_id, user_id):
        return f"choose mode for: {query}"

    async def fake_chat_completion(**kwargs):
        helper._calls.append(kwargs)
        if delay:
            await asyncio.sleep(delay)
        return response

    async def fake_persist(*args, **kwargs):
        helper._persisted.append((args, kwargs))

    helper._build_auto_chat_mode_prompt = fake_build_prompt
    helper.chat_completion = fake_chat_completion
    helper.get_max_tokens = lambda model, pct, chat_id: 200
    helper._persist_conversation_context = fake_persist
    mode_map = modes or {"coder": {"prompt_start": "coder system prompt"}}
    helper.chat_modes_registry = types.SimpleNamespace(
        get_mode_by_key=lambda key: mode_map.get(key)
    )
    return helper, state_key


@pytest.mark.asyncio
async def test_auto_chat_mode_timeout_retains_current_mode_without_raising():
    helper, state_key = _make_auto_mode_helper(
        config={"auto_chat_mode_timeout_seconds": 0.01},
        response=_response("coder", total_tokens=15),
        delay=0.05,
    )

    await helper._maybe_apply_auto_chat_mode(
        42,
        "write python code",
        session_id="s1",
        parse_mode="md",
        temperature=0.7,
        max_tokens_percent=80,
        user_id=1,
    )

    assert helper.conversations[state_key] == [{"role": "system", "content": "original prompt"}]
    assert helper._chat_request_extra_tokens.get(state_key, 0) == 0
    assert helper._persisted == []


@pytest.mark.asyncio
async def test_auto_chat_mode_respects_timeout_and_preserves_extra_tokens(monkeypatch):
    helper, state_key = _make_auto_mode_helper(
        config={"auto_chat_mode_timeout_seconds": 4.25},
        response=_response("coder", total_tokens=33),
    )
    seen_timeouts = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None):
        seen_timeouts.append(timeout)
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr("bot.model_utilities.asyncio.wait_for", spy_wait_for)

    await helper._maybe_apply_auto_chat_mode(
        42,
        "write python code",
        session_id="s1",
        parse_mode="md",
        temperature=0.7,
        max_tokens_percent=80,
        user_id=1,
    )

    assert seen_timeouts == [4.25]
    assert helper._calls[0]["kind"] == "auto_chat_mode"
    assert helper._chat_request_extra_tokens[state_key] == 33
    assert helper.conversations[state_key][0]["mode_key"] == "coder"
    assert helper.conversations[state_key][0]["content"] == "coder system prompt"
    assert len(helper._persisted) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_timeout", [0, -5, "bad", float("nan"), float("inf")])
async def test_auto_chat_mode_invalid_timeout_falls_back_to_default(monkeypatch, bad_timeout):
    helper, _ = _make_auto_mode_helper(
        config={"auto_chat_mode_timeout_seconds": bad_timeout},
        response=_response("coder", total_tokens=11),
    )
    seen_timeouts = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None):
        seen_timeouts.append(timeout)
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr("bot.model_utilities.asyncio.wait_for", spy_wait_for)

    await helper._maybe_apply_auto_chat_mode(
        42,
        "write python code",
        session_id="s1",
        parse_mode="md",
        temperature=0.7,
        max_tokens_percent=80,
        user_id=1,
    )

    assert seen_timeouts == [10.0]
