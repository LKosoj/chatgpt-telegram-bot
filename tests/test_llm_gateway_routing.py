import asyncio
import types

import pytest

from bot.model_constants import LLMGATEWAY_LIGHT_MODEL
from bot.openai_helper import are_functions_available
from bot.plugins.web_research import WebResearchPlugin


class FakeGateway:
    def __init__(self):
        self.calls = []

    async def web_research(self, query, **kwargs):
        self.calls.append(("research", query, kwargs))
        return {"output": "regular", "sources": ["s1"], "usage": {"total_tokens": 1}}

    async def web_deep_research(self, query, **kwargs):
        self.calls.append(("deep_research", query, kwargs))
        return {"output": "deep", "sources": ["s2"], "source_urls": ["u2"], "usage": {"total_tokens": 2}}


class FakeChatClient:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = types.SimpleNamespace(content=self.decision)
        choice = types.SimpleNamespace(message=message)
        return types.SimpleNamespace(choices=[choice])


class FakeHelper:
    def __init__(self, decision):
        self.config = {"light_model": LLMGATEWAY_LIGHT_MODEL}
        self.client = FakeChatClient(decision)
        self.gateway_client = FakeGateway()

    async def chat_completion(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)

    async def _timed_create(self, kind, **kwargs):
        return await self.chat_completion(**kwargs)

    async def _create_chat_response_completion(self, kind, **kwargs):
        return await self._timed_create(kind=kind, **kwargs)


def _assert_user_message_mentions_json(messages):
    """OpenAI Responses API requires the literal word 'json' in the input
    messages when json_object format is requested; the system prompt becomes
    ``instructions`` and is not counted, so it must be in a user message."""
    user_messages = [m for m in messages if m["role"] == "user"]
    assert user_messages, "no user message sent"
    assert any("json" in m["content"].lower() for m in user_messages)


def test_custom_configured_chat_model_can_use_functions():
    assert are_functions_available("gateway/custom-main") is True


@pytest.mark.asyncio
async def test_web_research_uses_light_model_then_regular_research():
    helper = FakeHelper('{"research_type":"research","reason":"narrow"}')
    result = await WebResearchPlugin().execute("research_articles", helper, query="курс доллара сегодня")

    assert helper.client.calls[0]["model"] == LLMGATEWAY_LIGHT_MODEL
    assert helper.gateway_client.calls[0][0] == "research"
    assert result["result"]["output"] == "regular"
    _assert_user_message_mentions_json(helper.client.calls[0]["messages"])


@pytest.mark.asyncio
async def test_web_research_uses_light_model_then_deep_research():
    helper = FakeHelper('{"research_type":"deep_research","reason":"broad"}')
    result = await WebResearchPlugin().execute("research_articles", helper, query="рынок AI агентов")

    assert helper.client.calls[0]["model"] == LLMGATEWAY_LIGHT_MODEL
    assert helper.gateway_client.calls[0][0] == "deep_research"
    assert result["result"]["output"] == "deep"


@pytest.mark.asyncio
async def test_web_research_depth_timeout_falls_back_to_regular_research():
    helper = FakeHelper('{"research_type":"deep_research","reason":"broad"}')
    helper.config["web_research_depth_timeout_seconds"] = 0.01

    async def slow_chat_completion(**kwargs):
        await asyncio.sleep(0.05)
        return await helper.client.chat.completions.create(**kwargs)

    helper.chat_completion = slow_chat_completion
    result = await WebResearchPlugin().execute("research_articles", helper, query="slow topic")

    assert helper.gateway_client.calls[0][0] == "research"
    assert result["result"]["research_type"] == "research"
    assert result["result"]["decision_reason"] == "fallback"
    assert result["result"]["output"] == "regular"


@pytest.mark.asyncio
async def test_web_research_depth_error_falls_back_to_regular_research():
    helper = FakeHelper('{"research_type":"deep_research","reason":"broad"}')

    async def failing_chat_completion(**kwargs):
        raise RuntimeError("gateway unavailable")

    helper.chat_completion = failing_chat_completion
    result = await WebResearchPlugin().execute("research_articles", helper, query="error topic")

    assert helper.gateway_client.calls[0][0] == "research"
    assert result["result"]["research_type"] == "research"
    assert result["result"]["decision_reason"] == "fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_content",
    [
        "",
        None,
        "not json at all",
        "{malformed json}",
        '{"research_type":"ultra_deep","reason":"unknown"}',
        '{"reason":"missing type"}',
    ],
)
async def test_web_research_depth_invalid_json_or_type_falls_back_to_regular_research(bad_content):
    helper = FakeHelper(bad_content)
    result = await WebResearchPlugin().execute("research_articles", helper, query="bad json topic")

    assert helper.gateway_client.calls[0][0] == "research"
    assert result["result"]["research_type"] == "research"
    assert result["result"]["decision_reason"] == "fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_timeout", [0, -5, "bad", float("nan"), float("inf")])
async def test_web_research_depth_invalid_timeout_falls_back_to_default(monkeypatch, bad_timeout):
    helper = FakeHelper('{"research_type":"research","reason":"narrow"}')
    helper.config["web_research_depth_timeout_seconds"] = bad_timeout
    seen_timeouts = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None):
        seen_timeouts.append(timeout)
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr("bot.model_utilities.asyncio.wait_for", spy_wait_for)
    result = await WebResearchPlugin().execute("research_articles", helper, query="timeout fallback")

    assert result["result"]["research_type"] == "research"
    assert seen_timeouts == [10.0]


@pytest.mark.asyncio
async def test_web_research_depth_respects_custom_timeout_config(monkeypatch):
    helper = FakeHelper('{"research_type":"research","reason":"narrow"}')
    helper.config["web_research_depth_timeout_seconds"] = 3.5
    seen_timeouts = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None):
        seen_timeouts.append(timeout)
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr("bot.model_utilities.asyncio.wait_for", spy_wait_for)
    result = await WebResearchPlugin().execute("research_articles", helper, query="timeout check")

    assert result["result"]["research_type"] == "research"
    assert seen_timeouts == [3.5]


@pytest.mark.asyncio
async def test_reply_intent_classifier_uses_light_model():
    pytest.importorskip("tiktoken")
    from bot.openai_helper import OpenAIHelper

    helper = FakeHelper('{"intent":"image_edit"}')

    intent = await OpenAIHelper.classify_reply_intent(helper, "добавь шапочку", "image")

    assert intent == "image_edit"
    assert helper.client.calls[0]["model"] == LLMGATEWAY_LIGHT_MODEL
    assert helper.client.calls[0]["response_format"] == {"type": "json_object"}
    assert helper.client.calls[0]["max_tokens"] == 1000
    _assert_user_message_mentions_json(helper.client.calls[0]["messages"])


@pytest.mark.asyncio
async def test_reply_intent_classifier_rejects_invalid_response():
    pytest.importorskip("tiktoken")
    from bot.openai_helper import OpenAIHelper

    helper = FakeHelper("not-json")

    intent = await OpenAIHelper.classify_reply_intent(helper, "что это значит?", "text")

    assert intent == "unknown"


@pytest.mark.asyncio
async def test_reply_intent_classifier_accepts_plain_label():
    pytest.importorskip("tiktoken")
    from bot.openai_helper import OpenAIHelper

    helper = FakeHelper("image_describe")

    intent = await OpenAIHelper.classify_reply_intent(helper, "что на этой картинке?", "image")

    assert intent == "image_describe"


@pytest.mark.asyncio
async def test_reply_intent_classifier_accepts_image_description_alias():
    pytest.importorskip("tiktoken")
    from bot.openai_helper import OpenAIHelper

    helper = FakeHelper('{"intent":"image_description"}')

    intent = await OpenAIHelper.classify_reply_intent(helper, "что на этой картинке?", "image")

    assert intent == "image_describe"
