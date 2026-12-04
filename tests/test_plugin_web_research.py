from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot.plugins.web_research import WebResearchPlugin


def _make_helper(config=None, research_resp=None, deep_resp=None, research_err=None, deep_err=None):
    gateway_client = SimpleNamespace(
        web_research=AsyncMock(return_value=research_resp or {}, side_effect=research_err),
        web_deep_research=AsyncMock(return_value=deep_resp or {}, side_effect=deep_err),
    )
    return SimpleNamespace(
        config=config if config is not None else {},
        gateway_client=gateway_client,
    )


def _patch_classifier(monkeypatch, return_value):
    classify_mock = AsyncMock(return_value=return_value)
    cls_mock = MagicMock(return_value=SimpleNamespace(classify_json=classify_mock))
    monkeypatch.setattr("bot.plugins.web_research.ModelUtilities", cls_mock)
    return classify_mock


def test_web_research_metadata_and_spec():
    plugin = WebResearchPlugin()
    assert plugin.returns_untrusted_content is True
    assert plugin.get_source_name() == "LLMGateway Web Research"

    specs = plugin.get_spec()
    assert len(specs) == 1
    spec = specs[0]
    assert spec["name"] == "research_articles"
    assert spec["parameters"]["required"] == ["query"]
    assert set(spec["parameters"]["properties"]) >= {"query", "max_results_per_lang", "max_words"}


async def test_web_research_empty_query_returns_error():
    plugin = WebResearchPlugin()
    helper = _make_helper()

    result = await plugin.execute("research_articles", helper, query="   ")

    assert "error" in result
    helper.gateway_client.web_research.assert_not_awaited()
    helper.gateway_client.web_deep_research.assert_not_awaited()


async def test_web_research_regular_mode(monkeypatch):
    plugin = WebResearchPlugin()
    monkeypatch.setattr(plugin, "get_bot_language", lambda: "en")
    _patch_classifier(
        monkeypatch,
        '{"research_type": "research", "reason": "single focused question"}',
    )
    helper = _make_helper(
        research_resp={
            "output": "Summary text",
            "sources": [{"title": "Doc"}],
            "source_urls": ["https://example.com/doc"],
            "usage": {"total_tokens": 120},
        }
    )

    result = await plugin.execute(
        "research_articles",
        helper,
        query="Python GIL",
        max_results_per_lang=7,
    )

    helper.gateway_client.web_research.assert_awaited_once_with(
        "Python GIL",
        max_results_per_lang=7,
        output_language="en",
    )
    helper.gateway_client.web_deep_research.assert_not_awaited()
    assert result == {
        "result": {
            "research_type": "research",
            "decision_reason": "single focused question",
            "output": "Summary text",
            "sources": [{"title": "Doc"}],
            "source_urls": ["https://example.com/doc"],
            "usage": {"total_tokens": 120},
        }
    }


async def test_web_research_auto_selects_deep_research(monkeypatch):
    plugin = WebResearchPlugin()
    monkeypatch.setattr(plugin, "get_bot_language", lambda: "")
    _patch_classifier(
        monkeypatch,
        'Here is my decision:\n```json\n{"research_type": "deep_research", "reason": "broad market comparison"}\n```',
    )
    helper = _make_helper(
        deep_resp={
            "output": "Long report",
            "sources": [],
            "source_urls": ["https://example.com/report"],
            "usage": {"total_tokens": 900},
        }
    )

    result = await plugin.execute(
        "research_articles",
        helper,
        query="Compare cloud providers",
        max_words=4000,
    )

    helper.gateway_client.web_deep_research.assert_awaited_once_with(
        "Compare cloud providers",
        max_words=4000,
        language="ru",
    )
    helper.gateway_client.web_research.assert_not_awaited()
    assert result["result"]["research_type"] == "deep_research"
    assert result["result"]["decision_reason"] == "broad market comparison"
    assert result["result"]["output"] == "Long report"


@pytest.mark.parametrize(
    "raw_classifier_output",
    [
        None,
        "not json at all",
        '{"research_type": "unsupported_mode", "reason": "bad"}',
        '{"other_key": 123}',
    ],
)
async def test_choose_research_depth_falls_back_to_regular(monkeypatch, raw_classifier_output):
    plugin = WebResearchPlugin()
    _patch_classifier(monkeypatch, raw_classifier_output)
    helper = _make_helper()

    decision = await plugin._choose_research_depth(helper, "topic")

    assert decision == {"research_type": "research", "reason": "fallback"}


@pytest.mark.parametrize("bad_timeout", ["invalid", -5, 0, float("nan"), float("inf")])
async def test_choose_research_depth_normalizes_invalid_timeout(monkeypatch, bad_timeout):
    plugin = WebResearchPlugin()
    classify_mock = _patch_classifier(
        monkeypatch,
        '{"research_type": "research", "reason": "ok"}',
    )
    helper = _make_helper(config={"web_research_depth_timeout_seconds": bad_timeout})

    await plugin._choose_research_depth(helper, "topic")

    assert classify_mock.await_args.kwargs["timeout_seconds"] == 10.0


async def test_web_research_gateway_exception(monkeypatch):
    plugin = WebResearchPlugin()
    _patch_classifier(monkeypatch, '{"research_type": "research", "reason": "quick"}')
    helper = _make_helper(research_err=RuntimeError("upstream 502"))

    result = await plugin.execute("research_articles", helper, query="topic")

    assert "error" in result
    assert "upstream 502" in result["error"]
