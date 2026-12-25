import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot.plugins import web_research as web_research_module
from bot.plugins.web_research import WebResearchPlugin
from bot.request_context import RequestContext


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


def _make_bot():
    message = SimpleNamespace(edit_text=AsyncMock())
    return SimpleNamespace(send_message=AsyncMock(return_value=message)), message


async def _run_research(monkeypatch, helper, research_type="research", language="ru", **context):
    plugin = WebResearchPlugin()
    monkeypatch.setattr(plugin, "get_bot_language", lambda: language)
    _patch_classifier(monkeypatch, f'{{"research_type": "{research_type}", "reason": "r"}}')
    request_context = RequestContext(chat_id=10, user_id=20, message_id=30, **context)
    return await plugin.execute(
        "research_articles", helper, query="topic", chat_id=10, request_context=request_context,
    )


def _texts(message):
    return [call.args[0] for call in message.edit_text.await_args_list]


@pytest.mark.parametrize("research_type, slow", [("research", False), ("deep_research", True)])
async def test_progress_message_is_sent_as_reply(monkeypatch, research_type, slow):
    helper = _make_helper()
    helper.bot, message = _make_bot()

    result = await _run_research(monkeypatch, helper, research_type)

    assert "result" in result
    helper.bot.send_message.assert_awaited_once()
    kwargs = helper.bot.send_message.await_args.kwargs
    assert kwargs["chat_id"] == 10
    assert kwargs["reply_to_message_id"] == 30
    assert "00:00" in kwargs["text"]
    assert ("20–30 минут" in kwargs["text"]) is slow
    assert len(_texts(message)) == 1
    assert "завершено" in _texts(message)[0]


async def test_progress_time_grows_every_interval(monkeypatch):
    assert web_research_module.PROGRESS_INTERVAL_SECONDS == 30.0
    monkeypatch.setattr(web_research_module, "PROGRESS_INTERVAL_SECONDS", 0.01)
    clock = [1000.0]
    monkeypatch.setattr(web_research_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    helper = _make_helper()
    helper.bot, message = _make_bot()
    edited_twice = asyncio.Event()

    async def send_message(**kwargs):
        clock[0] += 30
        return message

    async def edit_text(text):
        clock[0] += 30
        if message.edit_text.await_count >= 2:
            edited_twice.set()

    helper.bot.send_message.side_effect = send_message
    message.edit_text.side_effect = edit_text

    async def research(*args, **kwargs):
        await asyncio.wait_for(edited_twice.wait(), 5)
        return {"output": "ok"}

    helper.gateway_client.web_research.side_effect = research

    await _run_research(monkeypatch, helper)

    first, second = _texts(message)[:2]
    assert "00:30" in first
    assert "01:00" in second
    count = message.edit_text.await_count
    await asyncio.sleep(0.05)
    assert message.edit_text.await_count == count


async def test_progress_reports_failure_and_tells_model_nothing_partial(monkeypatch, caplog):
    helper = _make_helper(research_err=RuntimeError("503 job_timeout"))
    helper.bot, message = _make_bot()

    with caplog.at_level(logging.INFO, logger="bot.plugins.web_research"):
        result = await _run_research(monkeypatch, helper)

    assert "503 job_timeout" in result["error"]
    assert "00:00" in result["error"]
    assert "Готовую часть шлюз не отдаёт" in result["error"]
    assert "заново" in result["error"]
    assert "не удалось" in _texts(message)[-1]
    assert "outcome=failed" in caplog.text


async def test_cancel_updates_progress_logs_and_propagates(monkeypatch, caplog):
    helper = _make_helper(research_err=asyncio.CancelledError())
    helper.bot, message = _make_bot()

    with caplog.at_level(logging.INFO, logger="bot.plugins.web_research"):
        with pytest.raises(asyncio.CancelledError):
            await _run_research(monkeypatch, helper)

    assert "прервано" in _texts(message)[-1]
    assert "outcome=cancelled" in caplog.text


async def test_autonomous_run_sends_no_progress(monkeypatch):
    helper = _make_helper(research_resp={"output": "ok"})
    helper.bot, _ = _make_bot()

    result = await _run_research(monkeypatch, helper, autonomous=True)

    assert result["result"]["output"] == "ok"
    helper.bot.send_message.assert_not_awaited()


async def test_progress_send_and_edit_failures_keep_result(monkeypatch, caplog):
    helper = _make_helper(research_resp={"output": "ok"})
    helper.bot, message = _make_bot()
    message.edit_text.side_effect = RuntimeError("edit failed")

    result = await _run_research(monkeypatch, helper)
    assert result["result"]["output"] == "ok"

    helper.bot.send_message.side_effect = RuntimeError("send failed")
    result = await _run_research(monkeypatch, helper)
    assert result["result"]["output"] == "ok"
    assert "edit failed" in caplog.text
    assert "send failed" in caplog.text
