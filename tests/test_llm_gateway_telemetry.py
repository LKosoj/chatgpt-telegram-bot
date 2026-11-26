from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from bot.llm_gateway_client import LLMGatewayClient, LLMGatewayError
from bot.session_logger import clear_trace, set_trace
from bot.session_otel import _safe_attrs


@pytest.mark.asyncio
async def test_gateway_telemetry_sanitizes_endpoint_and_emits_when_traced(caplog):
    slog = MagicMock()
    client = LLMGatewayClient(
        "https://gw.example.com/v1",
        "secret-key",
        max_retries=0,
        session_logger=slog,
    )
    fake_response = httpx.Response(
        200,
        json={"voices": ["alloy"]},
        request=httpx.Request("GET", "https://gw.example.com/v1/audio/voices?api_key=leak&model=tts-1"),
    )
    client._client.get = AsyncMock(return_value=fake_response)

    token = set_trace(user_id=42, session_id="s1", turn_id="t1")
    try:
        with caplog.at_level(logging.INFO, logger="bot.llm_gateway_client"):
            data = await client.get_json("/audio/voices?api_key=leak", params={"model": "tts-1"})
    finally:
        clear_trace(token)
        await client.close()

    assert data == {"voices": ["alloy"]}
    assert slog.record.call_count == 1
    event = slog.record.call_args.args[0]
    assert event["type"] == "gateway_request"
    assert event["method"] == "GET"
    assert event["endpoint"] == "/audio/voices"
    assert "api_key" not in event["endpoint"]
    assert "gw.example.com" not in event["endpoint"]
    assert event["status_code"] == 200
    assert event["attempts"] == 1
    assert isinstance(event["duration_ms"], int)
    assert any("endpoint=/audio/voices" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_gateway_telemetry_skips_session_logger_without_trace_and_handles_errors():
    slog = MagicMock()
    client = LLMGatewayClient(
        "https://gw.example.com/v1",
        "secret-key",
        max_retries=1,
        retry_base_delay=0.0,
    )
    client.set_session_logger(slog)

    # Without active trace: session_logger.record must NOT be called
    ok_response = httpx.Response(200, json={"ok": True})
    client._client.post = AsyncMock(return_value=ok_response)
    await client.post_json("/web/search", {"query": "test"})
    assert slog.record.call_count == 0

    # With active trace and 500 error after retry: emits gateway_error with attempts=2
    err_response = httpx.Response(500, text="internal gateway error")
    client._client.post = AsyncMock(return_value=err_response)
    token = set_trace(user_id=42, session_id="s1", turn_id="t2")
    try:
        with pytest.raises(LLMGatewayError, match="500"):
            await client.post_json("/web/search", {"query": "test"})
    finally:
        clear_trace(token)

    assert slog.record.call_count == 1
    event = slog.record.call_args.args[0]
    assert event["type"] == "gateway_error"
    assert event["method"] == "POST"
    assert event["endpoint"] == "/web/search"
    assert event["status_code"] == 500
    assert event["attempts"] == 2
    assert "internal gateway error" in event["error"]

    # Transport error emits gateway_error with status_code=None
    slog.reset_mock()
    client._client.post = AsyncMock(side_effect=httpx.ConnectTimeout("timed out"))
    token = set_trace(user_id=42, session_id="s1", turn_id="t3")
    try:
        with pytest.raises(LLMGatewayError, match="timed out"):
            await client.post_json("/web/read", {"url": "https://example.com"})
    finally:
        clear_trace(token)

    assert slog.record.call_count == 1
    event = slog.record.call_args.args[0]
    assert event["type"] == "gateway_error"
    assert event["status_code"] is None
    assert event["attempts"] == 2
    assert "timed out" in event["error"]

    # Failing session_logger.record never breaks gateway calls
    slog.record.side_effect = RuntimeError("disk full")
    client._client.post = AsyncMock(return_value=ok_response)
    token = set_trace(user_id=42, session_id="s1", turn_id="t4")
    try:
        res = await client.post_json("/web/search", {"query": "ok"})
    finally:
        clear_trace(token)
        await client.close()
    assert res == {"ok": True}


def test_session_otel_extracts_gateway_attrs():
    req_attrs = _safe_attrs(
        {
            "type": "gateway_request",
            "method": "POST",
            "endpoint": "/web/search",
            "status_code": 200,
            "duration_ms": 145,
            "attempts": 1,
            "secret_payload": "must-not-leak",
        },
        max_chars=200,
    )
    assert req_attrs == {
        "method": "POST",
        "endpoint": "/web/search",
        "status_code": 200,
        "duration_ms": 145,
        "attempts": 1,
    }

    err_attrs = _safe_attrs(
        {
            "type": "gateway_error",
            "method": "GET",
            "endpoint": "/audio/voices",
            "status_code": 502,
            "duration_ms": 310,
            "attempts": 3,
            "error": "Bad Gateway",
            "extra_sensitive": "drop-me",
        },
        max_chars=200,
    )
    assert err_attrs == {
        "method": "GET",
        "endpoint": "/audio/voices",
        "status_code": 502,
        "duration_ms": 310,
        "attempts": 3,
        "error": "Bad Gateway",
    }


def test_gateway_sanitize_endpoint_strips_userinfo_query_and_fragment():
    client = LLMGatewayClient("https://gw.example.com/v1", "secret-key", max_retries=0)
    sanitized = client._sanitize_endpoint("https://user:pass@host/v1/web/search?api_key=secret#frag")
    assert sanitized == "/v1/web/search"
    assert "user" not in sanitized
    assert "pass" not in sanitized
    assert "api_key" not in sanitized
    assert "frag" not in sanitized
