from __future__ import annotations

import json
import types

import pytest

from bot.telegram_bot import ChatGPTTelegramBot, DEFAULT_CREDITS_API_URL


class _FakeAsyncClient:
    def __init__(self, *, response, calls: list[dict]):
        self._response = response
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, headers=None):
        self._calls.append({"url": url, "headers": headers})
        return self._response


def _make_bot(config: dict) -> ChatGPTTelegramBot:
    bot = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot.config = config
    return bot


@pytest.mark.asyncio
async def test_get_credits_uses_default_url_and_parses_ok(monkeypatch):
    calls: list[dict] = []
    fake_resp = types.SimpleNamespace(
        status_code=200,
        text=json.dumps({"status": "ok", "data": {"credits": "123.45"}}),
    )
    monkeypatch.setattr(
        "bot.telegram_bot.httpx.AsyncClient",
        lambda timeout=None: _FakeAsyncClient(response=fake_resp, calls=calls),
    )

    bot = _make_bot({"api_key": "sk-test"})
    result = await bot.get_credits()

    assert result == 123.45
    assert calls[0]["url"] == DEFAULT_CREDITS_API_URL
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-test"


@pytest.mark.asyncio
async def test_get_credits_uses_custom_url(monkeypatch):
    calls: list[dict] = []
    fake_resp = types.SimpleNamespace(
        status_code=200,
        text=json.dumps({"status": "ok", "data": {"credits": 7.5}}),
    )
    monkeypatch.setattr(
        "bot.telegram_bot.httpx.AsyncClient",
        lambda timeout=None: _FakeAsyncClient(response=fake_resp, calls=calls),
    )

    bot = _make_bot({"api_key": "sk-test", "credits_api_url": "  https://custom.example/v1/balance  "})
    result = await bot.get_credits()

    assert result == 7.5
    assert calls[0]["url"] == "https://custom.example/v1/balance"


@pytest.mark.asyncio
async def test_get_credits_empty_custom_url_falls_back_to_default(monkeypatch):
    calls: list[dict] = []
    fake_resp = types.SimpleNamespace(
        status_code=200,
        text=json.dumps({"status": "ok", "data": {"credits": 10}}),
    )
    monkeypatch.setattr(
        "bot.telegram_bot.httpx.AsyncClient",
        lambda timeout=None: _FakeAsyncClient(response=fake_resp, calls=calls),
    )

    bot = _make_bot({"api_key": "sk-test", "credits_api_url": "   "})
    result = await bot.get_credits()

    assert result == 10.0
    assert calls[0]["url"] == DEFAULT_CREDITS_API_URL


@pytest.mark.asyncio
async def test_get_credits_returns_reason_on_error_status(monkeypatch):
    calls: list[dict] = []
    fake_resp = types.SimpleNamespace(
        status_code=200,
        text=json.dumps({"status": "error", "reason": "invalid key"}),
    )
    monkeypatch.setattr(
        "bot.telegram_bot.httpx.AsyncClient",
        lambda timeout=None: _FakeAsyncClient(response=fake_resp, calls=calls),
    )

    bot = _make_bot({"api_key": "sk-bad"})
    result = await bot.get_credits()

    assert result == "invalid key"


@pytest.mark.asyncio
async def test_get_credits_returns_status_and_body_on_non_200(monkeypatch):
    calls: list[dict] = []
    fake_resp = types.SimpleNamespace(
        status_code=503,
        text="Service Unavailable",
    )
    monkeypatch.setattr(
        "bot.telegram_bot.httpx.AsyncClient",
        lambda timeout=None: _FakeAsyncClient(response=fake_resp, calls=calls),
    )

    bot = _make_bot({"api_key": "sk-test"})
    result = await bot.get_credits()

    assert result == "503: Service Unavailable"
