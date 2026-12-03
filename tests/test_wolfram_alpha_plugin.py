import asyncio
from types import SimpleNamespace

import pytest

import bot.plugins.wolfram_alpha as wolfram_module
from bot.plugins.wolfram_alpha import WolframAlphaPlugin


class _FakeResult:
    def __init__(self, pods, results):
        self.pods = iter(pods)
        self.results = iter(results)


class _FakeClient:
    def __init__(self, app_id):
        self.app_id = app_id
        self.queries = []
        self.behavior = None

    def query(self, q):
        self.queries.append(q)
        if callable(self.behavior):
            return self.behavior(q)
        return _FakeResult(
            pods=[SimpleNamespace(text="2 + 2")],
            results=[SimpleNamespace(text="4")],
        )


def test_wolfram_soft_init_without_key(monkeypatch):
    monkeypatch.delenv("WOLFRAM_APP_ID", raising=False)
    plugin = WolframAlphaPlugin()

    assert plugin.returns_untrusted_content is True
    assert plugin.DEFAULT_TIMEOUT == 15.0
    assert plugin.app_id is None
    assert plugin._client is None
    assert plugin.get_spec() == []


@pytest.mark.asyncio
async def test_wolfram_execute_without_key_returns_error(monkeypatch):
    monkeypatch.delenv("WOLFRAM_APP_ID", raising=False)
    plugin = WolframAlphaPlugin()

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="2+2")
    assert "error" in result


@pytest.mark.asyncio
async def test_wolfram_execute_unknown_function(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    result = await plugin.execute("other_func", helper=None, query="2+2")
    assert "error" in result
    assert "Unknown function" in result["error"]


@pytest.mark.asyncio
async def test_wolfram_execute_empty_query_returns_error(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="   ")
    assert "error" in result


@pytest.mark.asyncio
async def test_wolfram_execute_success(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    assert len(plugin.get_spec()) == 1
    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="2+2")

    assert result == {"assumption": "2 + 2", "answer": "4"}
    assert plugin._client.queries == ["2+2"]


@pytest.mark.asyncio
async def test_wolfram_execute_timeout_returns_error(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    async def _raise_timeout(coro, timeout):
        coro.close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr(wolfram_module.asyncio, "wait_for", _raise_timeout)

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="integrate x^2")
    assert "error" in result
    assert "timed out" in result["error"]


@pytest.mark.asyncio
async def test_wolfram_execute_stop_iteration_returns_error(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()
    plugin._client.behavior = lambda _q: _FakeResult(pods=[], results=[])

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="nonsense")
    assert "error" in result


@pytest.mark.asyncio
async def test_wolfram_execute_generic_exception_returns_error(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    def _boom(_q):
        raise RuntimeError("network down")

    plugin._client.behavior = _boom

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="2+2")
    assert "error" in result
    assert "network down" in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_answer", [None, ""])
async def test_wolfram_execute_empty_answer_returns_fallback_message(monkeypatch, empty_answer):
    monkeypatch.setenv("WOLFRAM_APP_ID", "test-app-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()
    plugin._client.behavior = lambda _q: _FakeResult(
        pods=[SimpleNamespace(text="input")],
        results=[SimpleNamespace(text=empty_answer)],
    )

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="something")
    assert result == {"answer": "No good Wolfram Alpha Result was found"}


@pytest.mark.asyncio
async def test_wolfram_execute_redacts_app_id_on_exception(monkeypatch):
    monkeypatch.setenv("WOLFRAM_APP_ID", "secret-wolfram-id")
    monkeypatch.setattr(wolfram_module.wolframalpha, "Client", _FakeClient)
    plugin = WolframAlphaPlugin()

    def _boom(_q):
        raise RuntimeError("Request failed for appid=secret-wolfram-id")

    plugin._client.behavior = _boom

    result = await plugin.execute("answer_with_wolfram_alpha", helper=None, query="2+2")
    assert "error" in result
    assert "secret-wolfram-id" not in result["error"]
    assert "[REDACTED]" in result["error"]
