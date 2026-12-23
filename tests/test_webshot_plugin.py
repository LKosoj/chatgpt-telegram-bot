"""Tests for WebshotPlugin (httpx async streaming, URL validation, size cap, cleanup)."""

import os
import time
from contextlib import asynccontextmanager

import pytest

import bot.plugins.webshot as webshot


class FakeStreamResponse:
    def __init__(self, status_code=200, headers=None, chunks=None):
        self.status_code = status_code
        self.headers = headers if headers is not None else {"content-type": "image/png"}
        self._chunks = chunks if chunks is not None else [b"fake-png-bytes"]

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class FakeAsyncClient:
    def __init__(self, response, recorder, **client_kwargs):
        self._response = response
        self._recorder = recorder
        self._recorder["client_kwargs"].append(client_kwargs)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        self._recorder["stream_calls"].append({"method": method, "url": url, "kwargs": kwargs})
        yield self._response


def _patch_httpx(monkeypatch, response):
    recorder = {"client_kwargs": [], "stream_calls": []}

    def _factory(**kwargs):
        return FakeAsyncClient(response, recorder, **kwargs)

    monkeypatch.setattr(webshot.httpx, "AsyncClient", _factory)
    return recorder


@pytest.mark.asyncio
async def test_execute_uses_single_async_stream_and_writes_via_to_thread(monkeypatch, tmp_path):
    response = FakeStreamResponse(status_code=200, chunks=[b"part1-", b"part2"])
    recorder = _patch_httpx(monkeypatch, response)
    to_thread_calls = []

    async def fake_to_thread(func, *args, **kwargs):
        to_thread_calls.append(getattr(func, "__name__", repr(func)))
        return func(*args, **kwargs)

    monkeypatch.setattr(webshot.asyncio, "to_thread", fake_to_thread)
    monkeypatch.chdir(tmp_path)

    plugin = webshot.WebshotPlugin()
    result = await plugin.execute("screenshot_website", helper=None, url="https://example.com")

    assert recorder["client_kwargs"] == [{"timeout": 30.0, "follow_redirects": True}]
    assert len(recorder["stream_calls"]) == 1
    assert recorder["stream_calls"][0]["method"] == "GET"
    assert recorder["stream_calls"][0]["url"].endswith("/https://example.com")
    assert to_thread_calls == ["_write_webshot_file"]

    assert result["direct_result"]["kind"] == "photo"
    saved_path = result["direct_result"]["value"]
    assert os.path.isfile(saved_path)
    with open(saved_path, "rb") as f:
        assert f.read() == b"part1-part2"


@pytest.mark.asyncio
async def test_write_failure_does_not_raise(monkeypatch, tmp_path):
    """Regression: a failure writing the file must return error without leaking OSError."""
    response = FakeStreamResponse(status_code=200, chunks=[b"fake-png-bytes"])
    _patch_httpx(monkeypatch, response)
    monkeypatch.chdir(tmp_path)

    def failing_open(*_args, **_kwargs):
        raise PermissionError("cannot write")

    monkeypatch.setattr(webshot, "open", failing_open, raising=False)

    plugin = webshot.WebshotPlugin()
    result = await plugin.execute("screenshot_website", helper=None, url="https://example.com")

    assert "Unable to screenshot website" in result["error"]
    assert "PermissionError" in result["error"]


@pytest.mark.asyncio
async def test_execute_rejects_oversized_response(monkeypatch, tmp_path):
    """A response bigger than MAX_WEBSHOT_BYTES must be refused mid-stream, no file written."""
    response = FakeStreamResponse(status_code=200, chunks=[b"x" * 6, b"y" * 6])
    _patch_httpx(monkeypatch, response)
    monkeypatch.setattr(webshot, "MAX_WEBSHOT_BYTES", 10)
    monkeypatch.chdir(tmp_path)

    plugin = webshot.WebshotPlugin()
    result = await plugin.execute("screenshot_website", helper=None, url="https://example.com")

    assert "Unable to screenshot website" in result["error"]
    assert "larger than 10 bytes" in result["error"]
    assert not (tmp_path / "uploads" / "webshot").exists()


@pytest.mark.asyncio
async def test_execute_rejects_non_image_content_type(monkeypatch, tmp_path):
    response = FakeStreamResponse(status_code=200, headers={"content-type": "text/html; charset=utf-8"})
    _patch_httpx(monkeypatch, response)
    monkeypatch.chdir(tmp_path)

    plugin = webshot.WebshotPlugin()
    result = await plugin.execute("screenshot_website", helper=None, url="https://example.com")

    assert "Unable to screenshot website" in result["error"]
    assert "text/html instead of an image" in result["error"]
    assert not (tmp_path / "uploads" / "webshot").exists()


def test_cleanup_old_webshots_removes_only_expired(tmp_path):
    shot_dir = tmp_path / "uploads" / "webshot"
    shot_dir.mkdir(parents=True)
    old_file = shot_dir / "old.png"
    fresh_file = shot_dir / "fresh.png"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")

    old_mtime = time.time() - 7200
    os.utime(old_file, (old_mtime, old_mtime))

    removed = webshot.cleanup_old_webshots(str(shot_dir), ttl_seconds=3600)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()

    tasks = webshot.WebshotPlugin().get_background_tasks()
    assert len(tasks) == 1
    assert tasks[0].name == "webshot_cleanup"
