import io
import logging
import os
import time
import types
import stat
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from bot import llm_gateway_client as llm_gateway_client_module
from bot.llm_gateway_client import (
    DEFAULT_ENDPOINT_TIMEOUTS,
    DEFAULT_RETRY_AFTER_MAX_DELAY,
    DEFAULT_TITLE_HEADER,
    LLMGatewayClient,
    LLMGatewayError,
    cleanup_temp_images,
    extract_image_result,
)
from bot.plugins.stable_diffusion import StableDiffusionPlugin


class FakeResponse:
    status_code = 200
    text = '{"data":[{"url":"https://example.com/edited.png"}]}'

    def json(self):
        return {"data": [{"url": "https://example.com/edited.png"}]}


class FakeVoiceResponse:
    status_code = 200
    text = '[{"voice":"kseniya","gender":"female","language":"ru"}]'

    def json(self):
        return [{"voice": "kseniya", "gender": "female", "language": "ru"}]


class FakeAsyncClient:
    def __init__(self):
        self.calls = []

    async def post(self, *args, **kwargs):
        self.calls.append(types.SimpleNamespace(args=args, kwargs=kwargs))
        return FakeResponse()

    async def get(self, *args, **kwargs):
        self.calls.append(types.SimpleNamespace(args=args, kwargs=kwargs))
        return FakeVoiceResponse()


class FakeErrorResponse:
    status_code = 502
    text = "gateway-error-" + ("x" * 700)

    def json(self):
        return {}


class FakeErrorAsyncClient:
    async def post(self, *args, **kwargs):
        return FakeErrorResponse()

    async def get(self, *args, **kwargs):
        return FakeErrorResponse()


class FakeNetworkErrorAsyncClient:
    async def post(self, *args, **kwargs):
        raise httpx.ConnectError("connection refused")

    async def get(self, *args, **kwargs):
        raise httpx.ConnectError("connection refused")


@pytest.mark.asyncio
async def test_image_edit_file_uses_multipart_payload():
    http_client = FakeAsyncClient()
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")
    client._client = http_client

    result = await client.image_edit_file(
        "add a hat",
        b"image-bytes",
        model="llmgateway/ai-klein-generation",
    )

    assert result["data"][0]["url"] == "https://example.com/edited.png"
    call = http_client.calls[0]
    assert call.args[0] == "https://gateway.example/v1/images/edits"
    assert call.kwargs["headers"] == {
        "Authorization": "Bearer test-key",
        "X-Title": "tgBot",
    }
    assert call.kwargs["data"] == {
        "model": "llmgateway/ai-klein-generation",
        "prompt": "add a hat",
    }
    assert call.kwargs["files"] == [("image", ("source.png", b"image-bytes", "image/png"))]


def test_extract_image_result_keeps_http_url():
    value, result_format = extract_image_result({"data": [{"url": "https://example.com/image.png"}]})

    assert value == "https://example.com/image.png"
    assert result_format == "url"


def test_extract_image_result_writes_data_image_url_to_private_path():
    value, result_format = extract_image_result({"data": [{"url": "data:image/jpeg;base64,aGVsbG8="}]})
    path = Path(value)

    try:
        assert result_format == "path"
        assert path.suffix == ".jpg"
        assert path.read_bytes() == b"hello"
        assert path.parent.name.startswith("llmgateway_images_")
        assert path.parent.name != "llmgateway_images"
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    finally:
        path.unlink(missing_ok=True)


def test_extract_image_result_recreates_missing_private_output_dir():
    previous_output_dir = llm_gateway_client_module._IMAGE_OUTPUT_DIR
    first_path = None
    second_path = None
    llm_gateway_client_module._IMAGE_OUTPUT_DIR = None

    try:
        first_value, first_format = extract_image_result({"data": [{"url": "data:image/png;base64,aGVsbG8="}]})
        first_path = Path(first_value)
        first_dir = first_path.parent
        assert first_format == "path"
        first_path.unlink()
        first_dir.rmdir()

        second_value, second_format = extract_image_result({"data": [{"url": "data:image/png;base64,d29ybGQ="}]})
        second_path = Path(second_value)

        assert second_format == "path"
        assert second_path.parent != first_dir
        assert second_path.parent.is_dir()
        assert second_path.read_bytes() == b"world"
        assert stat.S_IMODE(second_path.parent.stat().st_mode) == 0o700
    finally:
        if first_path is not None:
            first_path.unlink(missing_ok=True)
        if second_path is not None:
            second_path.unlink(missing_ok=True)
        current_output_dir = llm_gateway_client_module._IMAGE_OUTPUT_DIR
        if current_output_dir is not None and current_output_dir != previous_output_dir:
            try:
                current_output_dir.rmdir()
            except OSError:
                pass
        llm_gateway_client_module._IMAGE_OUTPUT_DIR = previous_output_dir


def test_image_edit_requires_model():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")

    with pytest.raises(TypeError):
        client.image_edit("add a hat", ["https://example.com/source.png"])


def test_image_edit_file_requires_model():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")

    with pytest.raises(TypeError):
        client.image_edit_file("add a hat", b"image-bytes")


@pytest.mark.asyncio
async def test_image_edit_file_accepts_configured_model():
    http_client = FakeAsyncClient()
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")
    client._client = http_client

    await client.image_edit_file(
        "add a hat",
        b"image-bytes",
        model="llmgateway/ai-klein-generation",
    )

    call = http_client.calls[0]
    assert call.kwargs["data"]["model"] == "llmgateway/ai-klein-generation"


@pytest.mark.asyncio
async def test_image_edit_accepts_configured_model():
    http_client = FakeAsyncClient()
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")
    client._client = http_client

    await client.image_edit(
        "add a hat",
        ["https://example.com/source.png"],
        model="llmgateway/ai-klein-generation",
    )

    call = http_client.calls[0]
    assert call.kwargs["json"]["model"] == "llmgateway/ai-klein-generation"


@pytest.mark.asyncio
async def test_stable_diffusion_edit_uses_configured_image_model():
    class FakeGateway:
        def __init__(self):
            self.calls = []

        async def image_edit(self, prompt, images, **kwargs):
            self.calls.append((prompt, images, kwargs))
            return {"data": [{"url": "https://example.com/edited.png"}]}

    helper = types.SimpleNamespace(
        config={"image_model": "llmgateway/ai-klein-generation"},
        gateway_client=FakeGateway(),
    )
    plugin = StableDiffusionPlugin()

    result = await plugin._edit_image(helper, "add a hat", "https://example.com/source.png")

    assert result == ("https://example.com/edited.png", "url")
    [(prompt, images, kwargs)] = helper.gateway_client.calls
    assert prompt == "add a hat"
    assert images == ["https://example.com/source.png"]
    assert kwargs["model"] == "llmgateway/ai-klein-generation"


@pytest.mark.asyncio
async def test_post_json_error_caps_response_text():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=0)
    client._client = FakeErrorAsyncClient()

    with pytest.raises(LLMGatewayError) as exc_info:
        await client.post_json("/bad", {})

    message = str(exc_info.value)
    assert "gateway-error-" in message
    assert "[truncated]" in message
    assert len(message) < len(FakeErrorResponse.text)


@pytest.mark.asyncio
async def test_audio_voices_uses_get_with_model_query():
    http_client = FakeAsyncClient()
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")
    client._client = http_client

    result = await client.audio_voices("llmgateway/silero-tts")

    assert result[0]["voice"] == "kseniya"
    call = http_client.calls[0]
    assert call.args[0] == "https://gateway.example/v1/audio/voices"
    assert call.kwargs["headers"] == {
        "Authorization": "Bearer test-key",
        "X-Title": "tgBot",
    }
    assert call.kwargs["params"] == {"model": "llmgateway/silero-tts"}
    assert call.kwargs["timeout"] == 30.0


@pytest.mark.asyncio
async def test_post_multipart_error_caps_response_text():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=0)
    client._client = FakeErrorAsyncClient()

    with pytest.raises(LLMGatewayError) as exc_info:
        await client.post_multipart("/bad", data={}, files=[])

    assert "[truncated]" in str(exc_info.value)


@pytest.mark.asyncio
async def test_get_json_error_caps_response_text():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=0)
    client._client = FakeErrorAsyncClient()

    with pytest.raises(LLMGatewayError) as exc_info:
        await client.get_json("/bad")

    assert "[truncated]" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name,args,kwargs", [
    ("post_json", ("/bad", {}), {}),
    ("get_json", ("/bad",), {}),
    ("post_multipart", ("/bad",), {"data": {}, "files": []}),
])
async def test_httpx_errors_are_wrapped(method_name, args, kwargs):
    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=0)
    client._client = FakeNetworkErrorAsyncClient()

    with pytest.raises(LLMGatewayError) as exc_info:
        await getattr(client, method_name)(*args, **kwargs)

    assert "connection refused" in str(exc_info.value)


def test_proxy_normalization_and_forwarding(monkeypatch):
    created = []

    class RecordingAsyncClient:
        def __init__(self, *, timeout=None, proxy=None):
            created.append((timeout, proxy))

    monkeypatch.setattr(llm_gateway_client_module.httpx, "AsyncClient", RecordingAsyncClient)

    client_with_proxy = LLMGatewayClient(
        "https://gateway.example/v1",
        "test-key",
        proxy="  http://proxy.internal:8080  ",
    )
    client_blank_proxy = LLMGatewayClient(
        "https://gateway.example/v1",
        "test-key",
        proxy="   ",
    )

    assert client_with_proxy.proxy == "http://proxy.internal:8080"
    assert client_blank_proxy.proxy is None
    assert created == [
        (DEFAULT_ENDPOINT_TIMEOUTS["default"], "http://proxy.internal:8080"),
        (DEFAULT_ENDPOINT_TIMEOUTS["default"], None),
    ]


@pytest.mark.asyncio
async def test_timeout_precedence_env_and_validation(monkeypatch, caplog):
    monkeypatch.setenv("LLMGATEWAY_TIMEOUT_DEFAULT", "150")
    monkeypatch.setenv("LLMGATEWAY_TIMEOUT_WEB_SEARCH", "45.5")
    monkeypatch.setenv("LLMGATEWAY_TIMEOUT_AUDIO_VOICES", "not-a-number")
    monkeypatch.setenv("LLMGATEWAY_TIMEOUT_WEB_READ", "-10")

    with caplog.at_level(logging.WARNING, logger="bot.llm_gateway_client"):
        client = LLMGatewayClient(
            "https://gateway.example/v1",
            "test-key",
            timeout=200.0,
            timeouts={"web_search": 12.5, "default": 250.0},
        )
    assert "LLMGATEWAY_TIMEOUT_AUDIO_VOICES" in caplog.text
    assert "LLMGATEWAY_TIMEOUT_WEB_READ" in caplog.text

    http_client = FakeAsyncClient()
    client._client = http_client

    assert client.timeouts["default"] == 250.0
    assert client.timeouts["web_search"] == 12.5
    assert client.timeouts["audio_voices"] == DEFAULT_ENDPOINT_TIMEOUTS["audio_voices"]
    assert client.timeouts["web_read"] == DEFAULT_ENDPOINT_TIMEOUTS["web_read"]

    await client.web_search("pytest")
    await client.audio_voices("silero")
    await client.get_json("/audio/voices")
    await client.post_json("/web/search", {"query": "pytest"})
    await client.post_multipart("/images/edits", data={"prompt": "hat"}, files=[])
    assert http_client.calls[0].kwargs["timeout"] == 12.5
    assert http_client.calls[1].kwargs["timeout"] == DEFAULT_ENDPOINT_TIMEOUTS["audio_voices"]
    assert http_client.calls[2].kwargs["timeout"] == 250.0
    assert http_client.calls[3].kwargs["timeout"] == 250.0
    assert http_client.calls[4].kwargs["timeout"] == 250.0

    client_positional = LLMGatewayClient("https://gateway.example/v1", "test-key", 180.0)
    assert client_positional.timeouts["default"] == 180.0
    assert client_positional.timeouts["web_search"] == 45.5

    client_env_only = LLMGatewayClient("https://gateway.example/v1", "test-key")
    assert client_env_only.timeouts["default"] == 150.0

    with pytest.raises(ValueError):
        LLMGatewayClient("https://gateway.example/v1", "test-key", timeout=0)
    with pytest.raises(ValueError):
        LLMGatewayClient("https://gateway.example/v1", "test-key", timeouts={"web_search": -1.0})
    with pytest.raises(ValueError):
        LLMGatewayClient("https://gateway.example/v1", "test-key", timeout=True)
    with pytest.raises(ValueError):
        LLMGatewayClient("https://gateway.example/v1", "test-key", timeouts={"web_search": False})
    with pytest.raises(ValueError):
        LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=True)
    with pytest.raises(ValueError):
        await client.get_json("/audio/voices", timeout=0)


@pytest.mark.asyncio
async def test_centralized_headers_across_http_methods():
    http_client = FakeAsyncClient()
    client = LLMGatewayClient("https://gateway.example/v1", "secret-key")
    client._client = http_client

    await client.get_json("/audio/voices")
    await client.post_json("/web/search", {"query": "hi"})
    await client.post_multipart("/images/edits", data={"prompt": "hat"}, files=[])

    assert http_client.calls[0].kwargs["headers"] == {
        "Authorization": "Bearer secret-key",
        "X-Title": DEFAULT_TITLE_HEADER,
    }
    assert http_client.calls[1].kwargs["headers"] == {
        "Authorization": "Bearer secret-key",
        "X-Title": DEFAULT_TITLE_HEADER,
        "Content-Type": "application/json",
    }
    assert http_client.calls[2].kwargs["headers"] == {
        "Authorization": "Bearer secret-key",
        "X-Title": DEFAULT_TITLE_HEADER,
    }


RESEARCH_CALLS = ["web_research", "web_deep_research"]


def _research_client(monkeypatch, outcomes, **client_kwargs):
    async def fake_sleep(delay):
        pass

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)
    calls = []

    class ScriptedClient:
        async def post(self, *args, **kwargs):
            calls.append(kwargs)
            outcome = outcomes[min(len(calls), len(outcomes)) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=2, **client_kwargs)
    client._client = ScriptedClient()
    return client, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", RESEARCH_CALLS)
async def test_research_has_no_read_timeout_by_default(monkeypatch, method_name):
    monkeypatch.delenv(f"LLMGATEWAY_TIMEOUT_{method_name.upper()}", raising=False)
    client, calls = _research_client(monkeypatch, [FakeResponse()])

    await getattr(client, method_name)("topic")

    default = DEFAULT_ENDPOINT_TIMEOUTS["default"]
    assert calls[0]["timeout"] == httpx.Timeout(default, read=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", RESEARCH_CALLS)
async def test_research_explicit_timeout_still_applies(monkeypatch, method_name):
    monkeypatch.setenv(f"LLMGATEWAY_TIMEOUT_{method_name.upper()}", "42")
    client, calls = _research_client(monkeypatch, [FakeResponse()])
    await getattr(client, method_name)("topic")
    assert calls[0]["timeout"] == 42.0

    client, calls = _research_client(monkeypatch, [FakeResponse()], timeouts={method_name: 7.0})
    await getattr(client, method_name)("topic")
    assert calls[0]["timeout"] == 7.0


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", RESEARCH_CALLS)
@pytest.mark.parametrize(
    "outcome",
    [
        FakeErrorResponse(),
        httpx.ReadTimeout(""),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.WriteError("broken pipe"),
    ],
    ids=["502", "read_timeout", "disconnect", "write_error"],
)
async def test_research_is_not_restarted_after_send(monkeypatch, method_name, outcome):
    client, calls = _research_client(monkeypatch, [outcome, FakeResponse()])

    with pytest.raises(LLMGatewayError) as error:
        await getattr(client, method_name)("topic")

    assert len(calls) == 1
    assert not str(error.value).endswith(": ")


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", RESEARCH_CALLS)
@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ConnectTimeout("slow")])
async def test_research_retries_when_connection_not_established(monkeypatch, method_name, error):
    client, calls = _research_client(monkeypatch, [error, error, FakeResponse()])

    await getattr(client, method_name)("topic")

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_retries_on_transport_and_timeout_errors(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)

    attempts = []

    class FlakyClient:
        async def post(self, *args, **kwargs):
            attempts.append(len(attempts))
            if len(attempts) == 1:
                raise httpx.ConnectError("temporary network failure")
            if len(attempts) == 2:
                raise httpx.ReadTimeout("read timed out")
            return FakeResponse()

    client = LLMGatewayClient(
        "https://gateway.example/v1",
        "test-key",
        max_retries=2,
        retry_base_delay=0.5,
        retry_max_delay=4.0,
    )
    client._client = FlakyClient()

    result = await client.post_json("/web/search", {"query": "test"})

    assert result["data"][0]["url"] == "https://example.com/edited.png"
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retries_on_5xx_and_429_with_retry_after_parsing_and_cap(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)

    future_http_date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=5), usegmt=True)
    responses = [
        types.SimpleNamespace(status_code=429, text="rate limited", headers={"Retry-After": "120"}, json=lambda: {}),
        types.SimpleNamespace(status_code=503, text="unavailable", headers={"retry-after": future_http_date}, json=lambda: {}),
        types.SimpleNamespace(status_code=502, text="bad gateway", headers={"Retry-After": "not-valid"}, json=lambda: {}),
        FakeResponse(),
    ]
    calls = 0

    class SequencedClient:
        async def post(self, *args, **kwargs):
            nonlocal calls
            resp = responses[calls]
            calls += 1
            return resp

    client = LLMGatewayClient(
        "https://gateway.example/v1",
        "test-key",
        max_retries=3,
        retry_base_delay=0.5,
        retry_max_delay=8.0,
    )
    client._client = SequencedClient()

    result = await client.post_json("/web/search", {"query": "test"})

    assert result["data"][0]["url"] == "https://example.com/edited.png"
    assert calls == 4
    assert sleeps[0] == DEFAULT_RETRY_AFTER_MAX_DELAY
    assert 0.0 <= sleeps[1] <= 6.0
    assert sleeps[2] == 2.0


@pytest.mark.asyncio
async def test_no_retry_on_4xx_or_non_transport_http_error(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)

    client_400_calls = 0

    class Client400:
        async def post(self, *args, **kwargs):
            nonlocal client_400_calls
            client_400_calls += 1
            return types.SimpleNamespace(status_code=400, text="bad request", headers={}, json=lambda: {})

    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=3)
    client._client = Client400()

    with pytest.raises(LLMGatewayError) as exc_400:
        await client.post_json("/bad", {})
    assert "400" in str(exc_400.value)
    assert client_400_calls == 1
    assert sleeps == []

    invalid_url_calls = 0

    class InvalidUrlClient:
        async def get(self, *args, **kwargs):
            nonlocal invalid_url_calls
            invalid_url_calls += 1
            raise httpx.InvalidURL("bad url")

    client._client = InvalidUrlClient()
    with pytest.raises(LLMGatewayError) as exc_url:
        await client.get_json("/bad")
    assert "bad url" in str(exc_url.value)
    assert invalid_url_calls == 1
    assert sleeps == []

    decoding_calls = 0

    class DecodingErrorClient:
        async def get(self, *args, **kwargs):
            nonlocal decoding_calls
            decoding_calls += 1
            raise httpx.DecodingError("corrupt gzip")

    client._client = DecodingErrorClient()
    with pytest.raises(LLMGatewayError) as exc_decode:
        await client.get_json("/bad")
    assert "corrupt gzip" in str(exc_decode.value)
    assert decoding_calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_multipart_rewinds_seekable_stream_on_retry(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)

    stream = io.BytesIO(b"prefix:actual-image-payload")
    stream.seek(len(b"prefix:"))
    seen_payloads = []

    class MultipartRetryClient:
        async def post(self, *args, **kwargs):
            file_tuple = kwargs["files"][0][1]
            data_read = file_tuple[1].read()
            seen_payloads.append(data_read)
            if len(seen_payloads) == 1:
                return types.SimpleNamespace(status_code=502, text="bad gateway", headers={}, json=lambda: {})
            return FakeResponse()

    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=2, retry_base_delay=0.25)
    client._client = MultipartRetryClient()

    result = await client.post_multipart(
        "/images/edits",
        data={"prompt": "hat"},
        files=[("image", ("source.png", stream, "image/png"))],
    )

    assert result["data"][0]["url"] == "https://example.com/edited.png"
    assert seen_payloads == [b"actual-image-payload", b"actual-image-payload"]
    assert sleeps == [0.25]


@pytest.mark.asyncio
async def test_multipart_non_seekable_stream_disables_retries(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(llm_gateway_client_module.asyncio, "sleep", fake_sleep)

    class NonSeekableStream:
        def __init__(self, payload: bytes):
            self._payload = payload
            self._consumed = False

        def seekable(self):
            return False

        def read(self):
            if self._consumed:
                return b""
            self._consumed = True
            return self._payload

    calls = 0

    class FailingMultipartClient:
        async def post(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return types.SimpleNamespace(status_code=503, text="service unavailable", headers={}, json=lambda: {})

    client = LLMGatewayClient("https://gateway.example/v1", "test-key", max_retries=3)
    client._client = FailingMultipartClient()

    with pytest.raises(LLMGatewayError) as exc_info:
        await client.post_multipart(
            "/images/edits",
            data={"prompt": "hat"},
            files=[("image", ("source.png", NonSeekableStream(b"img"), "image/png"))],
        )

    assert "503" in str(exc_info.value)
    assert calls == 1
    assert sleeps == []


def test_temp_image_cleanup_ttl_and_max_files_pruning(tmp_path, monkeypatch):
    previous_output_dir = llm_gateway_client_module._IMAGE_OUTPUT_DIR
    image_dir = tmp_path / "llmgateway_images_test"
    image_dir.mkdir()
    llm_gateway_client_module._IMAGE_OUTPUT_DIR = image_dir

    try:
        now = time.time()
        expired = image_dir / "expired.png"
        older = image_dir / "older.png"
        middle = image_dir / "middle.png"
        newest = image_dir / "newest.png"
        for f in (expired, older, middle, newest):
            f.write_bytes(b"img")

        os.utime(expired, (now - 7200, now - 7200))
        os.utime(older, (now - 300, now - 300))
        os.utime(middle, (now - 200, now - 200))
        os.utime(newest, (now - 100, now - 100))

        removed = cleanup_temp_images(max_age_seconds=3600, max_files=2)

        assert removed == 2
        assert not expired.exists()
        assert not older.exists()
        assert middle.exists()
        assert newest.exists()

        monkeypatch.setenv("LLMGATEWAY_IMAGE_MAX_FILES", "1")
        monkeypatch.setenv("LLMGATEWAY_IMAGE_TTL_SECONDS", "3600")
        written_path_str, fmt = extract_image_result({"data": [{"b64_json": "aGVsbG8="}]})
        written_path = Path(written_path_str)
        assert fmt == "path"
        assert written_path.exists()
        assert len(list(image_dir.iterdir())) == 1

        removed_all = cleanup_temp_images(remove_all=True, remove_dir=True)
        assert removed_all == 1
        assert not image_dir.exists()
        assert llm_gateway_client_module._IMAGE_OUTPUT_DIR is None
    finally:
        llm_gateway_client_module._IMAGE_OUTPUT_DIR = previous_output_dir


@pytest.mark.asyncio
async def test_close_and_aclose_close_http_client_and_cleanup_images(monkeypatch):
    cleanup_calls = []

    def fake_cleanup(**kwargs):
        cleanup_calls.append(kwargs)
        return 0

    monkeypatch.setattr(llm_gateway_client_module, "cleanup_temp_images", fake_cleanup)

    class ClosableFakeClient:
        def __init__(self, *, fail_on_close: bool = False):
            self.closed = 0
            self.fail_on_close = fail_on_close

        async def aclose(self):
            self.closed += 1
            if self.fail_on_close:
                raise RuntimeError("close failed")

    client = LLMGatewayClient("https://gateway.example/v1", "test-key", cleanup_images_on_close=True)
    fake_http = ClosableFakeClient()
    client._client = fake_http

    await client.close()
    assert fake_http.closed == 1
    assert len(cleanup_calls) == 1

    await client.aclose(cleanup_images=False)
    assert fake_http.closed == 2
    assert len(cleanup_calls) == 1

    client_no_cleanup = LLMGatewayClient("https://gateway.example/v1", "test-key", cleanup_images_on_close=False)
    fake_http_2 = ClosableFakeClient()
    client_no_cleanup._client = fake_http_2
    await client_no_cleanup.aclose()
    assert fake_http_2.closed == 1
    assert len(cleanup_calls) == 1

    client_failing_close = LLMGatewayClient("https://gateway.example/v1", "test-key", cleanup_images_on_close=True)
    client_failing_close._client = ClosableFakeClient(fail_on_close=True)
    with pytest.raises(RuntimeError, match="close failed"):
        await client_failing_close.close()
    assert len(cleanup_calls) == 2
