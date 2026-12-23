from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from bot.media_service import (
    TTS_OPTIONS_CACHE_SECONDS,
    MediaService,
    _read_file_bytes,
    _transcription_text,
    cache_is_fresh,
    extract_option_ids,
    is_tts_model_id,
)
from bot.openai_helper import OpenAIHelper


class _FakeProvider:
    def __init__(self):
        self.calls = []
        self.image_response = SimpleNamespace(data=[SimpleNamespace(url="https://example.com/img.png")])
        self.models_response = {
            "models": [
                {"id": "gpt-4o"},
                {"id": "tts-1"},
                {"id": "silero-ru"},
                {"id": "openai/speech-hd"},
            ]
        }
        self.speech_bytes = b"RIFF-audio"
        self.transcribe_result = "hello world"

    async def generate_image(self, **kwargs):
        self.calls.append(("generate_image", kwargs))
        return self.image_response

    async def list_models(self):
        self.calls.append(("list_models", {}))
        return self.models_response

    async def speech(self, **kwargs):
        self.calls.append(("speech", kwargs))
        return SimpleNamespace(read=lambda: self.speech_bytes)

    async def transcribe(self, **kwargs):
        self.calls.append(("transcribe", kwargs))
        return self.transcribe_result


class _FakeGatewayClient:
    def __init__(self):
        self.calls = []
        self.edit_response = SimpleNamespace(data=[SimpleNamespace(url="https://example.com/edited.png")])
        self.voices_response = {"voices": [{"id": "alloy"}, {"name": "nova"}, "echo"]}

    async def image_edit_file(self, prompt, image_bytes, *, model):
        self.calls.append(("image_edit_file", prompt, image_bytes, model))
        return self.edit_response

    async def audio_voices(self, model):
        self.calls.append(("audio_voices", model))
        return self.voices_response


class _FakeBot:
    def __init__(self, payload: bytes = b"img-bytes"):
        self.payload = payload
        self.requested = []

    async def get_file(self, file_id: str):
        self.requested.append(file_id)

        async def _download():
            return bytearray(self.payload)

        return SimpleNamespace(download_as_bytearray=_download)


def _base_config() -> dict:
    return {
        "bot_language": "en",
        "image_model": "dall-e-3",
        "image_size": "1024x1024",
        "image_quality": "standard",
        "image_style": "vivid",
        "tts_model": "tts-1",
        "tts_voice": "Alloy",
        "tts_response_format": "wav",
        "transcription_model": "whisper-1",
        "whisper_prompt": "transcribe carefully",
    }


def _make_service(provider=None, gateway=None, config=None, bot=None, log=None):
    state = {
        "provider": provider if provider is not None else _FakeProvider(),
        "gateway": gateway if gateway is not None else _FakeGatewayClient(),
        "config": config if config is not None else _base_config(),
        "bot": bot,
    }
    service = MediaService(
        get_provider=lambda: state["provider"],
        get_gateway_client=lambda: state["gateway"],
        get_config=lambda: state["config"],
        get_bot=lambda: state["bot"],
        log=log,
    )
    return service, state


def test_pure_option_helpers(tmp_path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"\x00\x01\x02")
    assert _read_file_bytes(str(f)) == b"\x00\x01\x02"

    assert not cache_is_fresh(None)
    assert cache_is_fresh((time.monotonic(), ["a"]))
    assert not cache_is_fresh((time.monotonic() - TTS_OPTIONS_CACHE_SECONDS - 1, ["a"]))

    class _Obj:
        def __init__(self, id=None, name=None):
            self.id = id
            self.name = name

    class _Dumpable:
        def model_dump(self):
            return {"data": {"voices": ["  echo ", {"voice": "nova"}, _Obj(id="alloy"), _Obj(name="echo")]}}

    assert extract_option_ids(_Dumpable(), ("voices",)) == ["alloy", "echo", "nova"]
    assert is_tts_model_id("tts-1")
    assert is_tts_model_id("custom/SPEECH-v2")
    assert is_tts_model_id("silero_v4")
    assert not is_tts_model_id("gpt-4o-mini")


@pytest.mark.asyncio
async def test_generate_image_and_raw_generate_image():
    service, state = _make_service()

    url, size = await service.generate_image("a cat")
    assert url == "https://example.com/img.png"
    assert size == "1024x1024"
    _, kwargs = state["provider"].calls[-1]
    assert kwargs["quality"] == "standard"
    assert kwargs["style"] == "vivid"

    # llmgateway/ prefix omits quality and style
    state["config"]["image_model"] = "llmgateway/flux"
    await service.generate_image("a dog")
    _, kwargs2 = state["provider"].calls[-1]
    assert "quality" not in kwargs2 and "style" not in kwargs2

    # raw_generate_image passes kwargs untouched
    raw = await service.raw_generate_image(prompt="raw", n=2)
    assert raw is state["provider"].image_response
    assert state["provider"].calls[-1] == ("generate_image", {"prompt": "raw", "n": 2})

    # empty response.data raises localized error
    state["provider"].image_response = SimpleNamespace(data=[])
    with pytest.raises(Exception, match="⚠️"):
        await service.generate_image("empty")


@pytest.mark.asyncio
async def test_edit_telegram_image_and_file_downloads():
    bot = _FakeBot(b"raw-photo")
    service, state = _make_service(bot=bot)

    val, fmt = await service.edit_telegram_image("make it blue", "file-123")
    assert val == "https://example.com/edited.png"
    assert fmt == "url"
    assert bot.requested == ["file-123"]
    assert state["gateway"].calls[-1] == ("image_edit_file", "make it blue", b"raw-photo", "dall-e-3")

    # Custom download_file_fn override
    async def custom_dl(fid: str) -> bytes:
        return f"custom:{fid}".encode()

    await service.edit_telegram_image("recolor", "file-999", download_file_fn=custom_dl)
    assert state["gateway"].calls[-1][2] == b"custom:file-999"

    # Missing bot raises ValueError
    state["bot"] = None
    with pytest.raises(ValueError, match="Bot instance not available"):
        await service.get_file_data("file-1")


@pytest.mark.asyncio
async def test_tts_models_and_voices_caching_and_error_logging(caplog):
    custom_log = logging.getLogger("test.media.tts")
    service, state = _make_service(log=custom_log)

    models_1 = await service.get_available_tts_models()
    models_2 = await service.get_available_tts_models()
    assert models_1 == ["openai/speech-hd", "silero-ru", "tts-1"]
    assert models_2 == models_1
    assert len([c for c in state["provider"].calls if c[0] == "list_models"]) == 1

    voices_1 = await service.get_available_tts_voices()
    voices_2 = await service.get_available_tts_voices("tts-1")
    assert voices_1 == ["alloy", "echo", "nova"]
    assert voices_2 == voices_1
    assert len(state["gateway"].calls) == 1

    # Failures return [] and log warning to injected logger
    service._tts_models_cache = None

    async def boom():
        raise RuntimeError("api down")

    state["provider"].list_models = boom
    with caplog.at_level(logging.WARNING, logger="test.media.tts"):
        assert await service.get_available_tts_models() == []
    assert any("Failed to load TTS models" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_generate_speech_and_transcribe(tmp_path):
    service, state = _make_service()

    async def resolve_model():
        return "tts-hd"

    async def resolve_voice():
        return "NOVA"

    audio_buf, text_len = await service.generate_speech(
        "hello",
        resolve_model=resolve_model,
        resolve_voice=resolve_voice,
    )
    assert audio_buf.read() == b"RIFF-audio"
    assert text_len == 5
    _, speech_kwargs = state["provider"].calls[-1]
    assert speech_kwargs["model"] == "tts-hd"
    assert speech_kwargs["voice"] == "nova"

    audio_file = tmp_path / "clip.ogg"
    audio_file.write_bytes(b"ogg-bytes")
    transcript = await service.transcribe(str(audio_file))
    assert transcript == "hello world"
    _, tr_kwargs = state["provider"].calls[-1]
    assert tr_kwargs["file"] == ("clip.ogg", b"ogg-bytes")
    assert tr_kwargs["model"] == "whisper-1"


def test_openai_helper_object_new_lazy_media_service_and_cache_properties():
    helper = object.__new__(OpenAIHelper)
    helper._provider = _FakeProvider()
    helper.gateway_client = _FakeGatewayClient()
    helper.config = _base_config()
    helper.bot = None

    assert helper._tts_models_cache is None
    assert helper._tts_voices_cache == {}

    helper._tts_models_cache = (123.0, ["tts-1"])
    helper._tts_voices_cache["tts-1"] = (123.0, ["alloy"])
    assert helper._get_media_service()._tts_models_cache == (123.0, ["tts-1"])
    assert helper._get_media_service()._tts_voices_cache["tts-1"] == (123.0, ["alloy"])


@pytest.mark.parametrize(("raw", "expected"), [
    ('{"text": " привет", "usage": {"seconds": 5}, "billing": {"currency": "RUB"}}', "привет"),
    ("просто текст", "просто текст"),
    ("{не json", "{не json"),
])
def test_transcription_text_drops_gateway_envelope(raw, expected):
    assert _transcription_text(raw) == expected
