import io
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugins.auto_tts import AutoTextToSpeech, _write_temp_audio


def _make_helper(audio_bytes: bytes = b"RIFFfakewav", fmt: str = "wav"):
    helper = SimpleNamespace(
        config={"tts_response_format": fmt},
        generate_speech=AsyncMock(return_value=(io.BytesIO(audio_bytes), len(audio_bytes))),
    )
    return helper


def test_auto_tts_source_name_and_spec():
    plugin = AutoTextToSpeech()
    assert plugin.get_source_name() == "TTS"

    specs = plugin.get_spec()
    assert len(specs) == 1
    spec = specs[0]
    assert spec["name"] == "text_to_speech"
    assert spec["parameters"]["required"] == ["text"]
    assert "text" in spec["parameters"]["properties"]


@pytest.mark.parametrize("bad_text", [None, "", "   ", "\n\t"])
async def test_auto_tts_empty_text_returns_error(bad_text):
    plugin = AutoTextToSpeech()
    helper = _make_helper()

    result = await plugin.execute("text_to_speech", helper, text=bad_text, user_id=42)

    assert result == {"error": "Text is required"}
    helper.generate_speech.assert_not_awaited()


async def test_auto_tts_returns_direct_file_result_and_forwards_user_id():
    plugin = AutoTextToSpeech()
    payload = b"ID3fakemp3bytes"
    helper = _make_helper(audio_bytes=payload, fmt=".mp3")

    result = await plugin.execute(
        "text_to_speech",
        helper,
        text="  Hello world  ",
        user_id=12345,
    )

    helper.generate_speech.assert_awaited_once_with(text="Hello world", user_id=12345)
    assert "direct_result" in result
    direct = result["direct_result"]
    assert direct["kind"] == "file"
    assert direct["format"] == "path"
    path = direct["value"]
    try:
        assert path.endswith(".mp3")
        assert os.path.isfile(path)
        with open(path, "rb") as f:
            assert f.read() == payload
    finally:
        if os.path.exists(path):
            os.remove(path)


@pytest.mark.parametrize("fmt", [None, "", ".", "..."])
async def test_auto_tts_format_defaults_to_wav(fmt):
    plugin = AutoTextToSpeech()
    helper = _make_helper(audio_bytes=b"wavdata", fmt=fmt)

    result = await plugin.execute("text_to_speech", helper, text="Speak", user_id=7)

    path = result["direct_result"]["value"]
    try:
        assert path.endswith(".wav")
        assert os.path.isfile(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


async def test_auto_tts_handles_generation_exception():
    plugin = AutoTextToSpeech()
    helper = _make_helper()
    helper.generate_speech.side_effect = RuntimeError("TTS backend unavailable")

    result = await plugin.execute("text_to_speech", helper, text="Hello", user_id=9)

    assert result == {"error": plugin.t("tts_fail")}


def test_write_temp_audio_cleans_up_on_write_error(tmp_path, monkeypatch):
    created_paths = []
    real_named_temp = os.path.join(tmp_path, "broken.wav")

    class _FailingTempFile:
        def __init__(self, path):
            self.name = path

        def __enter__(self):
            with open(self.name, "wb"):
                pass
            created_paths.append(self.name)
            return self

        def write(self, _data):
            raise OSError("disk full")

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "bot.plugins.auto_tts.tempfile.NamedTemporaryFile",
        lambda delete=False, suffix="": _FailingTempFile(real_named_temp),
    )

    with pytest.raises(OSError, match="disk full"):
        _write_temp_audio(b"abc", ".wav")

    assert created_paths == [real_named_temp]
    assert not os.path.exists(real_named_temp)

async def test_auto_tts_records_only_successful_generation():
    plugin = AutoTextToSpeech()
    helper = _make_helper()
    helper.get_user_tts_model_async = AsyncMock(return_value="tts-1")
    helper.record_media_usage = AsyncMock()
    result = await plugin.execute("text_to_speech", helper, text="Hello", user_id=42)
    helper.record_media_usage.assert_awaited_once_with(42, len(b"RIFFfakewav"), kind="tts", model="tts-1")
    os.remove(result["direct_result"]["value"])
    helper.record_media_usage.reset_mock()
    helper.generate_speech.side_effect = RuntimeError("failed")
    await plugin.execute("text_to_speech", helper, text="Hello", user_id=42)
    helper.record_media_usage.assert_not_awaited()
