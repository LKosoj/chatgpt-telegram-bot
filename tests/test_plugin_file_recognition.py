"""Tests for FileRecognitionPlugin (audio transcription and scanned PDF recognition)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot.plugins.file_recognition as file_recognition
from bot.llm_gateway_client import LLMGatewayClient, LLMGatewayError
from bot.plugins.file_recognition import FileRecognitionPlugin


@pytest.fixture
def helper(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setattr(file_recognition, "PDF_POLL_SECONDS", 0)
    return SimpleNamespace(
        db=None,
        config={"plugin_storage_root": str(tmp_path), "transcription_model": "llmgateway/whisper"},
        transcribe=AsyncMock(side_effect=["первая часть ", "вторая часть"]),
        record_media_usage=AsyncMock(),
        gateway_client=SimpleNamespace(
            pdf_job_create=AsyncMock(return_value={"id": "job1", "status": "queued"}),
            pdf_job_status=AsyncMock(side_effect=[{"status": "running"}, {"status": "succeeded"}]),
            pdf_job_result=AsyncMock(return_value={"markdown": "# Договор\n"}),
        ),
    )


def _run(helper, name, path, **kwargs):
    return FileRecognitionPlugin().execute(
        name, helper, file=str(path), chat_id=1, user_id=42, session_id="s1", **kwargs
    )


@pytest.fixture
def two_part_audio(tmp_path, monkeypatch):
    source = tmp_path / "talk.mp4"
    source.write_bytes(b"video")

    async def fake_split(_source, directory):
        parts = []
        for index, seconds in enumerate((300, 20)):
            part = tmp_path / f"part{index}.mp3"
            part.write_bytes(b"x" * (seconds * file_recognition.AUDIO_BITRATE // 8))
            parts.append(part)
        return parts

    monkeypatch.setattr(file_recognition, "_split_audio", fake_split)
    return source


async def test_transcribe_audio_joins_parts_with_timestamps(helper, two_part_audio):
    result = await _run(helper, "transcribe_audio", two_part_audio)

    assert result == {"text": "[00:00:00] первая часть\n\n[00:05:00] вторая часть"}
    assert [call.args for call in helper.record_media_usage.await_args_list] == [(42, 300), (42, 20)]
    assert helper.record_media_usage.await_args.kwargs == {"kind": "transcription", "model": "llmgateway/whisper"}


async def test_transcribe_audio_keeps_finished_parts_on_failure(helper, two_part_audio):
    helper.transcribe = AsyncMock(side_effect=["первая часть", RuntimeError("gateway down")])

    result = await _run(helper, "transcribe_audio", two_part_audio)

    assert result["text"] == "[00:00:00] первая часть"
    assert "stopped at 00:05:00: gateway down" in result["error"]


async def test_transcribe_audio_respects_disabled_transcription(helper, tmp_path):
    source = tmp_path / "talk.mp3"
    source.write_bytes(b"audio")
    helper.config["enable_transcription"] = False

    assert "ENABLE_TRANSCRIPTION" in (await _run(helper, "transcribe_audio", source))["error"]
    helper.transcribe.assert_not_awaited()


async def test_recognize_pdf_waits_for_job_and_returns_markdown(helper, tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-1.7 scan")

    result = await _run(helper, "recognize_pdf", source, max_pages=2)

    assert result == {"text": "# Договор"}
    helper.gateway_client.pdf_job_create.assert_awaited_once_with(
        b"%PDF-1.7 scan", filename="scan.pdf", max_pages=2
    )
    assert helper.gateway_client.pdf_job_status.await_count == 2


async def test_recognize_pdf_survives_temporary_gateway_failure(helper, tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-1.7 scan")
    helper.gateway_client.pdf_job_status = AsyncMock(
        side_effect=[LLMGatewayError("bad gateway", status_code=502), {"status": "succeeded"}]
    )

    assert await _run(helper, "recognize_pdf", source) == {"text": "# Договор"}
    helper.gateway_client.pdf_job_create.assert_awaited_once()


async def test_recognize_pdf_stops_when_job_is_lost(helper, tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-1.7 scan")
    helper.gateway_client.pdf_job_status = AsyncMock(side_effect=LLMGatewayError("not found", status_code=404))

    assert "not found" in (await _run(helper, "recognize_pdf", source))["error"]


async def test_recognize_pdf_reports_failed_job(helper, tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-1.7 scan")
    helper.gateway_client.pdf_job_status = AsyncMock(return_value={"status": "failed", "error": "bad password"})

    assert "bad password" in (await _run(helper, "recognize_pdf", source))["error"]
    helper.gateway_client.pdf_job_result.assert_not_awaited()


@pytest.mark.parametrize("name", ["user_data.db", "state.json"])
async def test_protected_files_are_not_sent(helper, tmp_path, monkeypatch, name):
    source = tmp_path / name
    source.write_bytes(b"%PDF-secret")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "user_data.db"))

    assert "is not allowed" in (await _run(helper, "recognize_pdf", source))["error"]
    helper.gateway_client.pdf_job_create.assert_not_awaited()


async def test_gateway_pdf_requests():
    client = LLMGatewayClient("https://gateway.example/v1", "test-key")
    client.post_multipart = AsyncMock(return_value={"id": "job1"})
    client.get_json = AsyncMock(return_value={})

    await client.pdf_job_create(b"%PDF", filename="a.pdf", max_pages=3)
    await client.pdf_job_status("job1")
    await client.pdf_job_result("job1")

    assert client.post_multipart.await_args.args == ("/pdf/jobs",)
    assert client.post_multipart.await_args.kwargs["data"] == {
        "model": "llmgateway/pdf-converter", "output": "md", "md_images": "false", "max_pages": "3",
    }
    assert [call.args[0] for call in client.get_json.await_args_list] == ["/pdf/jobs/job1", "/pdf/jobs/job1/result"]
    assert client.get_json.await_args.kwargs["params"] == {"model": "llmgateway/pdf-converter"}
