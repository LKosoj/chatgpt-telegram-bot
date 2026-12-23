import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import httpx

from ..artifact_paths import is_deliverable
from ..llm_gateway_client import LLMGatewayError
from ..session_files import resolve_effective_session_id, resolve_session_file_path
from ..utils import compute_scope_key
from .plugin import Plugin

logger = logging.getLogger(__name__)

AUDIO_PART_SECONDS = 300
AUDIO_BITRATE = 48_000
MAX_PDF_BYTES = 80 * 1024 * 1024
PDF_POLL_SECONDS = 3.0


def _clock(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


async def _get_when_available(fetch: Any, job_id: str) -> Dict[str, Any]:
    """Ответ о задании; сбой связи пережидаем, чтобы не потерять уже идущее распознавание."""
    while True:
        try:
            return await fetch(job_id)
        except LLMGatewayError as exc:
            temporary = isinstance(exc.__cause__, httpx.TransportError) or (
                exc.status_code is not None and (exc.status_code == 429 or exc.status_code >= 500)
            )
            if not temporary:
                raise
            logger.warning("PDF job %s is temporarily unavailable, waiting: %s", job_id, exc)
            await asyncio.sleep(PDF_POLL_SECONDS)


async def _split_audio(source: str, directory: str) -> List[Path]:
    """Звуковая дорожка файла в mp3, по частям: длинную запись шлюз целиком не примет."""
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", source,
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", str(AUDIO_BITRATE),
        "-f", "segment", "-segment_time", str(AUDIO_PART_SECONDS), os.path.join(directory, "part%04d.mp3"),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await process.communicate()
    except asyncio.CancelledError:
        process.kill()
        await process.wait()
        raise
    parts = sorted(Path(directory).glob("part*.mp3"))
    if process.returncode != 0 or not parts:
        detail = stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise ValueError(f"cannot extract audio from the file: {detail or 'no audio track'}")
    return parts


class FileRecognitionPlugin(Plugin):
    """
    Speech and scanned PDF recognition through LLMGateway.
    """

    plugin_id = "file_recognition"
    returns_untrusted_content = True

    def get_source_name(self) -> str:
        return "LLMGateway File Recognition"

    def get_spec(self) -> List[Dict]:
        file_property = {
            "type": "string",
            "description": "Session file ID like 'F1', 'F2' or absolute local path of the file.",
        }
        return [
            {
                "name": "transcribe_audio",
                "description": (
                    "Transcribe speech from a local audio or video file. Returns text with a timestamp "
                    "for every 5 minutes. Does not accept links: the file must already be downloaded."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"file": file_property},
                    "required": ["file"],
                },
            },
            {
                "name": "recognize_pdf",
                "description": (
                    "Recognize a scanned PDF (OCR, Russian and English) and return its text as Markdown. "
                    "Use when the PDF has no text layer or its text is garbled. Long documents take minutes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file": file_property,
                        "max_pages": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Recognize only the first N pages. Omit for the whole document.",
                        },
                    },
                    "required": ["file"],
                },
            },
        ]

    async def execute(self, function_name: str, helper: Any, **kwargs: Any) -> Dict:
        if function_name not in {"transcribe_audio", "recognize_pdf"}:
            return {"error": f"Unknown function: {function_name}"}
        try:
            path = await self._resolve_path(helper, kwargs)
            if function_name == "transcribe_audio":
                return await self._transcribe_audio(helper, path, kwargs.get("user_id"))
            return await self._recognize_pdf(helper, path, kwargs.get("max_pages"))
        except Exception as exc:
            logger.warning("%s failed error=%s", function_name, type(exc).__name__)
            return {"error": f"{function_name} failed: {exc}"}

    @staticmethod
    async def _resolve_path(helper: Any, kwargs: Dict[str, Any]) -> str:
        chat_id = kwargs.get("chat_id")
        storage_root = (getattr(helper, "config", None) or {}).get("plugin_storage_root") or None
        session_id = await resolve_effective_session_id(
            helper,
            request_context=kwargs.get("request_context"),
            kwargs_session_id=kwargs.get("session_id"),
            chat_id=chat_id,
        )
        file_ref = kwargs["file"].strip()
        path = await resolve_session_file_path(
            helper, file_ref, session_id=session_id, chat_id=chat_id, storage_root=storage_root
        )
        if not path or not os.path.isabs(path):
            raise ValueError("file must be a session file ID or an absolute path")
        # Те же границы, что при отправке файла пользователю
        allowed, reason = is_deliverable(
            path,
            scope=compute_scope_key(chat_id, kwargs.get("user_id")),
            storage_root=storage_root,
            session_id=session_id,
        )
        if not allowed:
            raise PermissionError(f"path '{path}' is not allowed ({reason})")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"file '{path}' does not exist")
        return path

    async def _transcribe_audio(self, helper: Any, path: str, user_id: Any) -> Dict:
        if not helper.config.get("enable_transcription", True):
            return {"error": "Transcription is disabled by ENABLE_TRANSCRIPTION."}
        lines: List[str] = []
        with tempfile.TemporaryDirectory(prefix="transcribe_") as directory:
            for index, part in enumerate(await _split_audio(path, directory)):
                try:
                    text = (await helper.transcribe(str(part))).strip()
                except Exception as exc:
                    if not lines:
                        raise
                    return {
                        "text": "\n\n".join(lines),
                        "error": f"Transcription stopped at {_clock(index * AUDIO_PART_SECONDS)}: {exc}. "
                        "The text covers only the part before it.",
                    }
                # Битрейт постоянный, поэтому длительность видна по размеру файла
                seconds = max(1, round(part.stat().st_size * 8 / AUDIO_BITRATE))
                await helper.record_media_usage(
                    user_id, seconds, kind="transcription", model=helper.config.get("transcription_model")
                )
                if text:
                    lines.append(f"[{_clock(index * AUDIO_PART_SECONDS)}] {text}")
        if not lines:
            return {"error": "No speech was recognized in the file."}
        return {"text": "\n\n".join(lines)}

    async def _recognize_pdf(self, helper: Any, path: str, max_pages: int | None) -> Dict:
        if os.path.getsize(path) > MAX_PDF_BYTES:
            return {"error": f"PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB."}
        data = await asyncio.to_thread(Path(path).read_bytes)
        if b"%PDF-" not in data[:1024]:
            return {"error": "The file is not a PDF."}
        gateway = helper.gateway_client
        job = await gateway.pdf_job_create(data, filename=os.path.basename(path), max_pages=max_pages)
        job_id = job["id"]
        # Предела ожидания нет намеренно: он терял бы почти готовую работу
        while job["status"] in {"queued", "pending", "running"}:
            await asyncio.sleep(PDF_POLL_SECONDS)
            job = await _get_when_available(gateway.pdf_job_status, job_id)
        if job["status"] != "succeeded":
            return {"error": f"PDF recognition failed: {job.get('error') or job['status']}"}
        result = await _get_when_available(gateway.pdf_job_result, job_id)
        text = (result.get("markdown") or "").strip()
        if not text:
            return {"error": "No text was recognized in the PDF."}
        return {"text": text}
