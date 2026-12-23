"""Media (image generation/editing, TTS, transcription) and Telegram file download service.

Extracted from ``bot/openai_helper.py`` so non-chat media capabilities and option
caching live in a focused module behind thin facades on ``OpenAIHelper``.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import logging
import mimetypes
import os
import time
from typing import Any, Callable, cast

from .i18n import localized_text
from .llm_gateway_client import extract_image_result
from .utils import escape_markdown, log_exception_shape

logger = logging.getLogger(__name__)

TTS_OPTIONS_CACHE_SECONDS = 300


def _transcription_text(result: Any) -> Any:
    """Часть моделей шлюза и на response_format=text отвечает JSON с полем text."""
    if isinstance(result, str) and result.lstrip().startswith("{"):
        try:
            payload = json.loads(result)
        except ValueError:
            return result
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            return payload["text"].strip()
    return result


def _read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def cache_is_fresh(
    cache_entry: tuple[float, list[str]] | None,
    *,
    ttl_seconds: float = TTS_OPTIONS_CACHE_SECONDS,
) -> bool:
    return bool(cache_entry and time.monotonic() - cache_entry[0] < ttl_seconds)


def extract_option_ids(payload: Any, preferred_keys: tuple[str, ...]) -> list[str]:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump()

    candidates: list[Any] = []
    if isinstance(payload, dict):
        for key in preferred_keys:
            if key in payload:
                candidates.append(payload[key])
        if "data" in payload:
            candidates.append(payload["data"])
    elif isinstance(payload, list):
        candidates.append(payload)
    else:
        data = getattr(payload, "data", None)
        if data is not None:
            candidates.append(data)

    values: list[str] = []
    index = 0
    while index < len(candidates):
        candidate = candidates[index]
        index += 1
        if isinstance(candidate, dict):
            for key in preferred_keys:
                nested = candidate.get(key)
                if nested is not None:
                    candidates.append(nested)
            continue
        if not isinstance(candidate, list):
            continue
        for item in candidate:
            if isinstance(item, str):
                values.append(item)
                continue
            if isinstance(item, dict):
                value = item.get("id") or item.get("name") or item.get("voice")
            else:
                value = getattr(item, "id", None) or getattr(item, "name", None)
            if value:
                values.append(str(value))

    return sorted({value.strip() for value in values if value and value.strip()})


def is_tts_model_id(model_id: str) -> bool:
    lowered = model_id.lower()
    return "tts" in lowered or "speech" in lowered or "silero" in lowered


class MediaService:
    """Handles image generation/editing, TTS options/synthesis, transcription,
    and Telegram file downloads via lazy dependency getters."""

    def __init__(
        self,
        *,
        get_provider: Callable[[], Any],
        get_gateway_client: Callable[[], Any],
        get_config: Callable[[], dict[str, Any]],
        get_bot: Callable[[], Any],
        log: logging.Logger | None = None,
    ) -> None:
        self._get_provider = get_provider
        self._get_gateway_client = get_gateway_client
        self._get_config = get_config
        self._get_bot = get_bot
        self._log = log or logger
        self._tts_models_cache: tuple[float, list[str]] | None = None
        self._tts_voices_cache: dict[str, tuple[float, list[str]]] = {}

    async def generate_image(self, prompt: str) -> tuple[str, str]:
        """Generates an image from the given prompt using the configured image model."""
        config = self._get_config()
        bot_language = config['bot_language']
        try:
            image_args: dict[str, Any] = {
                "prompt": prompt,
                "n": 1,
                "model": config.get("image_model"),
                "size": config["image_size"],
                "extra_headers": {"X-Title": "tgBot"},
            }
            if not str(image_args["model"]).startswith("llmgateway/"):
                image_args["quality"] = config["image_quality"]
                image_args["style"] = config["image_style"]

            response = await self._get_provider().generate_image(**image_args)

            response_data = getattr(response, "data", None) or []
            if len(response_data) == 0:
                self._log.error(
                    "No response from GPT: response_type=%s data_count=%d",
                    type(response).__name__,
                    len(response_data),
                )
                raise Exception(
                    f"⚠️ _{localized_text('error', bot_language)}._ "
                    f"⚠️\n{localized_text('try_again', bot_language)}."
                )

            image_value, _image_format = extract_image_result(response)
            return image_value, config['image_size']
        except Exception as e:
            raise Exception(f"⚠️ _{localized_text('error', bot_language)}._ ⚠️\n{str(e)}") from e

    async def raw_generate_image(self, **kwargs):
        """Low-level image-generate call returning the raw provider response object."""
        return await self._get_provider().generate_image(**kwargs)

    async def edit_image_bytes(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
    ) -> tuple[str, str]:
        """Edits raw image bytes via the LLMGateway image edit endpoint."""
        config = self._get_config()
        kwargs: dict[str, Any] = {"model": cast(str, config.get("image_model"))}
        if mime_type and mime_type != "image/png":
            ext = mimetypes.guess_extension(mime_type) or ".png"
            if ext == ".jpe":
                ext = ".jpg"
            kwargs["content_type"] = mime_type
            kwargs["filename"] = f"source{ext}"
        response = await self._get_gateway_client().image_edit_file(
            prompt,
            image_bytes,
            **kwargs,
        )
        return extract_image_result(response)

    async def edit_telegram_image(
        self,
        prompt: str,
        file_id: str,
        *,
        download_file_fn: Callable[[str], Any] | None = None,
    ) -> tuple[str, str]:
        """Edits a Telegram image by downloading it and sending it to the LLMGateway image edit endpoint."""
        config = self._get_config()
        bot_language = config['bot_language']
        try:
            download = download_file_fn or self.download_file_as_bytes
            image_bytes = await download(file_id)
            return await self.edit_image_bytes(prompt, image_bytes)
        except Exception as e:
            raise Exception(f"⚠️ _{localized_text('error', bot_language)}._ ⚠️\n{str(e)}") from e

    async def get_available_tts_models(self) -> list[str]:
        cache_entry = self._tts_models_cache
        if cache_entry is not None and cache_is_fresh(cache_entry):
            return list(cache_entry[1])
        try:
            response = await self._get_provider().list_models()
            models = [
                model
                for model in extract_option_ids(response, ("models",))
                if is_tts_model_id(model)
            ]
        except Exception as exc:
            self._log.warning("Failed to load TTS models from API error=%s", log_exception_shape(exc))
            return []
        self._tts_models_cache = (time.monotonic(), models)
        return list(models)

    async def get_available_tts_voices(self, model: str | None = None) -> list[str]:
        config = self._get_config()
        model_to_use = cast(str, model or config.get('tts_model'))
        cache_entry = self._tts_voices_cache.get(model_to_use)
        if cache_entry is not None and cache_is_fresh(cache_entry):
            return list(cache_entry[1])
        try:
            response = await self._get_gateway_client().audio_voices(model_to_use)
            voices = extract_option_ids(response, ("voices",))
        except Exception as exc:
            self._log.warning("Failed to load TTS voices from API error=%s", log_exception_shape(exc))
            return []
        self._tts_voices_cache[model_to_use] = (time.monotonic(), voices)
        return list(voices)

    async def generate_speech(
        self,
        text: str,
        *,
        model: str | None = None,
        voice: str | None = None,
        resolve_model: Callable[[], Any] | None = None,
        resolve_voice: Callable[[], Any] | None = None,
    ) -> tuple[Any, int]:
        """Generates audio from the given text using the TTS model."""
        config = self._get_config()
        bot_language = config['bot_language']
        try:
            if model is not None:
                model_value = model
            elif resolve_model is not None:
                resolved = resolve_model()
                model_value = await resolved if inspect.isawaitable(resolved) else resolved
            else:
                model_value = config['tts_model']

            if voice is not None:
                voice_value = voice
            elif resolve_voice is not None:
                resolved_voice = resolve_voice()
                voice_value = await resolved_voice if inspect.isawaitable(resolved_voice) else resolved_voice
            else:
                voice_value = config['tts_voice']

            response = await self._get_provider().speech(
                model=model_value,
                voice=str(voice_value).lower(),
                input=text,
                response_format=config.get('tts_response_format', 'wav'),
                extra_headers={"X-Title": "tgBot"},
            )

            temp_file = io.BytesIO()
            try:
                temp_file.write(response.read())
                temp_file.seek(0)
                return temp_file, len(text)
            except Exception:
                temp_file.close()
                raise
        except Exception as e:
            error_message = escape_markdown(str(e))
            raise Exception(f"⚠️ _{localized_text('error', bot_language)}._ ⚠️\n{error_message}") from e

    async def transcribe(self, filename: str):
        """Transcribes the audio file using the Whisper model."""
        config = self._get_config()
        try:
            audio_bytes = await asyncio.to_thread(_read_file_bytes, filename)
            prompt_text = config['whisper_prompt']
            result = await self._get_provider().transcribe(
                model=config.get('transcription_model'),
                file=(os.path.basename(filename), audio_bytes),
                prompt=prompt_text,
                response_format="text",
                extra_headers={"X-Title": "tgBot"},
            )
            return _transcription_text(result)
        except Exception as e:
            self._log.error("Error in transcription request error=%s", log_exception_shape(e))
            error_message = escape_markdown(str(e))
            raise Exception(f"⚠️ _{localized_text('error', config['bot_language'])}._ ⚠️\n{error_message}") from e

    async def get_file_data(self, file_id: str) -> bytearray:
        """Downloads raw file bytes from Telegram by ``file_id``."""
        bot = self._get_bot()
        if bot is None:
            raise ValueError("Bot instance not available")

        try:
            file = await bot.get_file(file_id)
            return await file.download_as_bytearray()
        except Exception as e:
            self._log.error("Error downloading file error=%s", log_exception_shape(e))
            raise

    async def download_file_as_bytes(self, file_id: str) -> bytes:
        """Downloads a Telegram file by ``file_id`` as ``bytes``."""
        return bytes(await self.get_file_data(file_id))
