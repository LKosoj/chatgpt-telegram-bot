import asyncio
import logging
import mimetypes
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..llm_gateway_client import extract_image_result
from ..session_files import resolve_effective_session_id, session_file_path
from .plugin import Plugin

logger = logging.getLogger(__name__)

_SHORT_ID_RE = re.compile(r"^[fF](\d+)$")


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _detect_image_mime_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


class StableDiffusionPlugin(Plugin):
    """
    Unified image plugin backed by LLMGateway image models and session_files (F#).
    """

    returns_untrusted_content = True

    def get_source_name(self) -> str:
        return "LLMGateway Image"

    def get_spec(self) -> List[Dict]:
        return [
            {
                "name": "stable_diffusion",
                "description": (
                    "Generate a NEW image from a text prompt (AI image generation). Use when the "
                    "user wants an original, custom, or artistic image created from scratch."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Text prompt describing the image to generate.",
                        }
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "edit_image",
                "description": (
                    "Edit an existing image with text instructions (AI image-to-image). Use when "
                    "the user wants to modify, restyle, or add/remove elements from an existing "
                    "image in this session (pass file_id like 'F1') or from an image_url."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Editing instructions describing how to change the image.",
                        },
                        "file_id": {
                            "type": "string",
                            "description": (
                                "Session file ID like 'F1', 'F2' or Telegram file_id of an "
                                "existing image in this session."
                            ),
                        },
                        "image_url": {
                            "type": "string",
                            "description": (
                                "HTTP(S) URL or data URL of an external image to edit "
                                "(optional fallback when file_id is not provided)."
                            ),
                        },
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "inspect_image",
                "description": (
                    "Inspect an existing image from this session using vision and answer a visual "
                    "question. Use when the user asks about visual details of an earlier image "
                    "(pass its file_id like 'F1') without modifying it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_id": {
                            "type": "string",
                            "description": (
                                "Session file ID like 'F1', 'F2' or Telegram file_id of the "
                                "image to inspect."
                            ),
                        },
                        "question": {
                            "type": "string",
                            "description": "Specific visual question or instruction about the image.",
                        },
                    },
                    "required": ["file_id", "question"],
                },
            },
        ]

    async def _generate_image(self, helper, prompt: str) -> tuple[str, str]:
        response = await helper.raw_generate_image(
            prompt=prompt,
            n=1,
            model=helper.config.get("image_model"),
            size=helper.config.get("image_size", "1024x1024"),
            extra_headers={"X-Title": "tgBot"},
        )
        return extract_image_result(response)

    async def _edit_image(self, helper, prompt: str, image_url: str) -> tuple[str, str]:
        response = await helper.gateway_client.image_edit(
            prompt,
            [image_url],
            model=helper.config.get("image_model"),
        )
        return extract_image_result(response)

    @staticmethod
    def _storage_root(helper) -> Optional[str]:
        config = getattr(helper, "config", None) or {}
        return config.get("plugin_storage_root") or None

    async def _resolve_image_bytes(
        self,
        helper,
        file_id: str,
        session_id: Optional[str],
    ) -> Tuple[Optional[bytes], Optional[str], str, Optional[str]]:
        """Resolve an F# short_id or raw Telegram file_id into (bytes, short_id, mime_type, error)."""
        match = _SHORT_ID_RE.match(file_id)
        if match:
            normalized = f"F{int(match.group(1))}"
            db = getattr(helper, "db", None)
            get_fn = getattr(db, "get_session_file_by_short_id_async", None)
            if not session_id or not callable(get_fn):
                return None, None, "image/png", f"Error: Image {file_id} not found in this session."

            row = await get_fn(session_id, normalized)
            if not row:
                return None, None, "image/png", f"Error: Image {file_id} not found in this session."

            short_id = row["short_id"]
            if row.get("kind") != "image":
                return (
                    None,
                    short_id,
                    "image/png",
                    f"Error: {short_id} is not an image (kind={row.get('kind')}).",
                )
            mime_type = row.get("mime_type") or ""
            local_path = row.get("local_path")
            if local_path and os.path.isfile(local_path):
                image_bytes = await asyncio.to_thread(_read_bytes, local_path)
                return image_bytes, short_id, mime_type or _detect_image_mime_type(image_bytes), None

            tg_file_id = row.get("telegram_file_id")
            if not tg_file_id:
                return None, short_id, mime_type or "image/png", f"Error: Image {file_id} is not available for download."

            image_bytes = await helper.download_file_as_bytes(tg_file_id)
            detected_mime = mime_type or _detect_image_mime_type(image_bytes)
            try:
                file_name = row.get("file_name") or f"{short_id.lower()}.png"
                dest_path = session_file_path(
                    session_id,
                    short_id,
                    file_name,
                    storage_root=self._storage_root(helper),
                )
                await asyncio.to_thread(dest_path.write_bytes, image_bytes)
                update_fn = getattr(db, "update_session_file_fields_async", None)
                if callable(update_fn):
                    await update_fn(
                        session_id,
                        short_id,
                        local_path=str(dest_path),
                        size_bytes=len(image_bytes),
                    )
            except Exception as cache_exc:
                logger.warning("Failed to cache re-downloaded image %s: %s", short_id, cache_exc)

            return image_bytes, short_id, detected_mime, None

        image_bytes = await helper.download_file_as_bytes(file_id)
        return image_bytes, None, _detect_image_mime_type(image_bytes), None

    async def _register_and_cache_result(
        self,
        helper,
        *,
        session_id: Optional[str],
        chat_id: Optional[int],
        user_id: Optional[int],
        origin: str,
        prompt: str,
        image_value: str,
        image_format: str,
        parent_short_id: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Register a generated/edited image in session_files and cache local file if present."""
        db = getattr(helper, "db", None)
        register_fn = getattr(db, "register_session_file_async", None)
        if not session_id or not callable(register_fn):
            return None, None

        is_local_path = image_format == "path" and bool(image_value) and os.path.isfile(image_value)
        ext = (Path(image_value).suffix or ".png") if is_local_path else ".png"
        mime_type = (mimetypes.guess_type(image_value)[0] if is_local_path else None) or "image/png"
        file_name = f"{origin}{ext}"

        entry = await register_fn(
            session_id=session_id,
            chat_id=chat_id if chat_id is not None else 0,
            user_id=user_id if user_id is not None else 0,
            kind="image",
            origin=origin,
            parent_short_id=parent_short_id,
            file_name=file_name,
            mime_type=mime_type,
            summary=prompt[:120],
        )
        short_id = entry["short_id"]
        cached_path: Optional[str] = None

        if is_local_path:
            try:
                dest_path = session_file_path(
                    session_id,
                    short_id,
                    file_name,
                    storage_root=self._storage_root(helper),
                )
                await asyncio.to_thread(shutil.copy2, image_value, dest_path)
                cached_path = str(dest_path)
                if Path(image_value).resolve() != dest_path.resolve():
                    try:
                        os.unlink(image_value)
                    except OSError:
                        pass
                size_bytes = dest_path.stat().st_size
                update_fn = getattr(db, "update_session_file_fields_async", None)
                if callable(update_fn):
                    await update_fn(
                        session_id,
                        short_id,
                        local_path=cached_path,
                        size_bytes=size_bytes,
                    )
            except Exception as cache_exc:
                logger.warning("Failed to cache session image %s: %s", short_id, cache_exc)

        return short_id, cached_path

    async def execute(self, function_name: str, helper, **kwargs) -> Dict[str, Any]:
        if function_name not in {"stable_diffusion", "edit_image", "inspect_image"}:
            return {"error": f"Unknown function: {function_name}"}

        try:
            request_context = kwargs.get("request_context")
            chat_id = kwargs.get("chat_id")
            if chat_id is None and request_context is not None:
                chat_id = getattr(request_context, "chat_id", None)
            user_id = kwargs.get("user_id")
            if user_id is None and request_context is not None:
                user_id = getattr(request_context, "user_id", None)
            session_id = await resolve_effective_session_id(
                helper,
                request_context=request_context,
                kwargs_session_id=kwargs.get("session_id"),
                chat_id=chat_id,
            )

            if function_name == "inspect_image":
                file_id = (kwargs.get("file_id") or "").strip()
                question = (kwargs.get("question") or "").strip()
                if not file_id:
                    return {"error": "Error: file_id is required."}
                if not question:
                    return {"error": "Error: question is required."}

                image_bytes, resolved_short_id, mime_type, err = await self._resolve_image_bytes(
                    helper, file_id, session_id
                )
                if err or image_bytes is None:
                    return {"error": err or f"Error: Image {file_id} not found in this session."}

                description = await helper.inspect_image_bytes(
                    image_bytes, question, mime_type=mime_type
                )
                return {"result": description, "file_id": resolved_short_id}

            prompt = (kwargs.get("prompt") or "").strip()
            if not prompt:
                return {"error": "Error: Prompt is required."}

            if function_name == "edit_image":
                file_id = (kwargs.get("file_id") or "").strip()
                image_url = (kwargs.get("image_url") or "").strip()
                if not file_id and not image_url:
                    return {"error": "Error: Either file_id or image_url is required."}

                parent_short_id: Optional[str] = None
                if file_id:
                    source_bytes, parent_short_id, mime_type, err = await self._resolve_image_bytes(
                        helper, file_id, session_id
                    )
                    if err or source_bytes is None:
                        return {"error": err or f"Error: Image {file_id} not found in this session."}
                    image_value, image_format = await helper.edit_image_bytes(
                        prompt, source_bytes, mime_type=mime_type
                    )
                else:
                    image_value, image_format = await self._edit_image(helper, prompt, image_url)

                new_short_id, cached_path = await self._register_and_cache_result(
                    helper,
                    session_id=session_id,
                    chat_id=chat_id,
                    user_id=user_id,
                    origin="edited",
                    prompt=prompt,
                    image_value=image_value,
                    image_format=image_format,
                    parent_short_id=parent_short_id,
                )
                caption = (
                    f"{new_short_id} (из {parent_short_id})"
                    if new_short_id and parent_short_id
                    else new_short_id
                )
                logger.info("LLMGateway image edit_image completed short_id=%s", new_short_id)
                direct_result: Dict[str, Any] = {
                    "kind": "photo",
                    "format": "path" if cached_path else image_format,
                    "value": cached_path or image_value,
                    "add_value": "Изображение отредактировано через LLMGateway.",
                    "preserve_after_delivery": bool(cached_path),
                    "history_result": {
                        "status": "edited",
                        "file_id": new_short_id,
                        "parent_file_id": parent_short_id,
                        "prompt": prompt,
                    },
                }
                if caption:
                    direct_result["caption"] = caption
                if new_short_id:
                    direct_result["session_file_short_id"] = new_short_id
                return {"direct_result": direct_result}

            image_value, image_format = await self._generate_image(helper, prompt)
            recorder = getattr(helper, "record_media_usage", None)
            if callable(recorder):
                await recorder(user_id, 1, kind="image", model=helper.config.get("image_size", "1024x1024"))
            short_id, cached_path = await self._register_and_cache_result(
                helper,
                session_id=session_id,
                chat_id=chat_id,
                user_id=user_id,
                origin="generated",
                prompt=prompt,
                image_value=image_value,
                image_format=image_format,
            )
            logger.info("LLMGateway image stable_diffusion completed short_id=%s", short_id)
            direct_result = {
                "kind": "photo",
                "format": "path" if cached_path else image_format,
                "value": cached_path or image_value,
                "add_value": "Изображение сгенерировано через LLMGateway.",
                "preserve_after_delivery": bool(cached_path),
                "history_result": {
                    "status": "generated",
                    "file_id": short_id,
                    "prompt": prompt,
                },
            }
            if short_id:
                direct_result["caption"] = short_id
                direct_result["session_file_short_id"] = short_id
            return {"direct_result": direct_result}

        except Exception as e:
            logger.error("LLMGateway image error: %s", e, exc_info=True)
            return {"error": self.t("image_fail")}
