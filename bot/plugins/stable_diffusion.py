import asyncio
import logging
import mimetypes
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .. import net_safety
from ..artifact_paths import OUTSIDE_REASON, is_deliverable
from ..llm_gateway_client import extract_image_result
from ..session_files import resolve_effective_session_id, session_file_path
from ..utils import compute_scope_key
from .plugin import Plugin

logger = logging.getLogger(__name__)

_SHORT_ID_RE = re.compile(r"^[fF](\d+)$")
_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
# В адресе скачивания двоеточие токена может быть закодировано как %3A
_BOT_TOKEN_RE = re.compile(r"\d+(?::|%3A)[\w-]{30,}", re.IGNORECASE)


def _error_text(exc: Exception) -> str:
    """Текст ошибки для модели и лога: в пути файла Bot API и в адресе скачивания есть токен бота."""
    if isinstance(exc, OSError):
        return type(exc).__name__
    return f"{type(exc).__name__}: {_BOT_TOKEN_RE.sub('<token>', str(exc))}"


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _known_image_mime_type(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _detect_image_mime_type(data: bytes) -> str:
    return _known_image_mime_type(data) or "image/png"


def _is_image_row(row: Dict[str, Any]) -> bool:
    # Картинка, отправленная файлом, записана как документ
    if row.get("kind") == "image":
        return True
    if row.get("mime_type") in _IMAGE_MIME_TYPES:
        return True
    return mimetypes.guess_type(row.get("file_name") or "")[0] in _IMAGE_MIME_TYPES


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
                                "Session file ID like 'F1', 'F2', local path of an image file "
                                "or Telegram file_id of an existing image in this session."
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
                                "Session file ID like 'F1', 'F2', local path of an image file "
                                "or Telegram file_id of the image to inspect."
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
        scope: str,
    ) -> Tuple[Optional[bytes], Optional[str], str, Optional[str]]:
        """Resolve an F# short_id, local path or raw Telegram file_id into (bytes, short_id, mime_type, error)."""
        match = _SHORT_ID_RE.match(file_id)
        if match:
            normalized = f"F{int(match.group(1))}"
            db = getattr(helper, "db", None)
            get_fn = getattr(db, "get_session_file_by_short_id_async", None)
            if not session_id or not callable(get_fn):
                return await self._fail(f"Image {file_id} not found in this session.", db, session_id)

            row = await get_fn(session_id, normalized)
            if not row:
                return await self._fail(f"Image {file_id} not found in this session.", db, session_id)

            short_id = row["short_id"]
            if not _is_image_row(row):
                return await self._fail(
                    f"{short_id} is not an image (kind={row.get('kind')}).", db, session_id
                )
            mime_type = row.get("mime_type") or ""
            # Документ принят по имени: тип из записи не годится, берём по содержимому
            by_name = row.get("kind") != "image" and mime_type not in _IMAGE_MIME_TYPES
            local_path = row.get("local_path")
            if local_path and os.path.isfile(local_path):
                try:
                    image_bytes = await asyncio.to_thread(_read_bytes, local_path)
                except OSError as exc:
                    return await self._fail(
                        f"Image {file_id} could not be read ({_error_text(exc)}).", db, session_id
                    )
            else:
                tg_file_id = row.get("telegram_file_id")
                if not tg_file_id:
                    return await self._fail(f"Image {file_id} is not available for download.", db, session_id)

                try:
                    image_bytes = await helper.download_file_as_bytes(tg_file_id)
                except Exception as exc:
                    logger.warning("Failed to download image %s: %s", short_id, _error_text(exc))
                    return await self._fail(
                        f"Image {file_id} could not be downloaded ({_error_text(exc)}).", db, session_id
                    )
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

            if by_name:
                mime_type = _known_image_mime_type(image_bytes)
                if mime_type is None:
                    return await self._fail(f"{short_id} is not a PNG, JPEG, GIF or WebP image.", db, session_id)
            return image_bytes, short_id, mime_type or _detect_image_mime_type(image_bytes), None

        # В file_id Telegram не бывает «/» и точки, значит это путь или имя файла
        if "/" in file_id or "." in file_id:
            return await self._read_image_path(helper, file_id, session_id, scope)

        try:
            image_bytes = await helper.download_file_as_bytes(file_id)
        except Exception as exc:
            logger.warning("Failed to download image by file_id: %s", _error_text(exc))
            return await self._fail(
                f"Image '{file_id}' could not be downloaded ({_error_text(exc)}).", getattr(helper, "db", None), session_id
            )
        return image_bytes, None, _detect_image_mime_type(image_bytes), None

    @staticmethod
    async def _available_images_text(db, session_id: Optional[str]) -> str:
        rows = await db.list_session_files_async(session_id, limit=sys.maxsize) if session_id and db else []
        images = [f"{row['short_id']} ({row.get('file_name') or 'image'})" for row in rows if _is_image_row(row)][-15:]
        return f"Available images: {', '.join(images)}." if images else "There are no images in this session."

    async def _fail(self, reason: str, db, session_id: Optional[str]) -> Tuple[None, None, str, str]:
        available = await self._available_images_text(db, session_id)
        return None, None, "image/png", f"Error: {reason} {available}"

    async def _read_image_path(
        self, helper, file_path: str, session_id: Optional[str], scope: str
    ) -> Tuple[Optional[bytes], Optional[str], str, Optional[str]]:
        async def failed(reason: str):
            return await self._fail(reason, getattr(helper, "db", None), session_id)

        if "\0" in file_path:
            return await failed("Image path contains a null byte.")
        real_path = os.path.realpath(os.path.expanduser(file_path))
        # Те же границы, что при отправке файла пользователю, плюс рабочий каталог бота
        allowed, reason = is_deliverable(
            real_path, scope=scope, storage_root=self._storage_root(helper), session_id=session_id
        )
        if not allowed and not (reason == OUTSIDE_REASON and Path(real_path).is_relative_to(Path.cwd().resolve())):
            return await failed(
                f"Image path '{file_path}' is not allowed ({reason}). Pass an image number like 'F1' "
                "or a path inside the bot working directory or /tmp."
            )
        if not os.path.isfile(real_path):
            return await failed(f"Image file '{file_path}' does not exist.")
        try:
            if os.path.getsize(real_path) > _MAX_IMAGE_BYTES:
                return await failed(f"Image file '{file_path}' is larger than {_MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
            image_bytes = await asyncio.to_thread(_read_bytes, real_path)
        except OSError as exc:
            return await failed(f"Image file '{file_path}' could not be read ({_error_text(exc)}).")
        mime_type = _known_image_mime_type(image_bytes)
        if mime_type is None:
            return await failed(f"File '{file_path}' is not a PNG, JPEG, GIF or WebP image.")
        return image_bytes, None, mime_type, None

    @staticmethod
    async def _download_result_image(helper, url: str) -> bytes:
        # Шлюз может стоять во внутренней сети, остальные адреса — только публичные
        gateway_url = getattr(getattr(helper, "gateway_client", None), "base_url", "") or ""
        same_host = bool(gateway_url) and urlsplit(url).netloc == urlsplit(gateway_url).netloc
        response = await net_safety.safe_get(
            url, max_bytes=_MAX_IMAGE_BYTES, timeout=30.0, allow_private=same_host
        )
        response.raise_for_status()
        if _known_image_mime_type(response.content) is None:
            raise ValueError("image URL returned non-image content")
        return response.content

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
        elif image_format == "url":
            # Без копии картинку-ссылку нельзя открыть до отправки в чат
            try:
                image_bytes = await self._download_result_image(helper, image_value)
                dest_path = session_file_path(
                    session_id,
                    short_id,
                    file_name,
                    storage_root=self._storage_root(helper),
                )
                await asyncio.to_thread(dest_path.write_bytes, image_bytes)
                await helper.db.update_session_file_fields_async(
                    session_id,
                    short_id,
                    local_path=str(dest_path),
                    size_bytes=len(image_bytes),
                )
                cached_path = str(dest_path)
            except Exception as cache_exc:
                logger.warning(
                    "Failed to save session image %s from URL error=%s", short_id, type(cache_exc).__name__
                )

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
            scope = compute_scope_key(chat_id, user_id)

            if function_name == "inspect_image":
                file_id = (kwargs.get("file_id") or "").strip()
                question = (kwargs.get("question") or "").strip()
                if not file_id:
                    return {"error": "Error: file_id is required."}
                if not question:
                    return {"error": "Error: question is required."}

                image_bytes, resolved_short_id, mime_type, err = await self._resolve_image_bytes(
                    helper, file_id, session_id, scope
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
                        helper, file_id, session_id, scope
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
            if function_name == "inspect_image":
                return {"error": f"Error: could not inspect image ({_error_text(e)})"}
            return {"error": self.t("image_fail")}
