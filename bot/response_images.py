"""Extract raster images embedded by chat models and save them as session files."""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .html_utils import HTMLVisualizer
from .i18n import localized_text
from .session_files import resolve_effective_session_id, session_file_path

_IMAGE_URL_PREFIX = "](data:image/"
_IMAGE_URL = re.compile(re.escape(_IMAGE_URL_PREFIX), re.IGNORECASE)
_IMAGE_HEADER = re.compile(r"(png|jpeg|gif|webp);base64,", re.IGNORECASE)
_IMAGE_FORMATS = {"png": "PNG", "jpeg": "JPEG", "gif": "GIF", "webp": "WEBP"}


@dataclass
class EmbeddedImage:
    offset: int
    alt: str
    subtype: str
    encoded: str


class ResponseImages:
    """Hold only a possible image link across chunks and keep its bytes out of preview text."""

    def __init__(self) -> None:
        self.images: list[EmbeddedImage] = []
        self._pending = ""
        self._offset = 0
        self._alt = ""
        self._subtype = ""
        self._encoded: list[str] = []

    def feed(self, chunk: str, *, final: bool = False) -> str:
        text = self._pending + chunk
        self._pending = ""
        visible: list[str] = []
        index = 0

        def emit(fragment: str) -> None:
            visible.append(fragment)
            self._offset += len(fragment)

        while index < len(text):
            if self._subtype:
                end = text.find(")", index)
                if end < 0:
                    if not final and self._subtype in _IMAGE_FORMATS:
                        self._encoded.append(text[index:])
                    break
                if self._subtype in _IMAGE_FORMATS:
                    self._encoded.append(text[index:end])
                self.images.append(EmbeddedImage(
                    self._offset, self._alt, self._subtype, "".join(self._encoded),
                ))
                self._encoded.clear()
                self._subtype = ""
                index = end + 1
                continue

            start = text.find("![", index)
            if start < 0:
                if not final and text.endswith("!"):
                    self._pending = "!"
                    emit(text[index:-1])
                else:
                    emit(text[index:])
                break
            emit(text[index:start])
            # A newer opener or a newline ends an unfinished alt text.
            alt_end = start + 2
            while alt_end < len(text) and text[alt_end] not in "]\n[":
                alt_end += 1
            if alt_end == len(text):
                if final:
                    emit(text[start:])
                else:
                    self._pending = text[start:]
                break
            if text[alt_end] != "]":
                emit(text[start:alt_end])
                index = alt_end
                continue

            prefix = text[alt_end:alt_end + len(_IMAGE_URL_PREFIX)].lower()
            if prefix == _IMAGE_URL_PREFIX:
                header_start = alt_end + len(prefix)
                header = _IMAGE_HEADER.match(text, header_start)
                if header is not None:
                    self._alt = text[start + 2:alt_end]
                    self._subtype = header[1].lower()
                    index = header.end()
                    continue
                remaining = text[header_start:].lower()
                if not final and any(f"{kind};base64,".startswith(remaining) for kind in _IMAGE_FORMATS):
                    self._pending = text[start:]
                    break
                # Unsupported or malformed data URLs still contain media, not visible text.
                end = text.find(")", header_start)
                self._alt = text[start + 2:alt_end]
                if end < 0:
                    self._subtype = "unsupported"
                    break
                self.images.append(EmbeddedImage(self._offset, self._alt, "unsupported", ""))
                index = end + 1
            elif not final and _IMAGE_URL_PREFIX.startswith(prefix):
                self._pending = text[start:]
                break
            else:
                emit(text[start:alt_end + 1])
                index = alt_end + 1
        return "".join(visible)

    def finish(self) -> str:
        tail = self.feed("", final=True)
        self._encoded.clear()
        self._subtype = ""
        return tail

    @property
    def preview_suffix(self) -> str:
        # A sentence may end in "!" even while the next chunk is pending.
        return "!" if self._pending == "!" else ""


def extract_response_images(text: str) -> tuple[str, list[EmbeddedImage]]:
    if not _IMAGE_URL.search(text):
        return text, []
    parser = ResponseImages()
    return parser.feed(text, final=True), parser.images


def _save_image(image: EmbeddedImage, path: Path) -> int | None:
    try:
        data = base64.b64decode(image.encoded, validate=True)
        with Image.open(io.BytesIO(data)) as decoded:
            if decoded.format != _IMAGE_FORMATS[image.subtype]:
                return None
            decoded.verify()
    except (binascii.Error, ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        return None
    return path.write_bytes(data)


async def prepare_image_answer(helper, chat_id, session_id, text, images, *, user_id=None):
    """Return a history string and a report draft with image locations."""
    history = []
    document = []
    attachments = {}
    previous = 0
    session_id = await resolve_effective_session_id(
        helper, kwargs_session_id=session_id, chat_id=chat_id,
    )
    for image in images:
        segment = text[previous:image.offset]
        history.append(segment)
        document.append(segment)
        previous = image.offset
        alt = image.alt.strip() or "Изображение"
        if not session_id or image.subtype not in _IMAGE_FORMATS:
            history.append(f"[{alt}]")
            document.append(f"[{alt}]")
            continue

        suffix = "jpg" if image.subtype == "jpeg" else image.subtype
        file_name = f"image.{suffix}"
        token = uuid4().hex
        path = session_file_path(
            session_id, token, file_name, storage_root=helper.config.get("plugin_storage_root"),
        )
        try:
            size = await asyncio.to_thread(_save_image, image, path)
            if size is None:
                history.append(f"[{alt}]")
                document.append(f"[{alt}]")
                continue
            entry = await helper.db.register_session_file_async(
                session_id=session_id, chat_id=chat_id, user_id=user_id or chat_id,
                kind="image", origin="generated", local_path=str(path), file_name=file_name,
                mime_type=f"image/{image.subtype}", size_bytes=size, summary=alt[:120],
            )
        except Exception:
            path.unlink(missing_ok=True)
            raise
        reference = f"[{alt}: {entry['short_id']}]"
        history.append(reference)
        marker = f"BOTIMAGE{token}END"
        document.append(marker)
        attachments[marker] = (path, f"image/{image.subtype}", reference)

    history.append(text[previous:])
    document.append(text[previous:])
    return "".join(history), "".join(document), attachments


async def render_image_answer(config, text, attachments, history):
    visualizer = HTMLVisualizer(
        output_dir=config.get("output_dir") or None,
        data_dir=config.get("data_dir") or None,
        plots_dir=config.get("plots_dir") or None,
    )
    path = await asyncio.to_thread(
        visualizer.advanced_visualization, text, uuid4().hex,
        inline_images=attachments,
    )
    if not path:
        raise RuntimeError("HTML visualization did not produce an output path")
    return {"direct_result": {
        "kind": "file",
        "format": "path",
        "value": str(path),
        "caption": localized_text("full_response_caption", config.get("bot_language", "en")),
        "text": history,
        "skip_session_file": True,
    }}
