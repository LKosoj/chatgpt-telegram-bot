import asyncio
import contextlib
import logging
import os
import re
import time
import uuid
from typing import Dict, List
from urllib.parse import urlparse

import httpx

from .background import BackgroundTask
from .plugin import Plugin

logger = logging.getLogger(__name__)

MAX_WEBSHOT_BYTES = int(os.environ.get("WEBSHOT_MAX_IMAGE_BYTES", 8_000_000))
WEBSHOT_DIR = "uploads/webshot"
WEBSHOT_TTL_SECONDS = int(os.environ.get("WEBSHOT_TTL_SECONDS", 3600))
WEBSHOT_CLEANUP_INTERVAL_SECONDS = float(os.environ.get("WEBSHOT_CLEANUP_INTERVAL_SECONDS", 600))

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HOST_PORT_RE = re.compile(r"^[a-zA-Z0-9.-]+:\d+(/|$)")


def _normalize_and_validate_url(raw_url: str) -> str:
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("URL is required")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("URL contains whitespace or control characters")

    if "://" not in url:
        if _SCHEME_PREFIX_RE.match(url) and not _HOST_PORT_RE.match(url):
            raise ValueError("Unsupported URL scheme")
        url = f"https://{url}"

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must use http or https with a valid host")
    return url


def _write_webshot_file(directory: str, data: bytes) -> str:
    os.makedirs(directory, exist_ok=True)
    image_file_path = os.path.join(directory, f"{uuid.uuid4().hex}.png")
    try:
        with open(image_file_path, "wb") as f:
            f.write(data)
        return image_file_path
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(image_file_path)
        raise


def cleanup_old_webshots(directory: str = WEBSHOT_DIR, ttl_seconds: float | None = None) -> int:
    if not os.path.isdir(directory):
        return 0
    ttl = WEBSHOT_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    cutoff = time.time() - ttl
    removed = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    os.remove(entry.path)
                    removed += 1
            except OSError:
                continue
    return removed


class WebshotPlugin(Plugin):
    """
    A plugin to screenshot a website
    """
    def get_source_name(self) -> str:
        return "WebShot"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "screenshot_website",
            "description": (
                "Show screenshot/image of a public website from a given url or domain name. "
                "Local files and internal addresses are not supported."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Website url or domain name. Correctly formatted url is required. Example: https://www.google.com"}
                },
                "required": ["url"],
            },
        }]

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="webshot_cleanup",
                interval_seconds=WEBSHOT_CLEANUP_INTERVAL_SECONDS,
                coroutine_factory=self._cleanup_tick,
            )
        ]

    async def _cleanup_tick(self, application=None) -> None:
        removed = await asyncio.to_thread(cleanup_old_webshots, WEBSHOT_DIR, WEBSHOT_TTL_SECONDS)
        if removed:
            logger.info("Webshot cleanup removed %d expired files", removed)

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        try:
            validated_url = _normalize_and_validate_url(kwargs.get("url", ""))
        except ValueError as exc:
            logger.warning("Invalid webshot URL: %s", exc)
            return {"error": f"Invalid URL: {exc}"}

        image_url = f"https://image.thum.io/get/maxAge/12/width/720/{validated_url}"
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                async with client.stream("GET", image_url) as response:
                    if response.status_code != 200:
                        logger.warning("Webshot upstream returned status %s", response.status_code)
                        return {"error": (
                            f"Unable to screenshot website: screenshot service returned HTTP {response.status_code}. "
                            "The page may not exist or may not be publicly reachable."
                        )}

                    content_type = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if not content_type.startswith("image/"):
                        logger.warning("Webshot upstream returned non-image Content-Type: %s", content_type)
                        return {"error": (
                            "Unable to screenshot website: screenshot service returned "
                            f"{content_type or 'unknown content'} instead of an image."
                        )}

                    chunks = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(chunks) + len(chunk) > MAX_WEBSHOT_BYTES:
                            logger.warning(
                                "Webshot response exceeded MAX_WEBSHOT_BYTES (%s)",
                                MAX_WEBSHOT_BYTES,
                            )
                            return {"error": f"Unable to screenshot website: image is larger than {MAX_WEBSHOT_BYTES} bytes."}
                        chunks.extend(chunk)

                    if len(chunks) == 0:
                        logger.warning("Webshot upstream returned empty image body")
                        return {"error": "Unable to screenshot website: screenshot service returned an empty image."}

            image_file_path = await asyncio.to_thread(
                _write_webshot_file,
                WEBSHOT_DIR,
                bytes(chunks),
            )
            return {
                'direct_result': {
                    'kind': 'photo',
                    'format': 'path',
                    'value': image_file_path
                }
            }
        except Exception as exc:
            logger.exception("Webshot failed for %s: %s", validated_url, exc)
            return {"error": f"Unable to screenshot website: {type(exc).__name__}"}
