from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import io
import logging
import math
import os
import tempfile
import time
from uuid import uuid4
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .model_constants import (
    LLMGATEWAY_DECISIONS_MODEL,
    LLMGATEWAY_PDF_MODEL,
    LLMGATEWAY_WEB_DEEP_RESEARCH_MODEL,
    LLMGATEWAY_WEB_READ_MODEL,
    LLMGATEWAY_WEB_RESEARCH_MODEL,
    LLMGATEWAY_WEB_SEARCH_MODEL,
)
from .session_logger import get_trace


logger = logging.getLogger(__name__)


class LLMGatewayError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


DEFAULT_TITLE_HEADER = "tgBot"
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BASE_DELAY = 0.5
DEFAULT_RETRY_MAX_DELAY = 8.0
DEFAULT_RETRY_AFTER_MAX_DELAY = 30.0

DEFAULT_ENDPOINT_TIMEOUTS: dict[str, float] = {
    "default": 120.0,
    "audio_voices": 30.0,
    "decisions": 8.0,
    "web_search": 90.0,
    "web_read": 120.0,
    # inf - без предела ожидания ответа: исследование идёт, сколько нужно шлюзу.
    "web_research": math.inf,
    "web_deep_research": math.inf,
    "image_edit": 300.0,
    "image_edit_file": 300.0,
    "pdf": 300.0,
}

DEFAULT_IMAGE_TTL_SECONDS = 3600.0
DEFAULT_IMAGE_MAX_FILES = 100

_ERROR_DETAIL_LIMIT = 500
_IMAGE_OUTPUT_DIR: Path | None = None


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %s", name, raw, default)
        return default
    if value < minimum:
        logger.warning("Out-of-range %s=%r (minimum %s); falling back to %s", name, raw, minimum, default)
        return default
    return value


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float = 0.0,
    strict_minimum: bool = False,
) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %s", name, raw, default)
        return default
    out_of_range = not math.isfinite(value) or (value <= minimum if strict_minimum else value < minimum)
    if out_of_range:
        logger.warning("Out-of-range %s=%r; falling back to %s", name, raw, default)
        return default
    return value


def _validate_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return parsed


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    return parsed


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _resolve_timeouts(
    timeout: float | None = None,
    timeouts: dict[str, float] | None = None,
) -> dict[str, float]:
    resolved: dict[str, float] = {}
    for key, default_value in DEFAULT_ENDPOINT_TIMEOUTS.items():
        env_key = f"LLMGATEWAY_TIMEOUT_{key.upper()}"
        resolved[key] = _env_float(env_key, default_value, minimum=0.0, strict_minimum=True)

    if timeout is not None:
        resolved["default"] = _validate_positive_float("timeout", timeout)

    if timeouts is not None:
        for key, value in timeouts.items():
            resolved[key] = _validate_positive_float(f"timeouts[{key!r}]", value)

    return resolved


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


def _get_header_case_insensitive(headers: Any, name: str) -> str | None:
    if not headers:
        return None
    if hasattr(headers, "get"):
        value = headers.get(name)
        if value is not None:
            return str(value)
        value = headers.get(name.lower())
        if value is not None:
            return str(value)
    if hasattr(headers, "items"):
        target = name.lower()
        for key, val in headers.items():
            if str(key).lower() == target and val is not None:
                return str(val)
    return None


def _parse_retry_after(headers: Any) -> float | None:
    raw = _get_header_case_insensitive(headers, "Retry-After")
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        seconds = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return None
    return min(max(seconds, 0.0), DEFAULT_RETRY_AFTER_MAX_DELAY)


def _snapshot_multipart_files(files: Any) -> tuple[bool, list[tuple[Any, int]]]:
    if files is None:
        return True, []

    if isinstance(files, dict):
        values = list(files.values())
    elif isinstance(files, (list, tuple)):
        values = [item[1] if isinstance(item, tuple) and len(item) == 2 else item for item in files]
    else:
        return False, []

    snapshots: list[tuple[Any, int]] = []
    for value in values:
        content = value[1] if isinstance(value, tuple) and len(value) >= 2 else value
        if content is None or isinstance(content, (bytes, bytearray, memoryview, str)):
            continue
        if hasattr(content, "read"):
            if hasattr(content, "seekable") and callable(content.seekable):
                try:
                    is_seekable = bool(content.seekable())
                except Exception:
                    is_seekable = False
            else:
                is_seekable = hasattr(content, "tell") and hasattr(content, "seek")
            if not is_seekable or not (hasattr(content, "tell") and hasattr(content, "seek")):
                return False, []
            try:
                position = content.tell()
            except (OSError, ValueError, io.UnsupportedOperation):
                return False, []
            snapshots.append((content, position))
            continue
        return False, []

    return True, snapshots


def _error_detail(text: str) -> str:
    detail = str(text or "")
    if len(detail) <= _ERROR_DETAIL_LIMIT:
        return detail
    return detail[:_ERROR_DETAIL_LIMIT].rstrip() + "... [truncated]"


class LLMGatewayClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float | None = None,
        *,
        proxy: str | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        retry_max_delay: float | None = None,
        timeouts: dict[str, float] | None = None,
        cleanup_images_on_close: bool = True,
        session_logger: Any | None = None,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.proxy = (proxy or "").strip() or None
        self.timeouts = _resolve_timeouts(timeout=timeout, timeouts=timeouts)
        self.max_retries = (
            _env_int("LLMGATEWAY_MAX_RETRIES", DEFAULT_MAX_RETRIES, minimum=0)
            if max_retries is None
            else _validate_non_negative_int("max_retries", max_retries)
        )
        self.retry_base_delay = (
            _env_float("LLMGATEWAY_RETRY_BASE_DELAY", DEFAULT_RETRY_BASE_DELAY, minimum=0.0)
            if retry_base_delay is None
            else _validate_non_negative_float("retry_base_delay", retry_base_delay)
        )
        self.retry_max_delay = (
            _env_float("LLMGATEWAY_RETRY_MAX_DELAY", DEFAULT_RETRY_MAX_DELAY, minimum=0.0)
            if retry_max_delay is None
            else _validate_non_negative_float("retry_max_delay", retry_max_delay)
        )
        self.cleanup_images_on_close = bool(cleanup_images_on_close)
        self._session_logger = session_logger
        self._client = httpx.AsyncClient(timeout=self.timeouts["default"], proxy=self.proxy)

    def set_session_logger(self, session_logger: Any | None) -> None:
        self._session_logger = session_logger

    def _sanitize_endpoint(self, url: str) -> str:
        clean = (url or "").split("?", 1)[0].split("#", 1)[0]
        if self.base_url and clean.startswith(self.base_url):
            remainder = clean[len(self.base_url):]
            return remainder if remainder.startswith("/") else f"/{remainder}" if remainder else "/"
        path = urlsplit(clean).path
        return path or "/"

    def _emit_gateway_telemetry(
        self,
        *,
        event_type: str,
        method: str,
        endpoint: str,
        duration_ms: int,
        attempts: int,
        status_code: int | None = None,
        error: str | None = None,
    ) -> None:
        method_upper = method.upper()
        if event_type == "gateway_error":
            logger.warning(
                "LLMGateway request error method=%s endpoint=%s status_code=%s duration_ms=%d attempts=%d error=%s",
                method_upper,
                endpoint,
                status_code,
                duration_ms,
                attempts,
                error,
            )
        else:
            logger.info(
                "LLMGateway request completed method=%s endpoint=%s status_code=%s duration_ms=%d attempts=%d",
                method_upper,
                endpoint,
                status_code,
                duration_ms,
                attempts,
            )
        slog = self._session_logger
        if slog is not None and get_trace() is not None:
            try:
                event: dict[str, Any] = {
                    "type": event_type,
                    "method": method_upper,
                    "endpoint": endpoint,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "attempts": attempts,
                }
                if error is not None:
                    event["error"] = error
                slog.record(event)
            except Exception:
                logger.debug("LLMGateway telemetry emission failed", exc_info=True)

    def _endpoint_timeout(self, endpoint: str) -> float:
        return self.timeouts.get(endpoint, self.timeouts["default"])

    def _build_headers(self, *, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-Title": DEFAULT_TITLE_HEADER,
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _retry_delay(self, attempt: int, response: Any = None) -> float:
        if response is not None:
            retry_after = _parse_retry_after(getattr(response, "headers", None))
            if retry_after is not None:
                return retry_after
        return min(self.retry_base_delay * (2 ** attempt), self.retry_max_delay)

    @staticmethod
    def cleanup_temp_images(
        *,
        max_age_seconds: float | None = None,
        max_files: int | None = None,
        remove_all: bool = False,
        remove_dir: bool = False,
        exclude: set[Path] | None = None,
    ) -> int:
        return cleanup_temp_images(
            max_age_seconds=max_age_seconds,
            max_files=max_files,
            remove_all=remove_all,
            remove_dir=remove_dir,
            exclude=exclude,
        )

    async def close(self, *, cleanup_images: bool | None = None) -> None:
        should_cleanup = self.cleanup_images_on_close if cleanup_images is None else cleanup_images
        try:
            await self._client.aclose()
        finally:
            if should_cleanup:
                self.cleanup_temp_images()

    async def aclose(self, *, cleanup_images: bool | None = None) -> None:
        await self.close(cleanup_images=cleanup_images)

    async def _request(
        self, method: str, url: str, *, connect_retries_only: bool = False, **kwargs
    ) -> httpx.Response:
        retryable_body, file_snapshots = _snapshot_multipart_files(kwargs.get("files"))
        effective_max_retries = self.max_retries if retryable_body else 0
        start = time.monotonic()
        endpoint = self._sanitize_endpoint(url)
        attempts = 0

        for attempt in range(effective_max_retries + 1):
            attempts = attempt + 1
            if attempt > 0 and file_snapshots:
                for stream, position in file_snapshots:
                    stream.seek(position)
            try:
                response = await getattr(self._client, method)(url, **kwargs)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                not_started = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                if attempt < effective_max_retries and (not_started or not connect_retries_only):
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                # У таймаутов и обрывов httpx текст бывает пустым.
                reason = str(exc) or type(exc).__name__
                self._emit_gateway_telemetry(
                    event_type="gateway_error",
                    method=method,
                    endpoint=endpoint,
                    duration_ms=int((time.monotonic() - start) * 1000),
                    attempts=attempts,
                    status_code=None,
                    error=reason,
                )
                raise LLMGatewayError(f"LLMGateway request failed: {reason}") from exc
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                self._emit_gateway_telemetry(
                    event_type="gateway_error",
                    method=method,
                    endpoint=endpoint,
                    duration_ms=int((time.monotonic() - start) * 1000),
                    attempts=attempts,
                    status_code=None,
                    error=str(exc),
                )
                raise LLMGatewayError(f"LLMGateway request failed: {exc}") from exc

            if (
                _is_retryable_status(response.status_code)
                and attempt < effective_max_retries
                and not connect_retries_only
            ):
                await asyncio.sleep(self._retry_delay(attempt, response))
                continue
            duration_ms = int((time.monotonic() - start) * 1000)
            if response.status_code >= 400:
                self._emit_gateway_telemetry(
                    event_type="gateway_error",
                    method=method,
                    endpoint=endpoint,
                    duration_ms=duration_ms,
                    attempts=attempts,
                    status_code=response.status_code,
                    error=_error_detail(getattr(response, "text", "")),
                )
            else:
                self._emit_gateway_telemetry(
                    event_type="gateway_request",
                    method=method,
                    endpoint=endpoint,
                    duration_ms=duration_ms,
                    attempts=attempts,
                    status_code=response.status_code,
                )
            return response

        raise LLMGatewayError("LLMGateway request failed: retry loop exhausted")

    async def get_json(self, path: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        if not self.base_url:
            raise LLMGatewayError("OPENAI_BASE_URL is not configured for LLMGateway requests.")

        effective_timeout = self._endpoint_timeout("default") if timeout is None else _validate_positive_float("timeout", timeout)
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = self._build_headers()
        response = await self._request("get", url, headers=headers, params=params, timeout=effective_timeout)
        if response.status_code >= 400:
            detail = _error_detail(response.text)
            raise LLMGatewayError(
                f"LLMGateway request failed: {response.status_code} {detail}", status_code=response.status_code
            )
        try:
            return response.json()
        except ValueError as exc:
            raise LLMGatewayError("LLMGateway returned a non-JSON response.") from exc

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        timeout: float | httpx.Timeout | None = None,
        *,
        connect_retries_only: bool = False,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise LLMGatewayError("OPENAI_BASE_URL is not configured for LLMGateway requests.")

        effective_timeout: float | httpx.Timeout
        if timeout is None:
            effective_timeout = self._endpoint_timeout("default")
        elif isinstance(timeout, httpx.Timeout):
            effective_timeout = timeout
        else:
            effective_timeout = _validate_positive_float("timeout", timeout)
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = self._build_headers(content_type="application/json")
        response = await self._request(
            "post", url, headers=headers, json=payload, timeout=effective_timeout,
            connect_retries_only=connect_retries_only,
        )
        if response.status_code >= 400:
            detail = _error_detail(response.text)
            raise LLMGatewayError(f"LLMGateway request failed: {response.status_code} {detail}")
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMGatewayError("LLMGateway returned a non-JSON response.") from exc
        if not isinstance(data, dict):
            raise LLMGatewayError("LLMGateway returned an unexpected response shape.")
        return data

    async def post_multipart(
        self,
        path: str,
        *,
        data: dict[str, Any],
        files: list[tuple[str, tuple[str, Any, str]]],
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise LLMGatewayError("OPENAI_BASE_URL is not configured for LLMGateway requests.")

        effective_timeout = self._endpoint_timeout("default") if timeout is None else _validate_positive_float("timeout", timeout)
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = self._build_headers()
        response = await self._request("post", url, headers=headers, data=data, files=files, timeout=effective_timeout)
        if response.status_code >= 400:
            detail = _error_detail(response.text)
            raise LLMGatewayError(f"LLMGateway request failed: {response.status_code} {detail}")
        try:
            response_data = response.json()
        except ValueError as exc:
            raise LLMGatewayError("LLMGateway returned a non-JSON response.") from exc
        if not isinstance(response_data, dict):
            raise LLMGatewayError("LLMGateway returned an unexpected response shape.")
        return response_data

    async def decisions(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: dict[str, dict[str, Any]],
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self.post_json(
            "/decisions",
            {
                "model": (model or "").strip() or LLMGATEWAY_DECISIONS_MODEL,
                "state": state,
                "questions": questions,
            },
            timeout=self._endpoint_timeout("decisions"),
        )

    async def web_search(
        self,
        query: str,
        *,
        max_results: int = 5,
        language: str = "ru",
        include_images: bool = False,
    ) -> dict[str, Any]:
        return await self.post_json(
            "/web/search",
            {
                "model": LLMGATEWAY_WEB_SEARCH_MODEL,
                "query": query,
                "max_results": max_results,
                "language": language,
                "include_images": include_images,
            },
            timeout=self._endpoint_timeout("web_search"),
        )

    async def web_read(self, url: str, *, output_format: str = "markdown") -> dict[str, Any]:
        return await self.post_json(
            "/web/read",
            {
                "model": LLMGATEWAY_WEB_READ_MODEL,
                "url": url,
                "format": output_format,
            },
            timeout=self._endpoint_timeout("web_read"),
        )

    async def _post_research(self, path: str, payload: dict[str, Any], endpoint: str) -> dict[str, Any]:
        # Повтор только когда соединения не было: иначе шлюз начал бы оплаченную работу заново.
        limit = self._endpoint_timeout(endpoint)
        timeout = httpx.Timeout(self.timeouts["default"], read=None) if math.isinf(limit) else limit
        return await self.post_json(path, payload, timeout=timeout, connect_retries_only=True)

    async def web_research(
        self,
        query: str,
        *,
        max_results_per_lang: int = 10,
        output_language: str = "ru",
    ) -> dict[str, Any]:
        return await self._post_research(
            "/web/research",
            {
                "model": LLMGATEWAY_WEB_RESEARCH_MODEL,
                "query": query,
                "max_results_per_lang": max_results_per_lang,
                "output_language": output_language,
                "format": "markdown",
            },
            "web_research",
        )

    async def web_deep_research(
        self,
        query: str,
        *,
        max_words: int = 2500,
        breadth: int = 4,
        depth: int = 2,
        concurrency: int = 4,
        language: str = "ru",
    ) -> dict[str, Any]:
        return await self._post_research(
            "/web/deep-research",
            {
                "model": LLMGATEWAY_WEB_DEEP_RESEARCH_MODEL,
                "query": query,
                "max_words": max_words,
                "breadth": breadth,
                "depth": depth,
                "concurrency": concurrency,
                "language": language,
                "format": "markdown",
            },
            "web_deep_research",
        )

    async def image_edit(
        self,
        prompt: str,
        images: list[str | dict[str, Any]],
        *,
        model: str,
    ) -> dict[str, Any]:
        return await self.post_json(
            "/images/edits",
            {
                "model": model,
                "prompt": prompt,
                "images": images,
            },
            timeout=self._endpoint_timeout("image_edit"),
        )

    async def audio_voices(self, model: str | None = None) -> Any:
        params = {"model": model} if model else None
        return await self.get_json("/audio/voices", params=params, timeout=self._endpoint_timeout("audio_voices"))

    async def image_edit_file(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        model: str,
        filename: str = "source.png",
        content_type: str = "image/png",
    ) -> dict[str, Any]:
        return await self.post_multipart(
            "/images/edits",
            data={
                "model": model,
                "prompt": prompt,
            },
            files=[("image", (filename, image_bytes, content_type))],
            timeout=self._endpoint_timeout("image_edit_file"),
        )

    async def pdf_job_create(
        self,
        pdf_bytes: bytes,
        *,
        filename: str,
        max_pages: int | None = None,
    ) -> dict[str, Any]:
        data = {"model": LLMGATEWAY_PDF_MODEL, "output": "md", "md_images": "false"}
        if max_pages is not None:
            data["max_pages"] = str(max_pages)
        return await self.post_multipart(
            "/pdf/jobs",
            data=data,
            files=[("file", (filename, pdf_bytes, "application/pdf"))],
            timeout=self._endpoint_timeout("pdf"),
        )

    async def pdf_job_status(self, job_id: str) -> dict[str, Any]:
        return await self.get_json(f"/pdf/jobs/{job_id}", params={"model": LLMGATEWAY_PDF_MODEL})

    async def pdf_job_result(self, job_id: str) -> dict[str, Any]:
        return await self.get_json(
            f"/pdf/jobs/{job_id}/result",
            params={"model": LLMGATEWAY_PDF_MODEL},
            timeout=self._endpoint_timeout("pdf"),
        )


def cleanup_temp_images(
    *,
    max_age_seconds: float | None = None,
    max_files: int | None = None,
    remove_all: bool = False,
    remove_dir: bool = False,
    exclude: set[Path] | None = None,
) -> int:
    global _IMAGE_OUTPUT_DIR
    output_dir = _IMAGE_OUTPUT_DIR
    if output_dir is None or not output_dir.is_dir():
        return 0

    ttl = (
        _env_float("LLMGATEWAY_IMAGE_TTL_SECONDS", DEFAULT_IMAGE_TTL_SECONDS, minimum=0.0)
        if max_age_seconds is None
        else _validate_non_negative_float("max_age_seconds", max_age_seconds)
    )
    limit = (
        _env_int("LLMGATEWAY_IMAGE_MAX_FILES", DEFAULT_IMAGE_MAX_FILES, minimum=0)
        if max_files is None
        else _validate_non_negative_int("max_files", max_files)
    )

    excluded: set[Path] = set()
    if exclude:
        for item in exclude:
            item_path = Path(item)
            excluded.add(item_path)
            try:
                excluded.add(item_path.resolve())
            except OSError:
                pass

    def _is_excluded(path: Path) -> bool:
        if not excluded:
            return False
        if path in excluded:
            return True
        try:
            return path.resolve() in excluded
        except OSError:
            return False

    try:
        children = list(output_dir.iterdir())
    except OSError:
        return 0

    entries: list[tuple[Path, float]] = []
    for child in children:
        try:
            if not child.is_file():
                continue
            mtime = child.stat().st_mtime
        except OSError:
            continue
        entries.append((child, mtime))

    removed = 0
    if remove_all:
        for path, _ in entries:
            if _is_excluded(path):
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    else:
        now = time.time()
        remaining: list[tuple[Path, float]] = []
        for path, mtime in entries:
            if not _is_excluded(path) and (now - mtime) > ttl:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
            else:
                remaining.append((path, mtime))

        if len(remaining) > limit:
            remaining.sort(key=lambda item: (item[1], str(item[0])))
            excess = len(remaining) - limit
            for path, _ in remaining:
                if excess <= 0:
                    break
                if _is_excluded(path):
                    continue
                try:
                    path.unlink()
                    removed += 1
                    excess -= 1
                except OSError:
                    pass

    if remove_dir:
        try:
            output_dir.rmdir()
            _IMAGE_OUTPUT_DIR = None
        except OSError:
            pass

    return removed


def _write_base64_image(encoded: str, suffix: str) -> str:
    global _IMAGE_OUTPUT_DIR
    if _IMAGE_OUTPUT_DIR is None or not _IMAGE_OUTPUT_DIR.is_dir():
        _IMAGE_OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="llmgateway_images_"))
    output_dir = _IMAGE_OUTPUT_DIR
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    output_path = output_dir / f"{uuid4().hex}{suffix}"
    output_path.write_bytes(base64.b64decode("".join(encoded.split()), validate=True))
    cleanup_temp_images(exclude={output_path})
    return str(output_path)


def _data_image_url_to_path(value: str) -> str | None:
    data_url = value.strip()
    if not data_url.lower().startswith("data:image/"):
        return None
    header, separator, encoded = data_url.partition(",")
    if not separator or ";base64" not in header.lower():
        return None
    mime_type = header[5:].split(";", 1)[0]
    suffix = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }.get(mime_type.lower(), ".png")
    return _write_base64_image(encoded, suffix)


def extract_image_result(response: Any) -> tuple[str, str]:
    data = response.get("data") if isinstance(response, dict) else getattr(response, "data", None)
    if not data:
        raise LLMGatewayError("Image response contains no data.")

    first = data[0]
    url = first.get("url") if isinstance(first, dict) else getattr(first, "url", None)
    if url:
        data_url_path = _data_image_url_to_path(str(url))
        if data_url_path:
            return data_url_path, "path"
        return str(url), "url"

    b64_json = first.get("b64_json") if isinstance(first, dict) else getattr(first, "b64_json", None)
    if not b64_json:
        raise LLMGatewayError("Image response contains neither url nor b64_json.")

    return _write_base64_image(str(b64_json), ".png"), "path"
