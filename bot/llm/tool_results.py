from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ..context_compaction import COMPACTED_TOOL_OUTPUT_PREFIX
from ..tool_result import artifact_entries_from_tool_response, tool_result_content

logger = logging.getLogger(__name__)

TOOL_RESULTS_KEEP_FULL = 5
TOOL_RESULT_SUMMARY_CHARS = 240
TOOL_RESULT_MAX_CHARS = 120000
TOOL_RESULT_OVERFLOW_MAX_BYTES = 5 * 1024 * 1024
TOOL_RESULT_OVERFLOW_MAX_FILES = 100
TOOL_RESULT_OVERFLOW_MAX_AGE_SECONDS = 24 * 3600


def _prune_tool_overflow_dir(overflow_dir: Path) -> None:
    """Opportunistically prune stale or excess tool-output overflow files."""
    try:
        now = time.time()
        entries: list[tuple[float, Path]] = []
        for entry in overflow_dir.iterdir():
            try:
                if not entry.is_file():
                    continue
                mtime = entry.stat().st_mtime
                if now - mtime > TOOL_RESULT_OVERFLOW_MAX_AGE_SECONDS:
                    entry.unlink(missing_ok=True)
                else:
                    entries.append((mtime, entry))
            except OSError:
                continue
        if len(entries) > TOOL_RESULT_OVERFLOW_MAX_FILES:
            entries.sort(key=lambda item: (item[0], item[1].name))
            remaining = len(entries)
            for _mtime, old_entry in entries:
                if remaining <= TOOL_RESULT_OVERFLOW_MAX_FILES:
                    break
                try:
                    old_entry.unlink(missing_ok=True)
                    remaining -= 1
                except OSError:
                    continue
    except Exception:
        pass


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


class ToolResultsMixin:
    """Результаты инструментов: сжатие, обрезка и сохранение длинного вывода в файл."""

    # Предоставляют OpenAIHelper и другие его части:
    conversations: Any

    def _uses_structured_tool_history(self, model_to_use: str) -> bool:
        return bool(model_to_use and str(model_to_use).strip())

    @staticmethod
    def _tool_arguments_for_history(arguments: Any) -> str:
        if isinstance(arguments, str):
            if not arguments.strip():
                return "{}"
            try:
                parsed = json.loads(arguments, parse_constant=_reject_json_constant)
            except (TypeError, ValueError):
                return "{}"
            return arguments if isinstance(parsed, dict) else "{}"
        if isinstance(arguments, dict):
            try:
                return json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                return "{}"
        return "{}"

    def _tool_result_content(self, content: Any) -> str:
        return tool_result_content(content)

    @staticmethod
    def _compact_text_preview(value: Any, limit: int = TOOL_RESULT_SUMMARY_CHARS) -> str:
        text = str(value or "").strip().replace("\r", " ").replace("\n", " ")
        if len(text) <= limit:
            return text
        omitted = len(text) - limit
        return text[:limit].rstrip() + f"...[truncated {omitted} chars]"

    @staticmethod
    def _json_payload(value: str) -> Any | None:
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _tool_result_summary(cls, payload: Any, raw_content: str) -> str:
        if isinstance(payload, dict):
            if payload.get("error"):
                return "error: " + cls._compact_text_preview(payload.get("error"))
            if payload.get("success") is False:
                detail = (
                    payload.get("message")
                    or payload.get("summary")
                    or payload.get("detail")
                    or payload.get("result")
                )
                if not detail:
                    preserved = payload.get("preserved")
                    if isinstance(preserved, dict):
                        detail = preserved.get("message") or preserved.get("status")
                detail = detail or "success=false"
                return "success=false: " + cls._compact_text_preview(detail)

            direct_result = payload.get("direct_result")
            if isinstance(direct_result, dict):
                kind = direct_result.get("kind")
                value = (
                    direct_result.get("text")
                    or direct_result.get("value")
                    or direct_result.get("file_path")
                    or direct_result.get("url")
                    or direct_result.get("caption")
                )
                if value:
                    prefix = f"direct_result {kind}: " if kind else "direct_result: "
                    return prefix + cls._compact_text_preview(value)
                if kind:
                    return f"direct_result {kind}"

            for key in ("summary", "message", "result", "output", "text", "stdout", "stderr"):
                value = payload.get(key)
                if value:
                    return f"{key}: " + cls._compact_text_preview(value)

            if payload.get("truncated"):
                preserved = payload.get("preserved")
                if isinstance(preserved, dict) and preserved.get("message"):
                    return "message: " + cls._compact_text_preview(preserved["message"])
                if payload.get("note"):
                    return cls._compact_text_preview(payload["note"])

            keys = ", ".join(sorted(str(key) for key in payload.keys())[:8])
            return f"JSON result with keys: {keys}" if keys else "JSON object result"

        if isinstance(payload, list):
            return f"JSON list result with {len(payload)} item(s)"

        return cls._compact_text_preview(raw_content)

    @staticmethod
    def _tool_result_paths(tool_name: str, content: str) -> list[str]:
        paths = []
        seen = set()

        def add_path(value: Any) -> None:
            if not isinstance(value, str):
                return
            path = value.strip()
            if path and os.path.isabs(path) and path not in seen:
                paths.append(path)
                seen.add(path)

        for entry in artifact_entries_from_tool_response(tool_name, content):
            add_path(entry.get("path"))
        def scan_dict(mapping: dict[str, Any]) -> None:
            for key in ("path", "file_path", "value", "output_path", "artifact_path", "overflow_path"):
                add_path(mapping.get(key))
            for key in ("paths", "artifact_paths"):
                values = mapping.get(key)
                if isinstance(values, list):
                    for value in values:
                        add_path(value)

        payload = ToolResultsMixin._json_payload(content)
        if isinstance(payload, dict):
            scan_dict(payload)
            preserved = payload.get("preserved")
            if isinstance(preserved, dict):
                scan_dict(preserved)
        return paths

    def _resolve_plugin_for_function(self, function_name: str) -> tuple[str, Any | None]:
        name = str(function_name or "")
        prefix = name.split(".", 1)[0] if name else ""
        pm = getattr(self, "plugin_manager", None)
        if pm is None:
            return prefix, None
        get_plugin = getattr(pm, "get_plugin", None)
        if not callable(get_plugin):
            return prefix, None
        plugin = None
        if prefix:
            try:
                plugin = get_plugin(prefix)
            except Exception:
                plugin = None
        if plugin is not None:
            return prefix, plugin
        get_name = getattr(pm, "get_plugin_name_by_function_name", None)
        if callable(get_name):
            try:
                resolved_name = get_name(name)
            except Exception:
                resolved_name = None
            if resolved_name:
                try:
                    plugin = get_plugin(resolved_name)
                except Exception:
                    plugin = None
                if plugin is not None:
                    return str(resolved_name), plugin
        return prefix, None

    @staticmethod
    def _is_output_cap_exempt(plugin: Any | None, function_name: str) -> bool:
        if plugin is None:
            return False
        checker = getattr(plugin, "is_output_cap_exempt", None)
        if callable(checker):
            try:
                return bool(checker(function_name))
            except Exception:
                return False
        exempt = getattr(plugin, "output_cap_exempt_functions", None)
        if not exempt:
            return False
        name = str(function_name or "")
        short_name = name.split(".", 1)[1] if "." in name else name
        try:
            return short_name in exempt or name in exempt
        except TypeError:
            return False

    def _save_tool_output_overflow(
        self,
        function_name: str,
        content: str,
        *,
        is_json: bool,
        chat_id: Any = None,
    ) -> str | None:
        config = getattr(self, "config", None)
        if not isinstance(config, dict):
            config = {}
        if not config.get("tool_result_overflow_enabled", True):
            return None

        pm = getattr(self, "plugin_manager", None)
        pm_storage_root = getattr(pm, "storage_root", None) if pm is not None else None
        if config.get("tool_result_overflow_dir"):
            overflow_dir = Path(str(config["tool_result_overflow_dir"]))
        elif pm_storage_root:
            overflow_dir = Path(str(pm_storage_root)) / "tool_overflow"
        elif config.get("plugin_storage_root"):
            overflow_dir = Path(str(config["plugin_storage_root"])) / "tool_overflow"
        else:
            overflow_dir = Path(tempfile.gettempdir()) / "chatgpt_bot_tool_overflow"

        if chat_id is not None:
            safe_chat_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(chat_id)).strip("._") or "chat"
            safe_chat_id = safe_chat_id[:64]
            overflow_dir = overflow_dir / safe_chat_id

        sanitized_fn = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(function_name or "tool")).strip("._") or "tool"
        sanitized_fn = sanitized_fn[:48]
        ext = "json" if is_json else "txt"
        epoch_ms = int(time.time() * 1000)
        filename = f"{epoch_ms}_{sanitized_fn}_{uuid.uuid4().hex[:8]}.{ext}"

        raw_bytes = content.encode("utf-8", errors="replace")
        if len(raw_bytes) > TOOL_RESULT_OVERFLOW_MAX_BYTES:
            raw_bytes = raw_bytes[:TOOL_RESULT_OVERFLOW_MAX_BYTES].decode("utf-8", errors="ignore").encode("utf-8")

        try:
            overflow_dir = overflow_dir.resolve()
            overflow_dir.mkdir(parents=True, exist_ok=True)
            file_path = overflow_dir / filename
            file_path.write_bytes(raw_bytes)
        except OSError as exc:
            logger.warning(
                "Failed to save tool output overflow function_name=%s error=%s",
                function_name,
                type(exc).__name__,
            )
            return None

        # Opportunistically prune stale or excess overflow files off the event loop when async.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _prune_tool_overflow_dir(overflow_dir)
        else:
            loop.run_in_executor(None, _prune_tool_overflow_dir, overflow_dir)

        return str(file_path)

    @staticmethod
    def _build_head_tail_preview(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        if len(text) <= budget:
            return text
        sep = "\n... [truncated] ...\n"
        if budget <= len(sep) + 4:
            return text[:budget]
        avail = budget - len(sep)
        tail_len = min(avail // 5, 2000)
        head_len = avail - tail_len
        if tail_len > 0:
            return text[:head_len] + sep + text[-tail_len:]
        return text[:head_len]

    @classmethod
    def _fit_json_envelope(
        cls,
        envelope: dict[str, Any],
        preview_source: str,
        max_chars: int,
        original_chars: int,
    ) -> str:
        def dumps(obj: dict[str, Any]) -> str:
            return json.dumps(obj, ensure_ascii=False)

        candidate = dict(envelope)
        candidate.pop("preview", None)
        base = dumps(candidate)

        if len(base) <= max_chars:
            room = max_chars - len(base)
            with_empty = dict(candidate)
            with_empty["preview"] = ""
            if len(dumps(with_empty)) <= max_chars and room > 16:
                lo, hi = 1, min(len(preview_source), room)
                best = base
                while lo <= hi:
                    mid = (lo + hi) // 2
                    trial = dict(candidate)
                    trial["preview"] = cls._build_head_tail_preview(preview_source, mid)
                    serialized = dumps(trial)
                    if len(serialized) <= max_chars:
                        best = serialized
                        lo = mid + 1
                    else:
                        hi = mid - 1
                return best
            return base

        for drop_key in ("note", "preserved", "original_keys"):
            if drop_key in candidate:
                candidate.pop(drop_key, None)
                serialized = dumps(candidate)
                if len(serialized) <= max_chars:
                    return serialized

        if "error" in candidate and isinstance(candidate["error"], str):
            err_text = candidate["error"]
            without_err = dict(candidate)
            without_err.pop("error", None)
            if len(dumps(without_err)) <= max_chars:
                lo, hi = 0, len(err_text)
                best = dumps(without_err)
                while lo <= hi:
                    mid = (lo + hi) // 2
                    trial = dict(without_err)
                    if mid > 0:
                        trial["error"] = err_text[:mid]
                    serialized = dumps(trial)
                    if len(serialized) <= max_chars:
                        best = serialized
                        lo = mid + 1
                    else:
                        hi = mid - 1
                return best
            candidate = without_err

        for drop_key in ("overflow_path", "original_type", "original_items", "success", "ok"):
            if drop_key in candidate:
                candidate.pop(drop_key, None)
                serialized = dumps(candidate)
                if len(serialized) <= max_chars:
                    return serialized

        minimal = dumps({"truncated": True, "original_chars": original_chars})
        if len(minimal) <= max_chars:
            return minimal
        tiny = dumps({"truncated": True})
        if len(tiny) <= max_chars:
            return tiny
        return "{}" if max_chars >= 2 else ""

    def _cap_tool_result_content(
        self,
        function_name: str,
        content: str,
        *,
        plugin: Any | None,
        chat_id: Any = None,
    ) -> str:
        config = getattr(self, "config", None)
        if not isinstance(config, dict):
            config = {}
        raw_max_chars = config.get("tool_result_max_chars", TOOL_RESULT_MAX_CHARS)
        if isinstance(raw_max_chars, bool):
            max_chars = TOOL_RESULT_MAX_CHARS
        else:
            try:
                max_chars = int(raw_max_chars)
            except (TypeError, ValueError):
                max_chars = TOOL_RESULT_MAX_CHARS

        if max_chars <= 0 or len(content) <= max_chars or self._is_output_cap_exempt(plugin, function_name):
            return content

        payload = self._json_payload(content)
        is_json = isinstance(payload, (dict, list))
        overflow_path = self._save_tool_output_overflow(
            function_name, content, is_json=is_json, chat_id=chat_id
        )

        note = (
            f"Tool output truncated ({len(content)} chars). Full output saved to {overflow_path}."
            if overflow_path
            else f"Tool output truncated ({len(content)} chars)."
        )

        if isinstance(payload, dict):
            envelope: dict[str, Any] = {
                "truncated": True,
                "original_chars": len(content),
                "original_keys": [str(k) for k in list(payload.keys())[:25]],
            }
            if overflow_path:
                envelope["overflow_path"] = overflow_path
            err_val = payload.get("error")
            if err_val:
                err_str = (
                    err_val
                    if isinstance(err_val, str)
                    else json.dumps(err_val, ensure_ascii=False, default=str)
                )
                if len(err_str) > 1000:
                    err_str = err_str[:1000] + "..."
                envelope["error"] = err_str
            if payload.get("success") is False:
                envelope["success"] = False
            if payload.get("ok") is False:
                envelope["ok"] = False

            preserved: dict[str, Any] = {}
            preserve_keys = (
                "status",
                "message",
                "exit_code",
                "returncode",
                "command",
                "url",
                "title",
                "path",
                "file_path",
                "output_path",
                "artifact_path",
                "paths",
                "artifact_paths",
            )
            for key in preserve_keys:
                if key not in payload:
                    continue
                val = payload[key]
                if val is None or isinstance(val, (bool, int, float)):
                    preserved[key] = val
                elif isinstance(val, str):
                    preserved[key] = val if len(val) <= 300 else val[:300] + "..."
                elif key in ("paths", "artifact_paths") and isinstance(val, list):
                    kept = [
                        item if len(item) <= 300 else item[:300] + "..."
                        for item in val[:20]
                        if isinstance(item, str)
                    ]
                    if kept:
                        preserved[key] = kept
            if preserved:
                envelope["preserved"] = preserved
            envelope["note"] = note
            capped = self._fit_json_envelope(envelope, content, max_chars, len(content))
        elif isinstance(payload, list):
            envelope = {
                "truncated": True,
                "original_type": "list",
                "original_items": len(payload),
                "original_chars": len(content),
            }
            if overflow_path:
                envelope["overflow_path"] = overflow_path
            envelope["note"] = note
            capped = self._fit_json_envelope(envelope, content, max_chars, len(content))
        else:
            notice = (
                f"\n... [tool output truncated: {len(content)} chars total; full output saved to {overflow_path}] ...\n"
                if overflow_path
                else f"\n... [tool output truncated: {len(content)} chars total] ...\n"
            )
            if len(notice) >= max_chars:
                notice = "\n...[truncated]...\n"
            if len(notice) >= max_chars:
                capped = content[:max_chars]
            else:
                avail = max_chars - len(notice)
                tail_len = min(avail // 5, 2000)
                head_len = avail - tail_len
                capped = (
                    content[:head_len] + notice + content[-tail_len:]
                    if tail_len > 0
                    else content[:head_len] + notice
                )

        logger.info(
            "Tool output capped function_name=%s original_chars=%d capped_chars=%d overflow_saved=%s",
            function_name,
            len(content),
            len(capped),
            bool(overflow_path),
        )
        return capped

    def _compact_tool_message_content(self, message: dict[str, Any]) -> str:
        content = self._tool_result_content(message.get("content", ""))
        if isinstance(content, str) and content.startswith(COMPACTED_TOOL_OUTPUT_PREFIX):
            return content
        payload = self._json_payload(content)
        if isinstance(payload, dict) and payload.get("result") == "compacted_tool_result":
            return content

        tool_name = str(message.get("name") or message.get("tool_call_id") or "tool")
        paths = self._tool_result_paths(tool_name, content)
        counts = {"content_chars": len(content)}
        if isinstance(payload, dict):
            counts["json_keys"] = len(payload)
        elif isinstance(payload, list):
            counts["items"] = len(payload)
        if paths:
            counts["paths"] = len(paths)

        compact = {
            "result": "compacted_tool_result",
            "summary": self._tool_result_summary(payload, content),
            "paths": paths,
            "counts": counts,
        }
        return json.dumps(compact, ensure_ascii=False)

    def _compact_old_tool_results_history(self, state_key) -> None:
        messages = self.conversations.get(state_key)
        if not isinstance(messages, list):
            return

        tool_indexes = [
            index for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "tool"
        ]
        if len(tool_indexes) <= TOOL_RESULTS_KEEP_FULL:
            return

        compact_indexes = set(tool_indexes[:-TOOL_RESULTS_KEEP_FULL])
        compacted = list(messages)
        changed = False
        for index in compact_indexes:
            original = messages[index]
            message = dict(original)
            content = self._compact_tool_message_content(message)
            if message.get("content") != content:
                message["content"] = content
                compacted[index] = message
                changed = True

        if changed:
            self.conversations[state_key] = compacted
