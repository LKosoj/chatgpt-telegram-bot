from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List

from ...artifact_paths import is_deliverable
from ...chat_response_utils import strip_pua_citation_markers
from ...session_files import resolve_effective_session_id, resolve_session_file_path
from ...utils import compute_scope_key, compute_session_scope_key


class _DeliveryMixin:
    """Final user delivery, artifact path validation/normalization, and dedup."""

    # Предоставляют класс плагина и другие его части:
    DELIVERY_DEDUP_WINDOW_SECONDS: Any
    DELIVERY_MAX_ARTIFACT_BYTES: Any
    _delivery_plan_error: Any
    _recent_deliveries: Any
    _state_lock: Any
    active_skills: Any
    plugin_id: Any
    storage_root: Any

    async def _deliver_to_user(self, helper, *, request_context=None, **kwargs) -> Dict:
        text_raw = kwargs.get("text")
        final_text = "" if text_raw is None else strip_pua_citation_markers(str(text_raw)).strip()
        status = str(kwargs.get("status") or "completed").strip().lower()
        if status not in {"completed", "blocked"}:
            return {"success": False, "error": "deliver_to_user status must be completed or blocked"}
        verification_summary = str(kwargs.get("verification_summary") or "").strip()
        blocked_reason = str(kwargs.get("blocked_reason") or "").strip()
        if status == "blocked" and not blocked_reason:
            return {"success": False, "error": "deliver_to_user blocked status requires blocked_reason"}
        if status == "blocked" and not final_text and blocked_reason:
            final_text = blocked_reason
        scope = compute_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"))
        plan_scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        plan_error = await asyncio.to_thread(
            self._delivery_plan_error, plan_scope, status, verification_summary
        )
        if plan_error:
            return {"success": False, "error": plan_error}
        chat_id = kwargs.get("chat_id")
        session_id = await resolve_effective_session_id(
            helper,
            request_context=request_context,
            kwargs_session_id=kwargs.get("session_id"),
            chat_id=chat_id,
        )
        try:
            resolved_artifacts = await self._resolve_delivery_artifact_refs(
                kwargs.get("artifacts"),
                helper=helper,
                session_id=session_id,
                chat_id=chat_id,
            )
        except FileNotFoundError as exc:
            return {"success": False, "error": str(exc)}
        artifact_items, error = self._normalize_delivery_artifacts(
            resolved_artifacts, scope=scope, storage_root=self.storage_root, session_id=session_id,
        )
        if error:
            return {"success": False, "error": error}
        if not final_text and not artifact_items:
            return {
                "success": False,
                "error": "deliver_to_user requires at least one of text or artifacts",
            }

        now = time.monotonic()
        self._evict_stale_deliveries(now)
        dedup_key = self._delivery_dedup_key(kwargs, request_context)
        last_delivery_at = self._recent_deliveries.get(dedup_key) if dedup_key else None
        if last_delivery_at is not None and (now - last_delivery_at) < self.DELIVERY_DEDUP_WINDOW_SECONDS:
            logging.warning(
                "deliver_to_user duplicate suppressed scope=%s dedup_key=%s elapsed=%.1fs",
                scope, dedup_key, now - last_delivery_at,
            )
            return {
                "success": True,
                "skipped": True,
                "reason": "Already delivered to user in this turn; do not call deliver_to_user again.",
            }

        cleanup_skills = self._cleanup_directives_for_active_skills(helper, kwargs)
        logging.info(
            "deliver_to_user text_chars=%s artifacts=%s cleanup_skills=%s chat_id=%s user_id=%s",
            len(final_text),
            len(artifact_items),
            len(cleanup_skills),
            kwargs.get("chat_id"),
            kwargs.get("user_id"),
        )
        direct_result: Dict[str, Any] = {
            "kind": "final",
            "format": "mixed",
            "defer": False,
            "status": status,
            "text": final_text,
            "artifacts": artifact_items,
        }
        if verification_summary:
            direct_result["verification_summary"] = verification_summary
        if blocked_reason:
            direct_result["blocked_reason"] = blocked_reason
        if cleanup_skills:
            direct_result["cleanup_skills"] = cleanup_skills
        if dedup_key:
            self._recent_deliveries[dedup_key] = now
        return {
            "success": True,
            "text_chars": len(final_text),
            "artifacts_count": len(artifact_items),
            "direct_result": direct_result,
        }

    def _evict_stale_deliveries(self, now: float) -> None:
        # TTL-эвикция: выкидываем записи старше окна дедупликации, чтобы словарь не рос неограниченно
        window = self.DELIVERY_DEDUP_WINDOW_SECONDS
        self._recent_deliveries = {
            k: ts for k, ts in self._recent_deliveries.items()
            if now - ts <= window
        }

    @staticmethod
    def _delivery_dedup_key(kwargs: Dict[str, Any], request_context=None) -> str | None:
        request_id = getattr(request_context, "request_id", None) if request_context is not None else None
        if request_id:
            return f"request:{request_id}"
        message_id = kwargs.get("message_id")
        chat_id = kwargs.get("chat_id")
        if chat_id is not None and message_id is not None:
            return f"message:{chat_id}:{message_id}"
        return None

    def _cleanup_directives_for_active_skills(self, helper, kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        with self._state_lock:
            scope_state = dict((self.active_skills or {}).get(scope) or {})
        plugin_id = self.plugin_id
        return [
            {"plugin_id": plugin_id, "scope": scope, "skill_id": skill_id}
            for skill_id in scope_state
        ]

    @staticmethod
    def _extract_short_id_ref(raw_ref: str) -> str | None:
        text = raw_ref.strip()
        if len(text) >= 2 and text[0] in {"f", "F"} and text[1:].isdigit():
            return f"F{int(text[1:])}"
        return None

    async def _resolve_delivery_artifact_refs(
        self,
        artifacts: Any,
        *,
        helper: Any,
        session_id: str | None = None,
        chat_id: int | None = None,
    ) -> Any:
        if artifacts is None:
            return None
        if isinstance(artifacts, str):
            text = artifacts.strip()
            if not text:
                return artifacts
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = text
            if isinstance(parsed, str):
                short_id = self._extract_short_id_ref(parsed)
                resolved = await resolve_session_file_path(
                    helper,
                    parsed,
                    session_id=session_id,
                    chat_id=chat_id,
                    storage_root=self.storage_root,
                )
                item: Dict[str, Any] = {"file_path": resolved}
                if short_id:
                    item["session_file_short_id"] = short_id
                return [item]
            if not isinstance(parsed, list):
                return parsed
            artifacts = parsed
        if not isinstance(artifacts, list):
            return artifacts

        resolved_list: List[Any] = []
        for entry in artifacts:
            if isinstance(entry, str):
                short_id = self._extract_short_id_ref(entry)
                resolved_path = await resolve_session_file_path(
                    helper,
                    entry,
                    session_id=session_id,
                    chat_id=chat_id,
                    storage_root=self.storage_root,
                )
                if short_id:
                    resolved_list.append(
                        {"file_path": resolved_path, "session_file_short_id": short_id}
                    )
                else:
                    resolved_list.append(resolved_path)
            elif isinstance(entry, dict):
                raw_path = entry.get("file_path")
                if raw_path is None and "path" in entry:
                    raw_path = entry.get("path")
                if isinstance(raw_path, str) and raw_path.strip():
                    short_id = self._extract_short_id_ref(raw_path)
                    resolved_path = await resolve_session_file_path(
                        helper,
                        raw_path,
                        session_id=session_id,
                        chat_id=chat_id,
                        storage_root=self.storage_root,
                    )
                    updated = dict(entry)
                    updated["file_path"] = resolved_path
                    if short_id and not updated.get("session_file_short_id"):
                        updated["session_file_short_id"] = short_id
                    resolved_list.append(updated)
                else:
                    resolved_list.append(entry)
            else:
                resolved_list.append(entry)
        return resolved_list

    @classmethod
    def _normalize_delivery_artifacts(
        cls,
        artifacts: Any,
        *,
        scope: str,
        storage_root: str | None = None,
        session_id: str | None = None,
    ) -> tuple[List[Dict[str, Any]], str | None]:
        if artifacts is None:
            return [], None
        if isinstance(artifacts, str):
            text = artifacts.strip()
            if not text:
                return [], None
            try:
                artifacts = json.loads(text)
            except json.JSONDecodeError:
                artifacts = [{"file_path": text}]
        if not isinstance(artifacts, list):
            return [], "artifacts must be a list"

        items: List[Dict[str, Any]] = []
        for entry in artifacts:
            caption: str | None = None
            file_path: Any = None
            session_file_short_id: str | None = None
            if isinstance(entry, str):
                file_path = entry
            elif isinstance(entry, dict):
                file_path = entry.get("file_path")
                raw_caption = entry.get("caption")
                if raw_caption is not None:
                    caption = str(raw_caption).strip() or None
                raw_short_id = entry.get("session_file_short_id")
                if isinstance(raw_short_id, str) and raw_short_id.strip():
                    session_file_short_id = raw_short_id.strip()
            else:
                return [], "Each artifact must be an object with file_path or a path string"
            if not isinstance(file_path, str) or not file_path.strip():
                return [], "Artifact file_path is required"

            resolved = os.path.realpath(os.path.expanduser(file_path))
            if not os.path.exists(resolved):
                return [], f"Artifact file '{file_path}' does not exist"
            if not os.path.isfile(resolved):
                return [], f"Artifact path '{file_path}' is not a file"
            allowed, reason = is_deliverable(
                resolved, scope=scope, storage_root=storage_root, session_id=session_id
            )
            if not allowed:
                return [], f"Artifact path '{file_path}' is outside allowed delivery locations ({reason})"
            try:
                file_size = os.path.getsize(resolved)
            except OSError as exc:
                return [], f"Failed to stat artifact '{file_path}': {exc}"
            if file_size <= 0:
                return [], f"Artifact file '{file_path}' is empty"
            if file_size > cls.DELIVERY_MAX_ARTIFACT_BYTES:
                limit_mb = cls.DELIVERY_MAX_ARTIFACT_BYTES // (1024 * 1024)
                actual_mb = file_size / (1024 * 1024)
                return [], (
                    f"Artifact '{file_path}' is {actual_mb:.1f} MB which exceeds the "
                    f"Telegram delivery limit of {limit_mb} MB"
                )

            artifact: Dict[str, Any] = {
                "kind": "file",
                "format": "path",
                "value": resolved,
                "file_size": file_size,
            }
            if caption:
                artifact["caption"] = caption
            if session_file_short_id:
                artifact["session_file_short_id"] = session_file_short_id
            items.append(artifact)
        return items, None

