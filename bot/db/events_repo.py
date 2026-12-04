"""Repository mixin for ``tool_call_events`` telemetry and retention."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger("bot.database")


class EventsRepositoryMixin:
    """Tool-call telemetry event persistence and retention cleanup."""

    def record_tool_call_event(
        self,
        *,
        function_name: str,
        plugin_name: str | None = None,
        status: str,
        duration_ms: int = 0,
        error: str | None = None,
        direct_result: bool = False,
        chat_id: int | str | None = None,
        user_id: int | str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Persist one tool-call telemetry event."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO tool_call_events
                    (request_id, chat_id, user_id, plugin_name, function_name, status, duration_ms, error, direct_result)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        str(chat_id) if chat_id is not None else None,
                        str(user_id) if user_id is not None else None,
                        plugin_name,
                        function_name,
                        status,
                        int(duration_ms),
                        error,
                        1 if direct_result else 0,
                    ),
                )
        except Exception as e:
            logger.error(f"Error recording tool call event: {e}", exc_info=True)
            raise

    def list_tool_call_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent tool-call telemetry events."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT request_id, chat_id, user_id, plugin_name, function_name,
                           status, duration_ms, error, direct_result, created_at
                    FROM tool_call_events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                return [
                    {
                        "request_id": row["request_id"],
                        "chat_id": row["chat_id"],
                        "user_id": row["user_id"],
                        "plugin_name": row["plugin_name"],
                        "function_name": row["function_name"],
                        "status": row["status"],
                        "duration_ms": int(row["duration_ms"]),
                        "error": row["error"],
                        "direct_result": bool(row["direct_result"]),
                        "created_at": row["created_at"],
                    }
                    for row in cursor.fetchall()
                ]
        except Exception as e:
            logger.error(f"Error listing tool call events: {e}", exc_info=True)
            raise

    def prune_tool_call_events(self, days: int = 30) -> int:
        """Delete tool-call telemetry older than ``days`` and return rowcount."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    DELETE FROM tool_call_events
                    WHERE created_at < datetime('now', '-' || ? || ' days')
                    """,
                    (int(days),),
                )
                return cursor.rowcount
        except Exception as e:
            logger.error(f"Error pruning tool call events: {e}", exc_info=True)
            raise

    async def record_tool_call_event_async(self, **kwargs: Any) -> None:
        return await self._run_db_method("record_tool_call_event", **kwargs)  # type: ignore[attr-defined]

    async def list_tool_call_events_async(self, limit: int = 50) -> List[Dict[str, Any]]:
        return await self._run_db_method("list_tool_call_events", limit)  # type: ignore[attr-defined]

    async def prune_tool_call_events_async(self, days: int = 30) -> int:
        return await self._run_db_method("prune_tool_call_events", days)  # type: ignore[attr-defined]
