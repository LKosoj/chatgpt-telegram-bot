"""Копия запусков субагентов и их групп в SQLite.

Реестр в памяти синхронный, а ``DbHandle`` асинхронный, поэтому все записи идут через
одну очередь: снимок делается в момент события, а одна задача пишет их по порядку.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

READ_RETENTION_SECONDS = 2 * 86400
UNREAD_RETENTION_SECONDS = 7 * 86400
PURGE_INTERVAL_SECONDS = 3600
INTERRUPTED_BY_RESTART = "Interrupted by bot restart"

SCHEMA = [
    """
        CREATE TABLE IF NOT EXISTS agent_subagent_groups (
            group_id TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            chat_id INTEGER,
            user_id INTEGER,
            session_id TEXT,
            message_thread_id INTEGER,
            reply_to_message_id INTEGER,
            status TEXT NOT NULL,
            token_budget INTEGER,
            tokens_used INTEGER NOT NULL DEFAULT 0,
            stop_on_error TEXT NOT NULL DEFAULT 'critical',
            background INTEGER NOT NULL DEFAULT 0,
            total INTEGER NOT NULL DEFAULT 0,
            notified INTEGER NOT NULL DEFAULT 0,
            stopped_reason TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            finished_at REAL
        )
    """,
    """
        CREATE INDEX IF NOT EXISTS idx_agent_subagent_groups_scope
        ON agent_subagent_groups(scope)
    """,
    """
        CREATE TABLE IF NOT EXISTS agent_subagent_runs (
            run_id TEXT PRIMARY KEY,
            group_id TEXT,
            position INTEGER NOT NULL DEFAULT 0,
            scope TEXT NOT NULL,
            chat_id INTEGER,
            user_id INTEGER,
            session_id TEXT,
            subagent_id TEXT NOT NULL,
            role TEXT NOT NULL,
            task TEXT NOT NULL,
            model TEXT,
            background INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            rounds_used INTEGER NOT NULL DEFAULT 0,
            max_rounds INTEGER NOT NULL DEFAULT 0,
            result TEXT,
            error TEXT,
            published TEXT NOT NULL DEFAULT '[]',
            partial_artifacts TEXT NOT NULL DEFAULT '[]',
            executed_checks TEXT NOT NULL DEFAULT '[]',
            settings TEXT,
            transcript TEXT,
            unacknowledged INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            started_at REAL,
            updated_at REAL NOT NULL,
            finished_at REAL,
            duration_ms INTEGER
        )
    """,
    """
        CREATE INDEX IF NOT EXISTS idx_agent_subagent_runs_scope
        ON agent_subagent_runs(scope, created_at)
    """,
]

# transcript пишется отдельно и при чтении запуска не загружается.
_RUN_COLUMNS = (
    "run_id", "group_id", "position", "scope", "chat_id", "user_id", "session_id",
    "subagent_id", "role", "task", "model", "background", "status", "rounds_used",
    "max_rounds", "result", "error", "published", "partial_artifacts", "executed_checks",
    "settings", "unacknowledged", "created_at", "started_at", "updated_at", "finished_at",
    "duration_ms",
)
_JSON_COLUMNS = ("published", "partial_artifacts", "executed_checks", "settings")
_GROUP_COLUMNS = (
    "group_id", "scope", "chat_id", "user_id", "session_id", "message_thread_id",
    "reply_to_message_id", "status", "token_budget", "tokens_used",
    "stop_on_error", "background", "total", "notified", "created_at", "updated_at",
    "finished_at", "stopped_reason",
)
_GROUP_DEFAULTS = {
    "tokens_used": 0,
    "stop_on_error": "critical",
    "background": 0,
    "total": 0,
    "notified": 0,
}


def _upsert_sql(table: str, columns: Tuple[str, ...]) -> str:
    key, *rest = columns
    return (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT({key}) DO UPDATE SET "
        + ", ".join(f"{column} = excluded.{column}" for column in rest)
    )


_SAVE_RUN_SQL = _upsert_sql("agent_subagent_runs", _RUN_COLUMNS)
_SAVE_GROUP_SQL = _upsert_sql("agent_subagent_groups", _GROUP_COLUMNS)


def _purge_statements(now: float) -> List[Tuple[str, Tuple[Any, ...]]]:
    return [
        (
            "DELETE FROM agent_subagent_runs WHERE finished_at < ? "
            "OR (unacknowledged = 0 AND finished_at < ?)",
            (now - UNREAD_RETENTION_SECONDS, now - READ_RETENTION_SECONDS),
        ),
        (
            "DELETE FROM agent_subagent_groups WHERE finished_at < ? AND NOT EXISTS "
            "(SELECT 1 FROM agent_subagent_runs r WHERE r.group_id = agent_subagent_groups.group_id)",
            (now - READ_RETENTION_SECONDS,),
        ),
    ]


def _decode_run(row: Dict[str, Any]) -> Dict[str, Any]:
    for column in _JSON_COLUMNS:
        if row[column] is not None:
            row[column] = json.loads(row[column])
    return row


class _Write:
    """Одна запись очереди; выполняется не больше раза, кто бы до неё ни дошёл."""

    __slots__ = ("sql", "params", "done")

    def __init__(self, sql: str, params: Tuple[Any, ...]) -> None:
        self.sql = sql
        self.params = params
        self.done = False


def _apply(db: Any, op: _Write) -> None:
    # get_connection держит общую блокировку БД, поэтому проверка и выполнение неделимы:
    # писатель не повторит поверх более новых данных то, что уже сделал flush_blocking.
    with db.get_connection() as conn:
        if not op.done:
            op.done = True
            conn.execute(op.sql, op.params)


class SubagentStore:
    def __init__(self, db_handle: Any) -> None:
        self.db_handle = db_handle
        self._queue: Deque[_Write] = deque()
        self._task: Optional[asyncio.Task[None]] = None
        self._last_purge = time.time()

    # --- очередь записи ---

    def write(self, sql: str, params: Tuple[Any, ...]) -> None:
        self._queue.append(_Write(sql, params))
        self._kick()

    def _kick(self) -> None:
        if not self._queue or (self._task is not None and not self._task.done()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._drain())

    async def _drain(self) -> None:
        # Операция снимается с очереди только после выполнения: отменённый писатель
        # не теряет её. Пока он ждал, очередь мог разобрать flush_blocking.
        while self._queue:
            op = self._queue[0]
            try:
                await self.db_handle.run_sync(_apply, op)
            except Exception:
                self._log_write_error(op.sql)
            if self._queue and self._queue[0] is op:
                self._queue.popleft()

    async def flush(self) -> None:
        while self._queue:
            self._kick()
            assert self._task is not None  # _kick внутри цикла всегда заводит писателя
            # asyncio.wait не отменяет писателя, если отменили ожидающего
            await asyncio.wait({self._task})

    def flush_blocking(self) -> None:
        while self._queue:
            op = self._queue.popleft()
            try:
                self.db_handle.run_sync_blocking(_apply, op)
            except Exception:
                self._log_write_error(op.sql)

    @staticmethod
    def _log_write_error(sql: str) -> None:
        logger.error("Subagent store write failed: %s", " ".join(sql.split()[:3]), exc_info=True)

    # --- запуски ---

    def save_run(self, record: Any) -> None:
        values = {column: getattr(record, column) for column in _RUN_COLUMNS}
        values["started_at"] = record.started_at or None
        try:
            for column in _JSON_COLUMNS:
                if values[column] is not None:
                    values[column] = json.dumps(values[column], ensure_ascii=False)
        except (TypeError, ValueError):
            logger.error("Subagent run %s is not saved: not JSON serializable", record.run_id, exc_info=True)
            return
        self.write(_SAVE_RUN_SQL, tuple(values[column] for column in _RUN_COLUMNS))

        now = time.time()
        if now - self._last_purge >= PURGE_INTERVAL_SECONDS:
            self._last_purge = now
            for sql, params in _purge_statements(now):
                self.write(sql, params)

    def save_transcript(
        self,
        run_id: str,
        messages: List[Dict[str, Any]],
        observed_paths: List[str],
        rounds_used: int,
        *,
        executed_checks: Optional[List[Dict[str, Any]]] = None,
        published: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        try:
            transcript = json.dumps(
                {"messages": messages, "observed_paths": observed_paths}, ensure_ascii=False
            )
            checks, items = (
                None if value is None else json.dumps(value, ensure_ascii=False)
                for value in (executed_checks, published)
            )
        except (TypeError, ValueError):
            logger.error("Subagent transcript %s is not saved: not JSON serializable", run_id, exc_info=True)
            return
        self.write(
            "UPDATE agent_subagent_runs SET transcript = ?, rounds_used = ?, "
            "executed_checks = COALESCE(?, executed_checks), published = COALESCE(?, published) "
            "WHERE run_id = ?",
            (transcript, rounds_used, checks, items, run_id),
        )

    def delete_scope(self, scope: str) -> None:
        self.write("DELETE FROM agent_subagent_runs WHERE scope = ?", (scope,))
        self.write("DELETE FROM agent_subagent_groups WHERE scope = ?", (scope,))

    async def fetch_run(self, run_id: str, scope: str) -> Optional[Dict[str, Any]]:
        await self.flush()
        row = await self.db_handle.fetch_one(
            f"SELECT {', '.join(_RUN_COLUMNS)} FROM agent_subagent_runs WHERE run_id = ? AND scope = ?",
            (run_id, scope),
        )
        return _decode_run(row) if row is not None else None

    async def fetch_runs(self, scope: str, limit: int = 100) -> List[Dict[str, Any]]:
        await self.flush()
        rows = await self.db_handle.fetch_all(
            f"SELECT {', '.join(_RUN_COLUMNS)} FROM agent_subagent_runs WHERE scope = ? "
            "ORDER BY created_at DESC, position DESC LIMIT ?",
            (scope, limit),
        )
        return [_decode_run(row) for row in reversed(rows)]

    async def fetch_group_runs(self, group_id: str, scope: str) -> List[Dict[str, Any]]:
        await self.flush()
        rows = await self.db_handle.fetch_all(
            f"SELECT {', '.join(_RUN_COLUMNS)} FROM agent_subagent_runs "
            "WHERE group_id = ? AND scope = ? ORDER BY position",
            (group_id, scope),
        )
        return [_decode_run(row) for row in rows]

    async def fetch_transcript(self, run_id: str, scope: str) -> Optional[Dict[str, Any]]:
        """История шагов запуска: {"messages": [...], "observed_paths": [...]}."""
        await self.flush()
        row = await self.db_handle.fetch_one(
            "SELECT transcript FROM agent_subagent_runs WHERE run_id = ? AND scope = ?",
            (run_id, scope),
        )
        if row is None or row["transcript"] is None:
            return None
        return json.loads(row["transcript"])

    # --- группы ---

    def save_group(self, group: Dict[str, Any]) -> None:
        """Сохраняет группу целиком: словарь с колонками agent_subagent_groups."""
        values = {**_GROUP_DEFAULTS, **group}
        self.write(_SAVE_GROUP_SQL, tuple(values.get(column) for column in _GROUP_COLUMNS))

    async def fetch_group(self, group_id: str, scope: str) -> Optional[Dict[str, Any]]:
        await self.flush()
        return await self.db_handle.fetch_one(
            "SELECT * FROM agent_subagent_groups WHERE group_id = ? AND scope = ?",
            (group_id, scope),
        )

    # --- запуск бота ---

    def recover(self, now: float) -> List[Dict[str, Any]]:
        """Незаконченное до перезапуска помечает interrupted и отдаёт непрочитанные запуски."""

        def _recover(db: Any) -> List[Dict[str, Any]]:
            with db.get_connection() as conn:
                conn.execute(
                    "UPDATE agent_subagent_runs SET status = 'interrupted', error = ?, "
                    "unacknowledged = 1, finished_at = ?, updated_at = ? "
                    "WHERE status IN ('queued', 'running', 'waiting_input')",
                    (INTERRUPTED_BY_RESTART, now, now),
                )
                conn.execute(
                    "UPDATE agent_subagent_groups SET status = 'interrupted', "
                    "finished_at = ?, updated_at = ? "
                    "WHERE status IN ('queued', 'running', 'waiting_input')",
                    (now, now),
                )
                for sql, params in _purge_statements(now):
                    conn.execute(sql, params)
                rows = conn.execute(
                    f"SELECT {', '.join(_RUN_COLUMNS)} FROM agent_subagent_runs "
                    "WHERE unacknowledged = 1 AND finished_at IS NOT NULL "
                    "ORDER BY created_at, position"
                ).fetchall()
                return [_decode_run(dict(row)) for row in rows]

        return self.db_handle.run_sync_blocking(_recover)
