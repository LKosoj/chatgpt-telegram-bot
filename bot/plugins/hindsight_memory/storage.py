import hashlib
import json
import logging
import re
import sys
from typing import Any, Dict, List

from .client import LESSON_KIND, LESSON_TYPE_VERIFIED

logger = logging.getLogger("bot.plugins.hindsight_memory")

# Background-worker & GC tunables.
HINDSIGHT_FINALIZE_JOB_LIMIT = 5
HINDSIGHT_FINALIZE_JOB_MAX_ATTEMPTS = 5
HINDSIGHT_FINALIZE_JOB_RETRY_SECONDS = 60
HINDSIGHT_FINALIZE_JOB_LEASE_SECONDS = 900
HINDSIGHT_DREAM_MAX_ATTEMPTS = 5
HINDSIGHT_DREAM_RETRY_SECONDS = 300
HINDSIGHT_GC_INTERVAL_SECONDS = 3600
HINDSIGHT_GC_TTL_DAYS = 30
HINDSIGHT_DREAM_RUN_STALE_SECONDS = 1800

HINDSIGHT_SECRET_PATTERNS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)(api[_ -]?key|token|password|secret|credential)\s*[:=]\s*\S+"),
    re.compile(
        r"(?i)\b(api[_ -]?key|token|password|passphrase|secret|credential|"
        r"парол\w*|токен\w*|секрет\w*|ключ(?:\s+(?:api|доступа))?)"
        r"\s+(?:is|are|=|:|это|равен|равна|равно)\s+\S+"
    ),
    re.compile(
        r"(?im)^(?P<label>.*(?:api[_ -]?key|token|password|passphrase|secret|credential|"
        r"authorization|bearer|парол\w*|токен\w*|секрет\w*|ключ(?:\s+(?:api|доступа))?).*)"
        r"\n(?P<value>\s*[^\s.!?]{4,}\s*)$"
    ),
    re.compile(r"(?i)\bsk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"(?i)\bai-serv-[A-Za-z0-9_-]+"),
)
HINDSIGHT_SECRET_CONTEXT_PATTERN = re.compile(
    r"(?i)[^\n.!?]*(api[_ -]?key|token|password|passphrase|secret|credential|authorization|"
    r"bearer|sk-|ai-serv-|парол\w*|токен\w*|секрет\w*|ключ(?:\s+(?:api|доступа))?)[^\n.!?]*"
)
HINDSIGHT_MEMORY_PATH_PATTERN = re.compile(
    r"^(profile|project|tools|mistakes|general)/[a-z0-9][a-z0-9._-]*\.md$"
)


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default


class HindsightStorageMixin:
    # Предоставляют класс плагина и другие его части:
    config: Any
    db_handle: Any
    memory_pipeline_enabled: Any

    async def _db_run_sync(self, func, *args, **kwargs):
        runner = getattr(getattr(self, "db_handle", None), "run_sync", None)
        if not callable(runner):
            raise RuntimeError("Hindsight memory database handle is unavailable.")
        return await runner(func, *args, **kwargs)

    def _db_run_sync_blocking(self, func, *args, **kwargs):
        runner = getattr(getattr(self, "db_handle", None), "run_sync_blocking", None)
        if not callable(runner):
            return None
        return runner(func, *args, **kwargs)

    def _ensure_memory_document_columns(self) -> None:
        try:
            self._db_run_sync_blocking(self._ensure_memory_document_columns_sync)
        except Exception:
            logger.exception("Failed to migrate hindsight_memory_documents lesson columns")

    def _ensure_memory_document_columns_sync(self, db) -> None:
        with db.get_connection() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='hindsight_memory_documents'"
            ).fetchall()
            if not tables:
                return
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(hindsight_memory_documents)").fetchall()
            }
            if "lesson_type" not in columns:
                conn.execute("ALTER TABLE hindsight_memory_documents ADD COLUMN lesson_type TEXT DEFAULT NULL")
            if "verified_at" not in columns:
                conn.execute("ALTER TABLE hindsight_memory_documents ADD COLUMN verified_at TIMESTAMP DEFAULT NULL")

    def _ensure_dream_state_columns(self) -> None:
        try:
            self._db_run_sync_blocking(self._ensure_dream_state_columns_sync)
        except Exception:
            logger.exception("Failed to migrate hindsight_dream_state columns")

    def _ensure_dream_state_columns_sync(self, db) -> None:
        with db.get_connection() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='hindsight_dream_state'"
            ).fetchall()
            if not tables:
                return
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(hindsight_dream_state)").fetchall()
            }
            if "fail_count" not in columns:
                conn.execute("ALTER TABLE hindsight_dream_state ADD COLUMN fail_count INTEGER NOT NULL DEFAULT 0")
            if "retry_after" not in columns:
                conn.execute("ALTER TABLE hindsight_dream_state ADD COLUMN retry_after TIMESTAMP DEFAULT NULL")

    def _ensure_finalize_job_columns(self) -> None:
        try:
            self._db_run_sync_blocking(self._ensure_finalize_job_columns_sync)
        except Exception:
            logger.exception("Failed to migrate hindsight_finalize_jobs kind column")

    def _ensure_finalize_job_columns_sync(self, db) -> None:
        with db.get_connection() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='hindsight_finalize_jobs'"
            ).fetchall()
            if not tables:
                return
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(hindsight_finalize_jobs)").fetchall()
            }
            if "kind" not in columns:
                conn.execute(
                    "ALTER TABLE hindsight_finalize_jobs ADD COLUMN kind TEXT NOT NULL DEFAULT 'session_close'"
                )
            if "autonomous" not in columns:
                conn.execute(
                    "ALTER TABLE hindsight_finalize_jobs ADD COLUMN autonomous INTEGER NOT NULL DEFAULT 0"
                )

    def _recover_stale_dream_runs(self) -> None:
        try:
            stale_seconds = max(
                1,
                int(
                    (getattr(self, "config", None) or {}).get(
                        "hindsight_dream_run_stale_seconds",
                        _pkg_attr("HINDSIGHT_DREAM_RUN_STALE_SECONDS", HINDSIGHT_DREAM_RUN_STALE_SECONDS),
                    )
                ),
            )
            recovered = self._db_run_sync_blocking(self._recover_stale_dream_runs_sync, stale_seconds)
            if recovered:
                logger.info("Recovered %s stale Hindsight dream run(s) on startup", recovered)
        except Exception:
            logger.exception("Failed to recover stale hindsight_dream_runs on startup")

    def _recover_stale_dream_runs_sync(self, db, stale_dream_seconds: int) -> int:
        stale_modifier = f"-{max(1, int(stale_dream_seconds))} seconds"
        with db.get_connection() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='hindsight_dream_runs'"
            ).fetchall()
            if not tables:
                return 0
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''
                UPDATE hindsight_dream_runs
                SET status = 'failed',
                    error = 'stale processing run recovered',
                    completed_at = CURRENT_TIMESTAMP
                WHERE status = 'processing'
                  AND created_at <= datetime(CURRENT_TIMESTAMP, ?)
                ''',
                (stale_modifier,),
            )
            return int(cursor.rowcount or 0)

    def _run_gc_sync(self, db, ttl_days: int, stale_dream_seconds: int) -> dict[str, int]:
        ttl_modifier = f"-{max(1, int(ttl_days))} days"
        stale_modifier = f"-{max(1, int(stale_dream_seconds))} seconds"
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")

            cursor.execute(
                '''
                UPDATE hindsight_dream_runs
                SET status = 'failed',
                    error = 'stale processing run recovered',
                    completed_at = CURRENT_TIMESTAMP
                WHERE status = 'processing'
                  AND created_at <= datetime(CURRENT_TIMESTAMP, ?)
                ''',
                (stale_modifier,),
            )
            recovered_dream_runs = int(cursor.rowcount or 0)

            cursor.execute(
                '''
                DELETE FROM hindsight_finalize_jobs
                WHERE status IN ('done', 'failed')
                  AND updated_at <= datetime(CURRENT_TIMESTAMP, ?)
                ''',
                (ttl_modifier,),
            )
            deleted_finalize_jobs = int(cursor.rowcount or 0)

            cursor.execute(
                '''
                DELETE FROM hindsight_memory_events
                WHERE created_at <= datetime(CURRENT_TIMESTAMP, ?)
                  AND EXISTS (
                      SELECT 1
                      FROM hindsight_dream_state s
                      WHERE s.user_id = hindsight_memory_events.user_id
                        AND hindsight_memory_events.id <= s.last_event_id
                  )
                ''',
                (ttl_modifier,),
            )
            deleted_memory_events = int(cursor.rowcount or 0)

            cursor.execute(
                '''
                DELETE FROM hindsight_dream_runs
                WHERE status IN ('completed', 'done', 'failed')
                  AND COALESCE(completed_at, created_at) <= datetime(CURRENT_TIMESTAMP, ?)
                ''',
                (ttl_modifier,),
            )
            deleted_dream_runs = int(cursor.rowcount or 0)

            cursor.execute(
                '''
                DELETE FROM hindsight_memory_documents
                WHERE status IN ('superseded', 'discarded')
                  AND COALESCE(discarded_at, created_at) <= datetime(CURRENT_TIMESTAMP, ?)
                ''',
                (ttl_modifier,),
            )
            deleted_memory_documents = int(cursor.rowcount or 0)

        return {
            "recovered_dream_runs": recovered_dream_runs,
            "deleted_finalize_jobs": deleted_finalize_jobs,
            "deleted_memory_events": deleted_memory_events,
            "deleted_dream_runs": deleted_dream_runs,
            "deleted_memory_documents": deleted_memory_documents,
        }

    def register_schema(self) -> List[str]:
        return [
            '''
            CREATE TABLE IF NOT EXISTS hindsight_finalize_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                messages TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                kind TEXT NOT NULL DEFAULT 'session_close',
                autonomous INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                saved_count INTEGER DEFAULT NULL,
                last_error TEXT DEFAULT NULL,
                locked_at TIMESTAMP DEFAULT NULL,
                next_attempt_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_hindsight_finalize_jobs_status_next_attempt
            ON hindsight_finalize_jobs(status, next_attempt_at, created_at)
            ''',
            '''
            CREATE TABLE IF NOT EXISTS hindsight_memory_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id TEXT DEFAULT NULL,
                session_id TEXT DEFAULT NULL,
                request_id TEXT DEFAULT NULL,
                clear_generation INTEGER NOT NULL DEFAULT 0,
                event_type TEXT NOT NULL,
                role TEXT DEFAULT NULL,
                text_preview TEXT DEFAULT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                redaction_count INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_hindsight_memory_events_user_id
            ON hindsight_memory_events(user_id, id)
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_hindsight_memory_events_request_id
            ON hindsight_memory_events(request_id)
            ''',
            '''
            CREATE TABLE IF NOT EXISTS hindsight_dream_state (
                user_id INTEGER PRIMARY KEY,
                last_event_id INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                fail_count INTEGER NOT NULL DEFAULT 0,
                retry_after TIMESTAMP DEFAULT NULL
            )
            ''',
            '''
            CREATE TABLE IF NOT EXISTS hindsight_memory_clear_state (
                user_id INTEGER PRIMARY KEY,
                clear_generation INTEGER NOT NULL DEFAULT 0,
                cleared_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            ''',
            '''
            CREATE TABLE IF NOT EXISTS hindsight_dream_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                source_event_start_id INTEGER DEFAULT NULL,
                source_event_end_id INTEGER DEFAULT NULL,
                input_summary TEXT DEFAULT NULL,
                output_json TEXT DEFAULT NULL,
                error TEXT DEFAULT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP DEFAULT NULL
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_hindsight_dream_runs_user_status
            ON hindsight_dream_runs(user_id, status, created_at)
            ''',
            '''
            CREATE TABLE IF NOT EXISTS hindsight_memory_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                path TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'candidate',
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                source_run_id INTEGER DEFAULT NULL,
                lesson_type TEXT DEFAULT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                approved_at TIMESTAMP DEFAULT NULL,
                verified_at TIMESTAMP DEFAULT NULL,
                discarded_at TIMESTAMP DEFAULT NULL
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_hindsight_memory_documents_user_status
            ON hindsight_memory_documents(user_id, status, created_at)
            ''',
            '''
            CREATE UNIQUE INDEX IF NOT EXISTS idx_hindsight_memory_documents_user_path_version
            ON hindsight_memory_documents(user_id, path, version)
            ''',
        ]

    def _enqueue_finalize_job_sync(
        self, db, user_id: int, session_id: str, messages: list[dict[str, Any]],
        kind: str = "session_close", autonomous: bool = False,
        session_created_at: str | None = None,
        session_owner_id: int | None = None,
    ) -> bool:
        # autonomous defaults False and stays False for every session_close call
        # (on_session_before_delete never passes it): a session mixes live and
        # cron-triggered turns, so the job as a whole can't be marked autonomous
        # without risking real user facts being dropped by the addendum's rules.
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            session_row = cursor.execute(
                '''
                SELECT created_at
                FROM conversation_context
                WHERE user_id = ? AND session_id = ?
                ''',
                (user_id if session_owner_id is None else session_owner_id, session_id),
            ).fetchone()
            clear_generation = self._clear_generation_from_conn(cursor, user_id)
            cleared_jd = self._cleared_julianday_from_conn(cursor, user_id)
            session_jd = None
            created_at = session_row["created_at"] if session_row else session_created_at
            if created_at is not None:
                session_jd = cursor.execute(
                    "SELECT julianday(?) AS jd",
                    (created_at,),
                ).fetchone()["jd"]
            if cleared_jd is not None and (session_jd is None or session_jd <= cleared_jd):
                return False

            messages_json = json.dumps(
                {"messages": messages, "clear_generation": clear_generation},
                ensure_ascii=False,
            )
            cursor.execute(
                'INSERT INTO hindsight_finalize_jobs (user_id, session_id, messages, kind, autonomous) '
                'VALUES (?, ?, ?, ?, ?)',
                (user_id, session_id, messages_json, kind, int(bool(autonomous))),
            )
            return True

    @staticmethod
    def _clear_generation_from_conn(cursor, user_id: int) -> int:
        row = cursor.execute(
            '''
            SELECT clear_generation
            FROM hindsight_memory_clear_state
            WHERE user_id = ?
            ''',
            (user_id,),
        ).fetchone()
        return int(row["clear_generation"]) if row else 0

    @staticmethod
    def _cleared_julianday_from_conn(cursor, user_id: int) -> float | None:
        row = cursor.execute(
            '''
            SELECT julianday(cleared_at) AS cleared_jd
            FROM hindsight_memory_clear_state
            WHERE user_id = ?
            ''',
            (user_id,),
        ).fetchone()
        return row["cleared_jd"] if row else None

    def _claim_finalize_jobs_sync(self, db) -> List[Dict[str, Any]]:
        limit = max(1, int(_pkg_attr("HINDSIGHT_FINALIZE_JOB_LIMIT", HINDSIGHT_FINALIZE_JOB_LIMIT)))
        lease_seconds = max(
            1,
            int(_pkg_attr("HINDSIGHT_FINALIZE_JOB_LEASE_SECONDS", HINDSIGHT_FINALIZE_JOB_LEASE_SECONDS)),
        )
        max_attempts = max(
            1,
            int(_pkg_attr("HINDSIGHT_FINALIZE_JOB_MAX_ATTEMPTS", HINDSIGHT_FINALIZE_JOB_MAX_ATTEMPTS)),
        )

        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''
                SELECT id
                FROM hindsight_finalize_jobs
                WHERE attempts < ?
                  AND (
                    (status = 'pending' AND (next_attempt_at IS NULL OR next_attempt_at <= CURRENT_TIMESTAMP))
                    OR (status = 'processing' AND locked_at <= datetime(CURRENT_TIMESTAMP, ?))
                  )
                ORDER BY created_at ASC
                LIMIT ?
                ''',
                (max_attempts, f"-{lease_seconds} seconds", limit),
            )
            job_ids = [row[0] for row in cursor.fetchall()]
            if not job_ids:
                return []

            placeholders = ",".join("?" for _ in job_ids)
            cursor.execute(
                f'''
                UPDATE hindsight_finalize_jobs
                SET status = 'processing',
                    locked_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id IN ({placeholders})
                ''',
                job_ids,
            )
            cursor.execute(
                f'''
                SELECT id, user_id, session_id, messages, attempts, kind, autonomous
                FROM hindsight_finalize_jobs
                WHERE id IN ({placeholders})
                ''',
                job_ids,
            )
            rows = cursor.fetchall()

            order = {job_id: index for index, job_id in enumerate(job_ids)}
            jobs = []
            for row in rows:
                try:
                    payload = json.loads(row["messages"])
                    messages = payload.get("messages", []) if isinstance(payload, dict) else payload
                    clear_generation = (
                        payload.get("clear_generation", 0)
                        if isinstance(payload, dict)
                        else 0
                    )
                    clear_generation = int(clear_generation or 0)
                except (TypeError, ValueError) as exc:
                    self._mark_finalize_job_failed_sync(
                        db, row["id"], f"Invalid finalize job payload: {exc}",
                    )
                    logger.warning(
                        "Invalid Hindsight finalize job payload id=%s user_id=%s session_id=%s: %s",
                        row["id"], row["user_id"], row["session_id"], exc,
                    )
                    continue
                jobs.append({
                    "id": row["id"],
                    "user_id": row["user_id"],
                    "session_id": row["session_id"],
                    "messages": messages if isinstance(messages, list) else [],
                    "attempts": row["attempts"],
                    "clear_generation": clear_generation,
                    "kind": row["kind"] or "session_close",
                    "autonomous": bool(row["autonomous"]),
                })
        jobs.sort(key=lambda job: order.get(job["id"], 0))
        return jobs

    def _mark_finalize_job_done_sync(self, db, job_id: int, saved_count: int) -> None:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                UPDATE hindsight_finalize_jobs
                SET status = 'done',
                    saved_count = ?,
                    last_error = NULL,
                    locked_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (saved_count, job_id),
            )

    def _mark_finalize_job_failed_sync(self, db, job_id: int, error: str) -> None:
        retry_delay_seconds = max(
            0,
            int(_pkg_attr("HINDSIGHT_FINALIZE_JOB_RETRY_SECONDS", HINDSIGHT_FINALIZE_JOB_RETRY_SECONDS)),
        )
        max_attempts = max(
            1,
            int(_pkg_attr("HINDSIGHT_FINALIZE_JOB_MAX_ATTEMPTS", HINDSIGHT_FINALIZE_JOB_MAX_ATTEMPTS)),
        )
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT attempts FROM hindsight_finalize_jobs WHERE id = ?',
                (job_id,),
            )
            row = cursor.fetchone()
            if not row:
                return
            attempts = int(row["attempts"]) + 1
            status = 'failed' if attempts >= max_attempts else 'pending'
            cursor.execute(
                '''
                UPDATE hindsight_finalize_jobs
                SET status = ?,
                    attempts = ?,
                    last_error = ?,
                    locked_at = NULL,
                    next_attempt_at = datetime(CURRENT_TIMESTAMP, ?),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (status, attempts, error, f"+{retry_delay_seconds} seconds", job_id),
            )

    def _current_clear_generation_sync(self, db, user_id: int) -> int:
        with db.get_connection() as conn:
            row = conn.execute(
                '''
                SELECT clear_generation
                FROM hindsight_memory_clear_state
                WHERE user_id = ?
                ''',
                (user_id,),
            ).fetchone()
            return int(row["clear_generation"]) if row else 0

    async def _append_memory_event(
        self,
        event_type: str,
        *,
        user_id: int | None,
        chat_id: int | str | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
        role: str | None = None,
        text: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if not self.memory_pipeline_enabled or user_id is None:
            return

        text_preview = self._event_text_preview(text)
        event_ts = payload.get("ts") if isinstance(payload, dict) else None
        try:
            await self._db_run_sync(
                self._append_memory_event_sync,
                event_type,
                user_id=int(user_id),
                chat_id=str(chat_id) if chat_id is not None else None,
                session_id=session_id,
                request_id=request_id,
                role=role,
                text_preview=text_preview,
                payload_json=json.dumps(payload or {}, ensure_ascii=False, default=str),
                event_ts=event_ts,
            )
        except Exception:
            logger.exception("Failed to append Hindsight memory event")

    def _append_memory_event_sync(
        self,
        db,
        event_type: str,
        *,
        user_id: int,
        chat_id: str | None,
        session_id: str | None,
        request_id: str | None,
        role: str | None,
        text_preview: str | None,
        payload_json: str,
        event_ts: Any,
    ) -> None:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            clear_generation = self._clear_generation_from_conn(cursor, user_id)
            cleared_jd = self._cleared_julianday_from_conn(cursor, user_id)
            event_jd = self._event_julianday_from_conn(cursor, event_ts)
            if (
                role in {"user", "assistant"}
                and cleared_jd is not None
                and (event_jd is None or event_jd <= cleared_jd)
            ):
                return
            if request_id and role == "assistant":
                user_event = cursor.execute(
                    '''
                    SELECT clear_generation
                    FROM hindsight_memory_events
                    WHERE user_id = ? AND request_id = ? AND role = 'user'
                    ORDER BY id DESC
                    LIMIT 1
                    ''',
                    (user_id, request_id),
                ).fetchone()
                if not user_event or int(user_event["clear_generation"]) < clear_generation:
                    return
            cursor.execute(
                '''
                INSERT INTO hindsight_memory_events
                (user_id, chat_id, session_id, request_id, clear_generation,
                 event_type, role, text_preview, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    user_id,
                    chat_id,
                    session_id,
                    request_id,
                    clear_generation,
                    event_type,
                    role,
                    text_preview,
                    payload_json,
                ),
            )

    def _event_text_preview(self, text: str | None) -> str | None:
        if text is None:
            return None
        limit = max(1, int(self.config.get('hindsight_dream_max_event_chars', 1000)))
        if len(text) > limit:
            return text[:limit] + f"...[truncated {len(text) - limit} chars]"
        return text

    @staticmethod
    def _event_julianday_from_conn(cursor, event_ts: Any) -> float | None:
        if isinstance(event_ts, (int, float)):
            row = cursor.execute(
                "SELECT julianday(?, 'unixepoch') AS event_jd",
                (float(event_ts),),
            ).fetchone()
            return row["event_jd"] if row else None
        return None

    @staticmethod
    def _redact_text(text: str) -> tuple[str, int]:
        redacted = text
        count = 0
        for pattern in HINDSIGHT_SECRET_PATTERNS:
            redacted, replacements = pattern.subn("[REDACTED]", redacted)
            count += replacements
        redacted, context_replacements = HINDSIGHT_SECRET_CONTEXT_PATTERN.subn(
            "[REDACTED]",
            redacted,
        )
        count += context_replacements
        return redacted, count

    def _looks_sensitive_memory(self, content: str) -> bool:
        lowered = content.lower()
        sensitive_markers = (
            "api key",
            "api_key",
            "bearer ",
            "password",
            "secret",
            "token",
            "credential",
            "пароль",
            "секрет",
            "токен",
            "ключ api",
            "sk-",
            "ai-serv-",
        )
        return any(marker in lowered for marker in sensitive_markers)

    async def _users_with_dream_events(self) -> list[dict[str, Any]]:
        return await self.db_handle.fetch_all(
            '''
            SELECT e.user_id AS user_id,
                   COALESCE(s.last_event_id, 0) AS last_event_id,
                   COALESCE(s.fail_count, 0) AS fail_count,
                   MAX(e.id) AS max_event_id
            FROM hindsight_memory_events e
            LEFT JOIN hindsight_dream_state s ON s.user_id = e.user_id
            WHERE e.id > COALESCE(s.last_event_id, 0)
              AND (s.retry_after IS NULL OR s.retry_after <= CURRENT_TIMESTAMP)
            GROUP BY e.user_id, COALESCE(s.last_event_id, 0)
            ORDER BY max_event_id ASC
            '''
        )

    async def _fetch_dream_events(self, user_id: int, last_event_id: int) -> list[dict[str, Any]]:
        limit = max(1, int(self.config.get('hindsight_dream_max_events', 50)))
        return await self.db_handle.fetch_all(
            '''
            SELECT id, event_type, role, text_preview, payload_json, request_id,
                   session_id, created_at
            FROM hindsight_memory_events
            WHERE user_id = ? AND id > ?
            ORDER BY id ASC
            LIMIT ?
            ''',
            (user_id, last_event_id, limit),
        )

    async def _fetch_approved_memory_documents(self, user_id: int) -> list[dict[str, Any]]:
        limit = max(5, int(self.config.get('hindsight_dream_max_documents', 5)) * 4)
        return await self.db_handle.fetch_all(
            '''
            SELECT d.path, d.kind, d.content, d.version
            FROM hindsight_memory_documents d
            JOIN (
                SELECT path, MAX(version) AS version
                FROM hindsight_memory_documents
                WHERE user_id = ? AND status = 'approved'
                GROUP BY path
            ) latest
              ON latest.path = d.path AND latest.version = d.version
            WHERE d.user_id = ? AND d.status = 'approved'
            ORDER BY d.path
            LIMIT ?
            ''',
            (user_id, user_id, limit),
        )

    async def _fetch_dream_base_documents(self, user_id: int) -> list[dict[str, Any]]:
        """Документы, которые разбор дополняет: одобренные, а при наличии кандидата
        с тем же путём — он сам, иначе каждый разбор плодил бы новую версию."""
        documents = {doc["path"]: doc for doc in await self._fetch_approved_memory_documents(user_id)}
        candidates = await self.db_handle.fetch_all(
            '''
            SELECT path, kind, content, version
            FROM hindsight_memory_documents
            WHERE user_id = ? AND status = 'candidate'
            ORDER BY version
            ''',
            (user_id,),
        )
        documents.update({doc["path"]: doc for doc in candidates})
        return [documents[path] for path in sorted(documents)]

    def _merge_duplicate_candidates_sync(self, db) -> None:
        """Оставить по одному кандидату на путь: новейший получает строки всех прежних.

        Сохранение заменяет документ целиком, поэтому при нескольких кандидатах
        второй стирал бы первого.
        """
        with db.get_connection() as conn:
            cursor = conn.cursor()
            groups = cursor.execute(
                '''
                SELECT user_id, path
                FROM hindsight_memory_documents
                WHERE status = 'candidate'
                GROUP BY user_id, path
                HAVING COUNT(*) > 1
                '''
            ).fetchall()
            for group in groups:
                rows = cursor.execute(
                    '''
                    SELECT id, content
                    FROM hindsight_memory_documents
                    WHERE user_id = ? AND path = ? AND status = 'candidate'
                    ORDER BY version
                    ''',
                    (group["user_id"], group["path"]),
                ).fetchall()
                lines = dict.fromkeys(
                    line.rstrip()
                    for row in rows
                    for line in str(row["content"]).splitlines()
                    if line.strip()
                )
                content = "\n".join(lines)
                cursor.executemany(
                    "UPDATE hindsight_memory_documents SET status = 'superseded' WHERE id = ?",
                    [(row["id"],) for row in rows[:-1]],
                )
                cursor.execute(
                    "UPDATE hindsight_memory_documents SET content = ?, content_hash = ? WHERE id = ?",
                    (content, hashlib.sha256(content.encode("utf-8")).hexdigest(), rows[-1]["id"]),
                )

    async def _fetch_export_documents(self, user_id: int) -> list[dict[str, Any]]:
        """Approved documents (latest version per path) for the human-readable
        memory report (/memory report), including dates for display."""
        if self.db_handle is None:
            return []
        return await self.db_handle.fetch_all(
            '''
            SELECT d.path, d.kind, d.content, d.version,
                   d.created_at, d.approved_at, d.lesson_type
            FROM hindsight_memory_documents d
            JOIN (
                SELECT path, MAX(version) AS version
                FROM hindsight_memory_documents
                WHERE user_id = ? AND status = 'approved'
                GROUP BY path
            ) latest
              ON latest.path = d.path AND latest.version = d.version
            WHERE d.user_id = ? AND d.status = 'approved'
            ORDER BY d.kind, d.path
            ''',
            (user_id, user_id),
        )

    def _create_dream_run_sync(
        self,
        db,
        user_id: int,
        start_event_id: int,
        end_event_id: int,
        input_summary: str,
    ) -> int:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                INSERT INTO hindsight_dream_runs
                (user_id, status, source_event_start_id, source_event_end_id, input_summary)
                VALUES (?, 'processing', ?, ?, ?)
                ''',
                (user_id, start_event_id, end_event_id, input_summary),
            )
            return int(cursor.lastrowid)

    def _complete_dream_run_sync(
        self,
        db,
        run_id: int,
        user_id: int,
        end_event_id: int,
        documents: list[dict[str, Any]],
        output_json: str,
    ) -> None:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            run = cursor.execute(
                '''
                SELECT 1
                FROM hindsight_dream_runs
                WHERE id = ? AND user_id = ? AND status = 'processing'
                ''',
                (run_id, user_id),
            ).fetchone()
            if not run:
                return
            for doc in documents:
                cursor.execute(
                    '''
                    UPDATE hindsight_memory_documents
                    SET status = 'superseded'
                    WHERE user_id = ? AND path = ? AND status = 'candidate'
                    ''',
                    (user_id, doc["path"]),
                )
                cursor.execute(
                    '''
                    SELECT COALESCE(MAX(version), 0) + 1
                    FROM hindsight_memory_documents
                    WHERE user_id = ? AND path = ?
                    ''',
                    (user_id, doc["path"]),
                )
                version = int(cursor.fetchone()[0])
                body = doc["content"]
                content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
                cursor.execute(
                    '''
                    INSERT INTO hindsight_memory_documents
                    (user_id, path, kind, status, content, content_hash, version, source_run_id, lesson_type)
                    VALUES (?, ?, ?, 'candidate', ?, ?, ?, ?, ?)
                    ''',
                    (
                        user_id,
                        doc["path"],
                        doc["kind"],
                        body,
                        content_hash,
                        version,
                        run_id,
                        doc.get("lesson_type"),
                    ),
                )
            cursor.execute(
                '''
                UPDATE hindsight_dream_runs
                SET status = 'completed',
                    output_json = ?,
                    error = NULL,
                    completed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (output_json, run_id),
            )
            cursor.execute(
                '''
                INSERT INTO hindsight_dream_state(user_id, last_event_id, fail_count, retry_after, updated_at)
                VALUES (?, ?, 0, NULL, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_event_id = MAX(hindsight_dream_state.last_event_id, excluded.last_event_id),
                    fail_count = 0,
                    retry_after = NULL,
                    updated_at = CURRENT_TIMESTAMP
                ''',
                (user_id, end_event_id),
            )

    def _mark_dream_run_failed_sync(self, db, run_id: int, error: str) -> None:
        with db.get_connection() as conn:
            conn.execute(
                '''
                UPDATE hindsight_dream_runs
                SET status = 'failed',
                    error = ?,
                    completed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (error, run_id),
            )

    def _record_dream_failure_sync(self, db, user_id: int, end_event_id: int) -> None:
        max_attempts = max(1, int(_pkg_attr("HINDSIGHT_DREAM_MAX_ATTEMPTS", HINDSIGHT_DREAM_MAX_ATTEMPTS)))
        retry_seconds = max(0, int(_pkg_attr("HINDSIGHT_DREAM_RETRY_SECONDS", HINDSIGHT_DREAM_RETRY_SECONDS)))
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT fail_count FROM hindsight_dream_state WHERE user_id = ?',
                (user_id,),
            )
            row = cursor.fetchone()
            fail_count = (int(row["fail_count"]) if row else 0) + 1
            if fail_count >= max_attempts:
                # Exhausted retries: advance watermark to unblock new events,
                # reset counters so next batch of events starts fresh.
                logger.warning(
                    "Hindsight dream: max attempts (%d) reached for user_id=%s;"
                    " advancing watermark to %s",
                    max_attempts,
                    user_id,
                    end_event_id,
                )
                cursor.execute(
                    '''
                    INSERT INTO hindsight_dream_state(user_id, last_event_id, fail_count, retry_after, updated_at)
                    VALUES (?, ?, 0, NULL, CURRENT_TIMESTAMP)
                    ON CONFLICT(user_id) DO UPDATE SET
                        last_event_id = MAX(hindsight_dream_state.last_event_id, excluded.last_event_id),
                        fail_count = 0,
                        retry_after = NULL,
                        updated_at = CURRENT_TIMESTAMP
                    ''',
                    (user_id, end_event_id),
                )
            else:
                cursor.execute(
                    '''
                    INSERT INTO hindsight_dream_state(user_id, last_event_id, fail_count, retry_after, updated_at)
                    VALUES (?, 0, ?, datetime(CURRENT_TIMESTAMP, ?), CURRENT_TIMESTAMP)
                    ON CONFLICT(user_id) DO UPDATE SET
                        fail_count = excluded.fail_count,
                        retry_after = excluded.retry_after,
                        updated_at = CURRENT_TIMESTAMP
                    ''',
                    (user_id, fail_count, f"+{retry_seconds} seconds"),
                )

    def _load_candidate_for_approval_sync(
        self, db, user_id: int, document_id: int
    ) -> dict[str, Any] | None:
        with db.get_connection() as conn:
            row = conn.execute(
                '''
                SELECT id, path, kind, content, version, lesson_type, created_at
                FROM hindsight_memory_documents
                WHERE user_id = ? AND id = ? AND status = 'candidate'
                ''',
                (user_id, document_id),
            ).fetchone()
            return dict(row) if row else None

    def _finalize_candidate_approval_sync(
        self, db, user_id: int, document_id: int, path: str
    ) -> bool:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            row = cursor.execute(
                '''
                SELECT kind
                FROM hindsight_memory_documents
                WHERE user_id = ? AND id = ? AND status = 'candidate'
                ''',
                (user_id, document_id),
            ).fetchone()
            lesson_type = LESSON_TYPE_VERIFIED if row and str(row["kind"]) == LESSON_KIND else None
            cursor.execute(
                '''
                UPDATE hindsight_memory_documents
                SET status = 'approved',
                    approved_at = CURRENT_TIMESTAMP,
                    lesson_type = COALESCE(?, lesson_type),
                    verified_at = CASE WHEN ? IS NOT NULL THEN CURRENT_TIMESTAMP ELSE verified_at END
                WHERE user_id = ? AND id = ? AND status = 'candidate'
                ''',
                (lesson_type, lesson_type, user_id, document_id),
            )
            if cursor.rowcount != 1:
                return False
            cursor.execute(
                '''
                UPDATE hindsight_memory_documents
                SET status = 'superseded'
                WHERE user_id = ? AND path = ? AND status = 'approved' AND id <> ?
                ''',
                (user_id, path, document_id),
            )
            return True

    def _discard_candidate_sync(self, db, user_id: int, document_id: int) -> bool:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                UPDATE hindsight_memory_documents
                SET status = 'discarded', discarded_at = CURRENT_TIMESTAMP
                WHERE user_id = ? AND id = ? AND status = 'candidate'
                ''',
                (user_id, document_id),
            )
            return cursor.rowcount == 1

    def _clear_local_memory_sync(self, db, user_id: int) -> None:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''
                INSERT INTO hindsight_memory_clear_state(user_id, clear_generation, cleared_at)
                VALUES (?, 1, strftime('%Y-%m-%d %H:%M:%f', 'now'))
                ON CONFLICT(user_id) DO UPDATE SET
                    clear_generation = clear_generation + 1,
                    cleared_at = strftime('%Y-%m-%d %H:%M:%f', 'now')
                ''',
                (user_id,),
            )
            for table in (
                "hindsight_finalize_jobs",
                "hindsight_memory_events",
                "hindsight_dream_runs",
                "hindsight_dream_state",
                "hindsight_memory_documents",
            ):
                cursor.execute(
                    f"DELETE FROM {table} WHERE user_id = ?",
                    (user_id,),
                )
