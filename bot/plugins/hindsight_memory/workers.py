import datetime
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..background import BackgroundTask
from ..hooks import (
    AssistantResponsePayload,
    SessionBeforeDeletePayload,
    SessionResetPayload,
    UserMessagePayload,
)
from ...chat_response_utils import first_choice_or_raise
from .client import HindsightError, LESSON_KIND, LESSON_TYPE_CANDIDATE
from .consolidation import (
    HINDSIGHT_CONSOLIDATION_PROMPT,
    _render_numbered_bullets,
    apply_consolidation_actions,
    parse_consolidation_actions,
)
from .storage import (
    HINDSIGHT_DREAM_RUN_STALE_SECONDS,
    HINDSIGHT_GC_INTERVAL_SECONDS,
    HINDSIGHT_GC_TTL_DAYS,
    HINDSIGHT_MEMORY_PATH_PATTERN,
    _pkg_attr,
)

logger = logging.getLogger("bot.plugins.hindsight_memory")

HINDSIGHT_FINALIZE_WORKER_INTERVAL_SECONDS = 30
HINDSIGHT_DREAM_WORKER_INTERVAL_SECONDS = 600
HINDSIGHT_BURST_SWEEP_INTERVAL_SECONDS = 20
HINDSIGHT_MAX_MESSAGE_CHARS = 4000
HINDSIGHT_MAX_ASSISTANT_MESSAGE_CHARS = 1500
HINDSIGHT_MAX_TRANSCRIPT_CHARS = 24000

HINDSIGHT_EXTRACTOR_PROMPT = """Extract durable memories from the Telegram conversation.
Return only JSON in this exact shape:
{"items":[{"content":"...","context":"...","tags":["..."]}]}

Save only facts that are clearly durable and likely useful in future conversations with the same user:
- explicit "remember this" facts;
- stable user preferences, identity details, long-term goals, ongoing projects, durable constraints, and decisions;
- important project facts or agreements that should survive across sessions.

Do not infer preferences from weak signals. For example, do not save "user prefers Russian"
only because the conversation is in Russian; save it only if the user explicitly says it or clearly corrects the assistant.

PROVENANCE: a preference, intent, or instruction is a valid fact ONLY when the user's own message
in this transcript states it. Never derive one from the assistant's reply — an assistant saying
"as you prefer, I'll keep it short" or describing its own strategy is NOT evidence that the user
holds that preference. Likewise EXCLUDE facts about a third person who did not speak in this
transcript.

Do not save one-off tasks or transient requests: image generation/editing requests, uploaded-image descriptions,
audio/transcription requests, web searches, debugging logs, single SQL questions, generic chit-chat, or temporary commands.
Do not save passwords, API keys, tokens, secrets, credentials, private auth data, or facts contradicted inside the exchange.

Examples to reject:
- User asked to draw or edit a cat with a hat.
- User asked what is shown in an uploaded image.
- User asked one isolated technical question and got an answer.

When in doubt, save nothing.
If there is nothing worth saving, return {"items":[]}."""

AUTONOMOUS_EXTRACTION_ADDENDUM = """This session ran AUTONOMOUSLY: it was triggered by a \
scheduled job or background task, not a live human message. Save only operational facts: state, \
blockers, queued/pending work, outcomes. Do not save any preference, intent, or instruction \
attributed to a person. If only such facts are present, return {"items":[]}."""

HINDSIGHT_DREAM_PROMPT = """You are the dream phase for a Telegram assistant memory system.
You receive new chronological events plus existing approved memory documents.
Create candidate memory documents that may help future conversations with the same user.

Output only JSON in this exact shape:
{"documents":[{"path":"profile/preferences.md","kind":"profile","content":"..."}]}

Allowed kinds: profile, project, tool, mistake, general, lesson.
Use stable semantic paths such as profile/preferences.md, project/<slug>.md,
tools/<slug>.md, mistakes/<slug>.md, general/<slug>.md.
For reusable workflow or tool-use lessons, use kind=lesson and a path under tools/,
mistakes/, or general/. Dream output always creates candidate lessons; only user
approval can make a lesson verified.

Rules:
- Prefer fewer, sharper documents over many vague ones.
- Preserve existing useful facts and merge new evidence without duplicating it.
- Remove or rewrite facts contradicted by the new events.
- Save only durable preferences, ongoing projects, constraints, decisions,
  recurring tool/workflow lessons, or explicit "remember this" facts.
- Do not save one-off requests, transient debugging output, image/audio tasks,
  web searches, or secrets.
- If nothing is worth remembering, return {"documents":[]}."""


@dataclass
class _TurnBuffer:
    """Accumulates turns between one user/chat pair's assistant replies until
    a burst flush enqueues them as a finalize job (see ``_flush_turn_buffer``)."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    last_activity_ts: float = 0.0


class HindsightWorkersMixin:
    # Предоставляют класс плагина и другие его части:
    _append_memory_event: Any
    _burst_active: Any
    _claim_finalize_jobs_sync: Any
    _complete_dream_run_sync: Any
    _create_dream_run_sync: Any
    _current_clear_generation_sync: Any
    _db_run_sync: Any
    _discard_candidate_sync: Any
    _enqueue_finalize_job_sync: Any
    _fetch_dream_base_documents: Any
    _fetch_dream_events: Any
    _finalize_candidate_approval_sync: Any
    _load_candidate_for_approval_sync: Any
    _looks_sensitive_memory: Any
    _mark_dream_run_failed_sync: Any
    _mark_finalize_job_done_sync: Any
    _mark_finalize_job_failed_sync: Any
    _memory_user_lock: Any
    _memory_user_locks: Any
    _merge_duplicate_candidates_sync: Any
    _record_dream_failure_sync: Any
    _redact_text: Any
    _run_gc_sync: Any
    _turn_buffers: Any
    _users_with_dream_events: Any
    auto_save_enabled: Any
    bank_id_for: Any
    burst_enabled: Any
    client: Any
    config: Any
    db_handle: Any
    dream_enabled: Any
    gc_enabled: Any
    is_active: Any
    memory_pipeline_enabled: Any
    openai: Any

    def get_background_tasks(self) -> List[BackgroundTask]:
        tasks = [
            BackgroundTask(
                name="finalize_worker",
                interval_seconds=HINDSIGHT_FINALIZE_WORKER_INTERVAL_SECONDS,
                coroutine_factory=self._finalize_tick,
            ),
        ]
        if self.burst_enabled:
            tasks.append(
                BackgroundTask(
                    name="burst_sweep",
                    interval_seconds=max(
                        1,
                        int(self.config.get(
                            'hindsight_burst_sweep_interval_seconds',
                            HINDSIGHT_BURST_SWEEP_INTERVAL_SECONDS,
                        )),
                    ),
                    coroutine_factory=self._burst_sweep_tick,
                )
            )
        if self.dream_enabled:
            tasks.append(
                BackgroundTask(
                    name="dream_worker",
                    interval_seconds=max(
                        1,
                        int(self.config.get(
                            'hindsight_dream_interval_seconds',
                            HINDSIGHT_DREAM_WORKER_INTERVAL_SECONDS,
                        )),
                    ),
                    coroutine_factory=self._dream_tick,
                )
            )
        if self.gc_enabled:
            tasks.append(
                BackgroundTask(
                    name="memory_gc",
                    interval_seconds=max(
                        60,
                        int(self.config.get(
                            'hindsight_gc_interval_seconds',
                            _pkg_attr('HINDSIGHT_GC_INTERVAL_SECONDS', HINDSIGHT_GC_INTERVAL_SECONDS),
                        )),
                    ),
                    coroutine_factory=self._gc_tick,
                )
            )
        return tasks

    async def _gc_tick(self, *, application=None) -> None:
        """Periodic garbage collection for Hindsight SQLite tables."""
        if not self.gc_enabled or self.db_handle is None:
            return
        ttl_days = max(
            1,
            int(self.config.get(
                'hindsight_gc_ttl_days',
                _pkg_attr('HINDSIGHT_GC_TTL_DAYS', HINDSIGHT_GC_TTL_DAYS),
            )),
        )
        stale_dream_seconds = max(
            60,
            int(self.config.get(
                'hindsight_dream_run_stale_seconds',
                _pkg_attr('HINDSIGHT_DREAM_RUN_STALE_SECONDS', HINDSIGHT_DREAM_RUN_STALE_SECONDS),
            )),
        )
        try:
            stats = await self._db_run_sync(self._run_gc_sync, ttl_days, stale_dream_seconds)
            if isinstance(stats, dict) and any(stats.values()):
                logger.info("Hindsight memory GC completed: %s", stats)
        except Exception:
            logger.exception("Failed to run Hindsight memory GC")

    async def on_session_before_delete(self, payload: SessionBeforeDeletePayload) -> None:
        """Blocking hook: enqueue a finalize job for the session being deleted."""
        if not self.is_active or not self.auto_save_enabled:
            return
        if not payload.session_id or not payload.messages:
            return
        if self.db_handle is None:
            logger.warning("on_session_before_delete fired but db_handle is None")
            return
        # Persisted shape mirrors the legacy ``Database.create_hindsight_finalize_job``
        # writer: ``{"messages": [...]}`` so the worker's reader stays compatible.
        messages = [dict(message) for message in payload.messages if isinstance(message, dict)]
        user_id = int(payload.user_id)
        chat_id = getattr(payload, "chat_id", None)
        if getattr(payload, "was_active", None) is not None and getattr(payload, "is_deletion", True) and chat_id is not None:
            keys = [key for key in list(self._turn_buffers)
                    if key[0] != user_id and key[1] == int(chat_id) and key[3] == payload.session_id]
            for key in keys:
                async with self._memory_user_lock(key[0]):
                    await self._flush_turn_buffer(key, session_created_at=payload.session_created_at)
        async with self._memory_user_lock(user_id):
            inserted = await self._db_run_sync(
                self._enqueue_finalize_job_sync,
                user_id,
                payload.session_id,
                messages,
                **({"session_created_at": payload.session_created_at}
                   if getattr(payload, "session_created_at", None) is not None else {}),
            )
            self._discard_session_turn_buffers_locked(user_id, chat_id, payload.session_id)
            if not inserted:
                return
        await self._append_memory_event(
            "session_before_delete",
            user_id=payload.user_id,
            session_id=payload.session_id,
            payload={"message_count": len(payload.messages)},
        )
        logger.info(
            "Queued Hindsight finalize job for user_id=%s session_id=%s",
            payload.user_id,
            payload.session_id,
        )

    async def _finalize_tick(self, *, application=None) -> None:
        """Single iteration of the finalize worker; called by ``BackgroundTask``."""
        if not self.is_active or not self.auto_save_enabled:
            return
        if self.db_handle is None:
            return

        try:
            jobs = await self._db_run_sync(self._claim_finalize_jobs_sync)
        except Exception:
            logger.exception("Failed to claim Hindsight finalize jobs")
            return

        for job in jobs:
            try:
                user_id = int(job["user_id"])
                async with self._memory_user_lock(user_id):
                    clear_generation = await self._db_run_sync(
                        self._current_clear_generation_sync,
                        user_id,
                    )
                    if int(job.get("clear_generation") or 0) < clear_generation:
                        await self._db_run_sync(
                            self._mark_finalize_job_done_sync, job["id"], 0,
                        )
                        continue
                extract_kwargs: Dict[str, Any] = {"raise_on_error": True}
                if job.get("autonomous"):
                    extract_kwargs["autonomous"] = True
                items = await self._extract_session_memory_items(
                    job["user_id"],
                    job["session_id"],
                    job["messages"],
                    **extract_kwargs,
                )
                async with self._memory_user_lock(user_id):
                    clear_generation = await self._db_run_sync(
                        self._current_clear_generation_sync,
                        user_id,
                    )
                    if int(job.get("clear_generation") or 0) < clear_generation:
                        saved_count = 0
                    elif not items:
                        saved_count = 0
                    else:
                        # Burst jobs use a distinct document_id suffix so they don't
                        # collide with the session-close job's "-final" document_id
                        # for the same session_id (their transcripts can overlap).
                        retain_kwargs: Dict[str, Any] = {"async_store": False}
                        if job.get("kind") == "burst":
                            retain_kwargs["document_id_suffix"] = f"burst-{job['id']}"
                        saved_count = await self._retain_session_memory_items(
                            job["user_id"],
                            job["session_id"],
                            items,
                            **retain_kwargs,
                        )
                    await self._db_run_sync(
                        self._mark_finalize_job_done_sync, job["id"], saved_count,
                    )
                logger.info(
                    "Processed Hindsight finalize job id=%s user_id=%s session_id=%s saved_count=%s",
                    job["id"], job["user_id"], job["session_id"], saved_count,
                )
            except Exception as exc:
                try:
                    await self._db_run_sync(self._mark_finalize_job_failed_sync, job["id"], str(exc))
                except Exception:
                    logger.exception(
                        "Failed to mark Hindsight finalize job %s as failed", job["id"],
                    )
                logger.warning(
                    "Hindsight finalize job failed id=%s user_id=%s session_id=%s: %s",
                    job["id"], job["user_id"], job["session_id"], exc,
                )

    async def on_user_message(self, payload: UserMessagePayload) -> None:
        await self._append_memory_event(
            "user_message",
            user_id=payload.user_id,
            chat_id=payload.chat_id,
            request_id=payload.request_id,
            role="user",
            text=payload.text,
            payload={
                "has_image": payload.has_image,
                "has_voice": payload.has_voice,
                "is_command": payload.is_command,
                "ts": payload.ts,
            },
        )
        if not payload.is_command and (payload.text or "").strip():
            await self._record_turn_message(payload.user_id, payload.chat_id, "user", payload.text, session_id=getattr(payload, "session_id", None))

    async def on_assistant_response(self, payload: AssistantResponsePayload) -> None:
        await self._append_memory_event(
            "assistant_response",
            user_id=payload.user_id,
            chat_id=payload.chat_id,
            request_id=payload.request_id,
            role="assistant",
            text=payload.text,
            payload={
                "tokens": payload.tokens,
                "model": payload.model,
                "ts": payload.ts,
            },
        )
        await self._record_turn_message(
            payload.user_id, payload.chat_id, "assistant", payload.text, is_turn_end=True,
            autonomous=getattr(payload, "autonomous", False), session_id=getattr(payload, "session_id", None),
        )

    async def on_session_reset(self, payload: SessionResetPayload) -> None:
        # Note: intentionally does not touch ``_turn_buffers``. This event fires on
        # almost every turn (reason="request_start"/"final_delivery" — see
        # telegram_bot.py's dispatch sites), not only on an actual session reset;
        # treating it as a drain/clear trigger would defeat burst batching.
        await self._append_memory_event(
            "session_reset",
            user_id=payload.user_id,
            chat_id=payload.chat_id,
            payload={
                "reason": payload.reason,
                "terminal_only": payload.terminal_only,
            },
        )

    # ---- Turn-buffer burst extraction --------------------------------------
    # Accumulates turns between assistant replies and flushes them into the same
    # finalize-job queue used by session-close (see ``_enqueue_finalize_job_sync``).
    # The flush itself never calls the model — extraction stays solely in
    # ``_finalize_tick``. All buffer mutation happens under ``_memory_user_lock``;
    # ``_flush_turn_buffer`` assumes the caller already holds it.

    async def _record_turn_message(
        self,
        user_id: int | None,
        chat_id: int,
        role: str,
        text: str,
        *,
        is_turn_end: bool = False,
        autonomous: bool = False,
        session_id: str | None = None,
    ) -> None:
        if user_id is None or not session_id or not self._burst_active():
            return
        key = (int(user_id), int(chat_id), bool(autonomous), session_id)
        async with self._memory_user_lock(int(user_id)):
            buf = self._turn_buffers.get(key)
            if buf is None:
                self._evict_oldest_turn_buffer_if_full()
                buf = self._turn_buffers.setdefault(key, _TurnBuffer())
            buf.messages.append({"role": role, "content": text})
            buf.last_activity_ts = time.monotonic()
            self._trim_turn_buffer_messages(key, buf)
            if is_turn_end:
                buf.turn_count += 1
                max_turns = max(1, int(self.config.get('hindsight_burst_max_turns', 10)))
                if buf.turn_count >= max_turns:
                    await self._flush_turn_buffer(key)

    def _trim_turn_buffer_messages(self, key: tuple[int, int, bool, str], buf: "_TurnBuffer") -> None:
        """Cap a single buffer's message list at ``hindsight_burst_max_buffer_messages``,
        dropping the oldest messages once exceeded. Guards against a single
        (user, chat) pair growing unbounded if flushes keep failing."""
        max_messages = max(1, int(self.config.get('hindsight_burst_max_buffer_messages', 200)))
        if len(buf.messages) <= max_messages:
            return
        dropped = len(buf.messages) - max_messages
        del buf.messages[:dropped]
        logger.warning(
            "Hindsight burst buffer for user_id=%s chat_id=%s exceeded %s messages; dropped %s oldest",
            key[0], key[1], max_messages, dropped,
        )

    def _evict_oldest_turn_buffer_if_full(self) -> None:
        """Cap the number of distinct buffered keys at
        ``hindsight_burst_max_buffers``. Called only before inserting a new
        key. Evicts the entry with the oldest ``last_activity_ts``, skipping
        keys whose user lock is currently held (mirrors the eviction guard in
        ``_memory_user_lock``) to avoid racing a concurrent flush/drain for
        that user."""
        max_buffers = max(1, int(self.config.get('hindsight_burst_max_buffers', 5000)))
        if len(self._turn_buffers) < max_buffers:
            return
        candidates = sorted(self._turn_buffers.items(), key=lambda kv: kv[1].last_activity_ts)
        for old_key, _ in candidates:
            lock = self._memory_user_locks.get(old_key[0])
            if lock is not None and lock.locked():
                continue
            self._turn_buffers.pop(old_key, None)
            logger.warning(
                "Hindsight burst buffer dict exceeded %s keys; evicted oldest key=%s",
                max_buffers, old_key,
            )
            return

    async def _flush_turn_buffer(self, key: tuple[int, int, bool, str], *, session_created_at: str | None = None) -> None:
        """Flush the buffer for ``key`` into a burst finalize job. Caller must
        already hold ``_memory_user_lock(key[0])`` — this method does not take it
        (the lock is not reentrant).

        The key is popped only *after* the finalize job attempt completes
        (successfully or with a legitimate no-op). If the DB call raises, the
        buffer is left in place for a later retry."""
        buf = self._turn_buffers.get(key)
        if buf is None or not buf.messages:
            return
        user_id, chat_id, autonomous, session_id = key
        if not autonomous and not any(
            m.get("role") == "user" and str(m.get("content") or "").strip()
            for m in buf.messages
        ):
            self._turn_buffers.pop(key, None)
            return
        enqueue_kwargs: Dict[str, Any] = {"kind": "burst", "session_owner_id": chat_id}
        if session_created_at is not None:
            enqueue_kwargs["session_created_at"] = session_created_at
        if autonomous:
            enqueue_kwargs["autonomous"] = True
        try:
            inserted = await self._db_run_sync(
                self._enqueue_finalize_job_sync,
                user_id,
                session_id,
                list(buf.messages),
                **enqueue_kwargs,
            )
        except Exception:
            logger.exception(
                "Hindsight burst flush failed for user_id=%s chat_id=%s; buffer retained",
                user_id, chat_id,
            )
            return
        self._turn_buffers.pop(key, None)
        if inserted:
            logger.info(
                "Queued Hindsight burst finalize job for user_id=%s chat_id=%s session_id=%s turns=%s",
                user_id, chat_id, session_id, buf.turn_count,
            )

    async def _burst_sweep_tick(self, *, application=None) -> None:
        """Periodic sweep: flush buffers that have been quiet for
        ``hindsight_burst_quiet_seconds``. Registered via ``get_background_tasks``."""
        if not self._burst_active():
            return
        quiet_seconds = float(self.config.get('hindsight_burst_quiet_seconds', 180))
        now = time.monotonic()
        # Snapshot keys: the dict may be mutated concurrently by on_user_message/
        # on_assistant_response while we iterate other users' entries below.
        for key in list(self._turn_buffers.keys()):
            user_id = key[0]
            async with self._memory_user_lock(int(user_id)):
                # Re-read under the lock: a new turn may have refreshed
                # last_activity_ts (or flushed the buffer already) since the snapshot.
                buf = self._turn_buffers.get(key)
                if buf is None:
                    continue
                if (now - buf.last_activity_ts) < quiet_seconds:
                    continue
                # Avoid splitting an in-flight user->assistant turn when a long tool run
                # exceeds quiet_seconds: wait for the assistant reply unless it has been
                # idle for a much longer fallback window (4x quiet_seconds).
                if (
                    not key[2]
                    and buf.messages
                    and buf.messages[-1].get("role") == "user"
                    and (now - buf.last_activity_ts) < (quiet_seconds * 4)
                ):
                    continue
                # One failing key must not abort the sweep for other users.
                try:
                    await self._flush_turn_buffer(key)
                except Exception:
                    logger.exception("Hindsight burst sweep failed for key=%s; buffer retained", key)

    async def _drain_user_turn_buffers(self, user_id: int) -> None:
        """Flush all buffered keys for ``user_id`` (any chat_id)."""
        keys = [key for key in list(self._turn_buffers.keys()) if key[0] == int(user_id)]
        if not keys:
            return
        async with self._memory_user_lock(int(user_id)):
            for key in keys:
                if key in self._turn_buffers:
                    try:
                        await self._flush_turn_buffer(key)
                    except Exception:
                        logger.exception("Hindsight burst drain failed for key=%s; buffer retained", key)

    async def _drain_all_turn_buffers(self) -> None:
        """Flush every buffered key, regardless of user. Used on shutdown."""
        for key in list(self._turn_buffers.keys()):
            user_id = key[0]
            async with self._memory_user_lock(int(user_id)):
                if key in self._turn_buffers:
                    # Shutdown drain: one failing user must not strand the rest.
                    try:
                        await self._flush_turn_buffer(key)
                    except Exception:
                        logger.exception("Hindsight burst drain failed for key=%s; buffer retained", key)

    def _discard_user_turn_buffers_locked(self, user_id: int) -> None:
        """Drop (not flush) all buffered keys for ``user_id`` (any chat_id).
        Caller must already hold ``_memory_user_lock(user_id)`` — this does
        not take it (the lock is not reentrant). Used by ``_clear_memory``."""
        for key in [key for key in list(self._turn_buffers.keys()) if key[0] == int(user_id)]:
            self._turn_buffers.pop(key, None)

    def _discard_session_turn_buffers_locked(
        self, user_id: int, chat_id: int | None, session_id: str,
    ) -> None:
        """Drop non-autonomous turn buffers for a session that was just enqueued
        as a ``session_close`` finalize job. Autonomous buffers are preserved
        because ``session_close`` does not replace autonomous extraction."""
        target_uid = int(user_id)
        target_cid = int(chat_id) if chat_id is not None else None
        for key in list(self._turn_buffers.keys()):
            uid, cid, autonomous, buffered_session_id = key
            if uid == target_uid and autonomous is False and buffered_session_id == session_id and (target_cid is None or cid == target_cid):
                self._turn_buffers.pop(key, None)

    async def _dream_tick(self, *, application=None) -> None:
        if not self.memory_pipeline_enabled or self.openai is None:
            return

        try:
            await self._db_run_sync(self._merge_duplicate_candidates_sync)
            users = await self._users_with_dream_events()
        except Exception:
            logger.exception("Failed to find Hindsight dream events")
            return

        for user in users:
            run_id = None
            user_id = int(user["user_id"])
            end_event_id = int(user.get("max_event_id") or 0)
            try:
                async with self._memory_user_lock(user_id):
                    events = await self._fetch_dream_events(
                        user_id,
                        int(user.get("last_event_id") or 0),
                    )
                    if not events:
                        continue
                    start_event_id = int(events[0]["id"])
                    end_event_id = int(events[-1]["id"])
                    input_summary = self._render_dream_events(events)
                    run_id = await self._db_run_sync(
                        self._create_dream_run_sync,
                        user_id,
                        start_event_id,
                        end_event_id,
                        input_summary,
                    )
                    existing = await self._fetch_dream_base_documents(user_id)
                documents = await self._extract_dream_documents(input_summary, existing, user_id=user_id)
                existing_by_path = {doc["path"]: doc for doc in existing}
                consolidated_documents = []
                for doc in documents:
                    prior_doc = existing_by_path.get(doc["path"])
                    if prior_doc is None:
                        # New path: no prior document to consolidate against.
                        consolidated_documents.append(doc)
                        continue
                    # Existing path: one extra targeted model call replaces the
                    # extractor's full-rewrite proposal with a merged body, so a
                    # single dream pass can't silently drop earlier facts.
                    merged_body = await self._consolidate_dream_document(prior_doc, input_summary, user_id=user_id)
                    if merged_body is None:
                        continue
                    consolidated_documents.append({**doc, "content": merged_body})
                documents = consolidated_documents
                output_json = json.dumps(
                    {"documents": documents},
                    ensure_ascii=False,
                    default=str,
                )
                async with self._memory_user_lock(user_id):
                    await self._db_run_sync(
                        self._complete_dream_run_sync,
                        run_id,
                        user_id,
                        end_event_id,
                        documents,
                        output_json,
                    )
            except Exception as exc:
                if run_id is not None:
                    try:
                        await self._db_run_sync(self._mark_dream_run_failed_sync, run_id, str(exc))
                    except Exception:
                        logger.exception("Failed to mark Hindsight dream run as failed")
                try:
                    await self._db_run_sync(self._record_dream_failure_sync, user_id, end_event_id)
                except Exception:
                    logger.exception("Failed to record Hindsight dream failure for user_id=%s", user_id)
                logger.warning(
                    "Hindsight dream run failed user_id=%s run_id=%s: %s",
                    user_id,
                    run_id,
                    exc,
                )
        await self._save_candidate_documents()

    async def _save_candidate_documents(self) -> None:
        """Отправить выводы разбора в память. Неотправленные остаются до следующего прохода."""
        candidates = await self.db_handle.fetch_all(
            "SELECT id, user_id FROM hindsight_memory_documents WHERE status = 'candidate' ORDER BY id"
        )
        for candidate in candidates:
            try:
                await self._save_candidate_document(int(candidate["user_id"]), int(candidate["id"]))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to save memory document id=%s user_id=%s, will retry: %s",
                    candidate["id"], candidate["user_id"], exc,
                )

    async def _save_candidate_document(self, user_id: int, document_id: int) -> bool:
        async with self._memory_user_lock(user_id):
            row = await self._db_run_sync(
                self._load_candidate_for_approval_sync, user_id, document_id,
            )
            if not row:
                return False
            if await self._retain_memory_document(user_id, row) != 1:
                # Фильтр личных данных не пропустит этот текст и при повторе
                logger.warning(
                    "Memory document id=%s user_id=%s discarded by the sensitive data filter", document_id, user_id,
                )
                await self._db_run_sync(self._discard_candidate_sync, user_id, document_id)
                return False
            return await self._db_run_sync(
                self._finalize_candidate_approval_sync,
                user_id,
                int(row["id"]),
                str(row["path"]),
            )

    def _render_dream_events(self, events: list[dict[str, Any]]) -> str:
        lines = []
        for event in events:
            head = f"[{event['id']}] {event.get('created_at') or ''} {event.get('event_type')}"
            role = event.get("role")
            if role:
                head += f" role={role}"
            request_id = event.get("request_id")
            if request_id:
                head += f" request_id={request_id}"
            lines.append(head)
            text = (event.get("text_preview") or "").strip()
            if text:
                lines.append(f"  text: {text}")
            payload_json = event.get("payload_json")
            if payload_json and payload_json != "{}":
                lines.append(f"  payload: {payload_json}")
        return "\n".join(lines)

    async def _extract_dream_documents(
        self,
        rendered_events: str,
        existing_documents: list[dict[str, Any]],
        *,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        existing = self._render_existing_documents(existing_documents)
        response = await self.openai.chat_completion(
            model=self.openai.config.get('light_model') or self.openai.config.get('model'),
            messages=[
                {"role": "system", "content": HINDSIGHT_DREAM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "<existing_memory_documents>\n"
                        f"{existing}\n"
                        "</existing_memory_documents>\n\n"
                        "<new_events>\n"
                        f"{rendered_events}\n"
                        "</new_events>\n\n"
                        "Return the result as JSON."
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=4000,
            json_mode=True,
            stream=False,
            usage_user_id=user_id,
            usage_source="hindsight",
        )
        content = first_choice_or_raise(response).message.content or ""
        return self._parse_dream_documents(content)

    @staticmethod
    def _render_existing_documents(documents: list[dict[str, Any]]) -> str:
        if not documents:
            return "(no approved memory documents)"
        parts = []
        limit = 2000
        for doc in documents:
            content = str(doc.get('content') or '')
            if len(content) > limit:
                content = content[:limit] + f"...[truncated {len(content) - limit} chars]"
            parts.append(
                f"### {doc.get('path')} v{doc.get('version')}\n"
                f"kind: {doc.get('kind')}\n"
                f"{content}"
            )
        return "\n\n".join(parts)

    async def _consolidate_dream_document(
        self,
        prior_doc: dict[str, Any],
        rendered_events: str,
        *,
        user_id: int | None = None,
    ) -> str | None:
        """Consolidate *prior_doc* against *rendered_events* with one extra,
        targeted model call (UPDATE/DELETE/ADD actions) instead of letting the
        dream extractor silently overwrite the whole document body. Returns the
        merged body, or None when nothing should change (model said NONE, or
        the response was unparseable/produced no effective change) so the
        caller can skip creating a candidate for this path."""
        body = str(prior_doc.get("content") or "")
        numbered = _render_numbered_bullets(body)
        response = await self.openai.chat_completion(
            model=self.openai.config.get('light_model') or self.openai.config.get('model'),
            messages=[
                {"role": "system", "content": HINDSIGHT_CONSOLIDATION_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "<document>\n"
                        f"{numbered}\n"
                        "</document>\n\n"
                        "<new_events>\n"
                        f"{rendered_events}\n"
                        "</new_events>"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=2000,
            stream=False,
            usage_user_id=user_id,
            usage_source="hindsight",
        )
        content = first_choice_or_raise(response).message.content or ""
        actions = parse_consolidation_actions(content)
        if not actions:
            return None
        updated = apply_consolidation_actions(body, actions)
        return updated if updated != body else None

    def _parse_dream_documents(self, content: str) -> list[dict[str, Any]]:
        text = (content or "").strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Dream extractor returned no JSON object")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("Dream extractor returned invalid JSON") from exc

        raw_docs = data.get("documents") if isinstance(data, dict) else None
        if not isinstance(raw_docs, list):
            raise ValueError("Dream extractor returned missing documents list")

        allowed_kinds = {"profile", "project", "tool", "mistake", "general", LESSON_KIND}
        max_docs = max(1, int(self.config.get('hindsight_dream_max_documents', 5)))
        documents = []
        for raw in raw_docs[:max_docs]:
            if not isinstance(raw, dict):
                continue
            path = str(raw.get("path") or "").strip().strip("/")
            kind = str(raw.get("kind") or "general").strip().lower()
            body = str(raw.get("content") or "").strip()
            if not path or not body or kind not in allowed_kinds:
                continue
            _, redactions = self._redact_text(body)
            if (
                not HINDSIGHT_MEMORY_PATH_PATTERN.fullmatch(path)
                or redactions
                or self._looks_sensitive_memory(body)
            ):
                continue
            document = {"path": path, "kind": kind, "content": body}
            if kind == LESSON_KIND:
                document["lesson_type"] = LESSON_TYPE_CANDIDATE
            documents.append(document)
        return documents

    async def finalize_session_memory(
        self,
        user_id: int,
        session_id: str | None,
        messages: list[dict[str, Any]],
        *,
        raise_on_error: bool = False,
        async_store: bool | None = None,
        autonomous: bool = False,
    ) -> int:
        items = await self._extract_session_memory_items(
            user_id,
            session_id,
            messages,
            raise_on_error=raise_on_error,
            autonomous=autonomous,
        )
        if not items:
            return 0
        try:
            return await self._retain_session_memory_items(
                user_id,
                session_id,
                items,
                async_store=async_store,
            )
        except Exception as e:
            logger.warning(
                "Hindsight session finalize failed for user_id=%s session_id=%s: %s",
                user_id, session_id, e,
            )
            if raise_on_error:
                raise
            return 0

    async def _extract_session_memory_items(
        self,
        user_id: int,
        session_id: str | None,
        messages: list[dict[str, Any]],
        *,
        raise_on_error: bool = False,
        autonomous: bool = False,
    ) -> list[dict[str, Any]]:
        if not session_id or not self.is_active or not self.auto_save_enabled:
            return []
        try:
            transcript = self._session_transcript_for_hindsight(messages, autonomous=autonomous)
            if not transcript:
                logger.info(
                    "Skipped Hindsight extraction (empty transcript) for user_id=%s session_id=%s",
                    user_id, session_id,
                )
                return []
            return await self._extract_hindsight_memory_items(
                transcript,
                autonomous=autonomous,
                user_id=user_id,
            )
        except Exception as e:
            logger.warning(
                "Hindsight session extraction failed for user_id=%s session_id=%s: %s",
                user_id, session_id, e,
            )
            if raise_on_error:
                raise
            return []

    async def _retain_session_memory_items(
        self,
        user_id: int,
        session_id: str | None,
        items: list[dict[str, Any]],
        *,
        async_store: bool | None = None,
        document_id_suffix: str = "final",
    ) -> int:
        if not items or not session_id:
            return 0
        document_id = f"telegram-{user_id}-{session_id}-{document_id_suffix}"
        try:
            await self._retain_hindsight_items(
                user_id=user_id,
                chat_id=user_id,
                session_id=session_id,
                items=items,
                mode="session_close",
                document_id=document_id,
                async_store=async_store,
            )
        except HindsightError as e:
            if not self._is_duplicate_document_id_error(e):
                raise
            retry_session_id = f"{session_id}-{uuid.uuid4().hex[:8]}"
            retry_document_id = f"telegram-{user_id}-{retry_session_id}-{document_id_suffix}"
            logger.warning(
                "Retrying Hindsight session finalize with new session_id after duplicate document_id "
                "for user_id=%s session_id=%s retry_session_id=%s",
                user_id, session_id, retry_session_id,
            )
            await self._retain_hindsight_items(
                user_id=user_id,
                chat_id=user_id,
                session_id=retry_session_id,
                items=items,
                mode="session_close",
                document_id=retry_document_id,
                async_store=async_store,
            )
        return len(items)

    @staticmethod
    def _is_duplicate_document_id_error(error: Exception) -> bool:
        return "duplicate document_id" in str(error).lower()

    def _session_transcript_for_hindsight(
        self,
        messages: list[dict[str, Any]],
        *,
        autonomous: bool = False,
    ) -> str:
        lines: list[tuple[str, str]] = []
        for msg in messages:
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        if item.strip():
                            parts.append(item.strip())
                    elif isinstance(item, dict) and isinstance(item.get("text"), str):
                        if item["text"].strip():
                            parts.append(item["text"].strip())
                text = "\n".join(parts)
            else:
                text = str(content or "")
            text = text.strip()
            if not text:
                continue
            max_chars = (
                HINDSIGHT_MAX_ASSISTANT_MESSAGE_CHARS
                if role == "assistant" and not autonomous
                else HINDSIGHT_MAX_MESSAGE_CHARS
            )
            if len(text) > max_chars:
                text = text[:max_chars].rstrip() + " ... [truncated]"
            text, _redactions = self._redact_text(text)
            if not text.strip():
                continue
            lines.append((role, f"{role}: {text}"))
        if not lines:
            return ""
        # Keep the newest messages within the character budget so long sessions
        # never burn tens of thousands of tokens on stale/oversized history.
        selected: list[str] = []
        selected_has_user = False
        total_chars = 0
        for role, entry in reversed(lines):
            addition = len(entry) + (2 if selected else 0)
            if selected and (total_chars + addition) > HINDSIGHT_MAX_TRANSCRIPT_CHARS:
                break
            selected.append(entry)
            if role == "user":
                selected_has_user = True
            total_chars += addition
        # Extractor PROVENANCE forbids deriving user facts from assistant-only text.
        if not autonomous and not selected_has_user:
            return ""
        selected.reverse()
        return "\n\n".join(selected)

    async def _retain_hindsight_items(
        self,
        chat_id: int,
        user_id: int,
        items: list[dict[str, Any]],
        session_id: str | None,
        mode: str,
        document_id: str | None = None,
        async_store: bool | None = None,
    ) -> int:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        bank_id = self.bank_id_for(user_id)
        normalized = []
        for item in items:
            content_text = str(item.get("content") or "").strip()
            context_text = str(item.get("context") or "Auto-extracted from a Telegram bot conversation.").strip()
            if (
                not content_text
                or self._looks_sensitive_memory(content_text)
                or self._looks_sensitive_memory(context_text)
            ):
                continue
            content_text, content_redactions = self._redact_text(content_text)
            context_text, context_redactions = self._redact_text(context_text)
            if content_redactions or context_redactions or not content_text.strip():
                continue
            raw_tags = item.get("tags")
            tags = raw_tags if isinstance(raw_tags, list) else []
            tags = [str(tag).strip() for tag in tags if str(tag).strip() and not self._looks_sensitive_memory(str(tag))]
            for tag in ("telegram", "auto_memory", f"user:{user_id}"):
                if tag not in tags:
                    tags.append(tag)

            retained_item = {
                "content": content_text,
                "context": context_text,
                "timestamp": now,
                "tags": tags,
                "metadata": {
                    "source": "telegram_bot",
                    "chat_id": str(chat_id),
                    "user_id": str(user_id),
                    "session_id": str(session_id or ""),
                    "mode": mode,
                },
            }
            memory_type = str(item.get("type") or "").strip()
            if memory_type and memory_type != LESSON_TYPE_CANDIDATE:
                retained_item["type"] = memory_type
            if document_id is None:
                retained_item["document_id"] = f"telegram-{user_id}-{session_id or chat_id}-{uuid.uuid4().hex}"
            normalized.append(retained_item)

        if not normalized:
            return 0
        if document_id is not None:
            for index, retained_item in enumerate(normalized, start=1):
                retained_item["document_id"] = (
                    document_id if len(normalized) == 1 else f"{document_id}-{index}"
                )

        assert self.client is not None
        await self.client.retain_memories(
            bank_id,
            normalized,
            async_store=bool(self.config.get('hindsight_async_store', True)) if async_store is None else async_store,
        )
        logger.info("Saved %s Hindsight memory item(s) to bank %s", len(normalized), bank_id)
        return len(normalized)

    async def _extract_hindsight_memory_items(
        self, transcript: str, *, autonomous: bool = False, user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        system_content = (
            f"{HINDSIGHT_EXTRACTOR_PROMPT}\n\n{AUTONOMOUS_EXTRACTION_ADDENDUM}"
            if autonomous
            else HINDSIGHT_EXTRACTOR_PROMPT
        )
        messages = [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": (
                    "<session_transcript>\n"
                    f"{transcript}\n"
                    "</session_transcript>\n\n"
                    "Return the result as JSON."
                ),
            },
        ]
        response = await self.openai.chat_completion(
            model=self.openai.config.get('light_model') or self.openai.config.get('model'),
            messages=messages,
            temperature=0.0,
            max_tokens=4000,
            json_mode=True,
            stream=False,
            usage_user_id=user_id,
            usage_source="hindsight",
        )
        content = first_choice_or_raise(response).message.content or ""
        items = self._parse_hindsight_memory_items(content)
        if not items:
            logger.info("Hindsight extractor returned no memory items. content_preview=%r", content[:300])
        return items

    def _parse_hindsight_memory_items(self, content: str) -> list[dict[str, Any]]:
        text = (content or "").strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return []

        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return []

        raw_items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(raw_items, list):
            return []

        max_items = int(self.config.get('hindsight_max_auto_save_items', 5))
        items = []
        for item in raw_items[:max_items]:
            if not isinstance(item, dict):
                continue
            content_text = str(item.get("content") or "").strip()
            context_text = str(item.get("context") or "").strip()
            if (
                not content_text
                or self._looks_sensitive_memory(content_text)
                or self._looks_sensitive_memory(context_text)
            ):
                continue
            content_text, content_redactions = self._redact_text(content_text)
            context_text, context_redactions = self._redact_text(context_text)
            if content_redactions or context_redactions or not content_text.strip():
                continue
            parsed: dict[str, Any] = {
                "content": content_text,
                "context": context_text,
            }
            tags = item.get("tags")
            if isinstance(tags, list):
                parsed["tags"] = [
                    str(tag).strip()
                    for tag in tags
                    if str(tag).strip() and not self._looks_sensitive_memory(str(tag))
                ]
            items.append(parsed)
        return items

    async def _retain_memory_document(self, user_id: int, row: dict[str, Any]) -> int:
        path = str(row.get("path") or "")
        version = int(row.get("version") or 1)
        path_hash = hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]
        tags = [
            "dream_memory",
            "memory_document",
            f"version:{version}",
            f"kind:{row.get('kind')}",
            f"path:{path}",
        ]
        item: Dict[str, Any] = {
            "content": str(row.get("content") or ""),
            "context": "Approved dream memory document.",
            "tags": tags,
        }
        if row.get("kind") == LESSON_KIND:
            tags.extend(["lesson", "verified"])
        return await self._retain_hindsight_items(
            chat_id=user_id,
            user_id=user_id,
            session_id=None,
            mode="memory_document_approved",
            document_id=f"telegram-{user_id}-memory-{path_hash}",
            items=[item],
            async_store=False,
        )
