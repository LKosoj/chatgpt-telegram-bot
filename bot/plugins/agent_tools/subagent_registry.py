import asyncio
import copy
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

from .subagent_store import SubagentStore

SUBAGENT_ACTIVE_STATUSES = frozenset({"queued", "running", "waiting_input"})
SUBAGENT_TERMINAL_STATUSES = frozenset({"completed", "error", "timeout", "cancelled", "interrupted"})
SUBAGENT_ALL_STATUSES = SUBAGENT_ACTIVE_STATUSES | SUBAGENT_TERMINAL_STATUSES

DEFAULT_FINISHED_TTL_SECONDS = 1800.0
DEFAULT_UNREAD_TTL_SECONDS = 7 * 86400.0
DEFAULT_MAX_RUNS_PER_SCOPE = 50
DEFAULT_MAX_RECENT_STEPS = 20
DEFAULT_MAX_INBOX_SIZE = 20
DEFAULT_MAX_STEP_NOTE_CHARS = 300
DEFAULT_MAX_MESSAGE_CHARS = 4000
DEFAULT_MAX_SUMMARY_CHARS = 1500
SUMMARY_GROUP_COLLAPSE_SIZE = 4


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def _collapse_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def _is_valid_scope(scope: Any) -> bool:
    return isinstance(scope, str) and bool(scope)


def _copy_pending_question(pq: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if pq is None:
        return None
    copied = dict(pq)
    if "options" in copied and copied["options"] is not None:
        copied["options"] = list(copied["options"])
    return copied


@dataclass
class SubagentRunRecord:
    run_id: str
    subagent_id: str
    role: str
    task: str
    scope: str
    chat_id: Optional[int] = None
    user_id: Optional[int] = None
    session_id: Optional[str] = None
    model: Optional[str] = None
    background: bool = False
    status: str = "running"
    rounds_used: int = 0
    max_rounds: int = 0
    current_action: str = ""
    recent_steps: List[Dict[str, Any]] = field(default_factory=list)
    pending_question: Optional[Dict[str, Any]] = None
    inbox: List[Dict[str, Any]] = field(default_factory=list)
    answer_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    finished_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    input_or_finish_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    task_handle: Optional[asyncio.Task[Any]] = field(default=None, repr=False)
    result: Optional[str] = None
    error: Optional[str] = None
    published: List[Dict[str, Any]] = field(default_factory=list)
    partial_artifacts: List[str] = field(default_factory=list)
    published_count: int = 0
    created_at: float = 0.0
    started_at: float = 0.0
    updated_at: float = 0.0
    finished_at: Optional[float] = None
    duration_ms: Optional[int] = None
    unacknowledged: bool = False
    group_id: Optional[str] = None
    position: int = 0
    executed_checks: List[Dict[str, Any]] = field(default_factory=list)
    settings: Optional[Dict[str, Any]] = None
    transcript: Optional[List[Dict[str, Any]]] = field(default=None, repr=False)
    observed_paths: List[str] = field(default_factory=list)
    # Когда запись подняли из базы: срок хранения в памяти считается не раньше этого
    _retained_from: float = field(default=0.0, repr=False)
    # Прерван остановкой этого процесса: ожидающий в wait результат ещё не прочитал
    _stopped: bool = field(default=False, repr=False)
    _pending_answer: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _started_monotonic: float = field(default=0.0, repr=False)
    # Запись закончили раньше самой задачи (отмена, остановка): итог субагента ещё примут
    _outcome_pending: bool = field(default=False, repr=False)
    # Сколько раз запуск продолжали
    attempt: int = field(default=0, repr=False)

    @property
    def is_active(self) -> bool:
        return self.status in SUBAGENT_ACTIVE_STATUSES

    @property
    def is_finished(self) -> bool:
        return self.status in SUBAGENT_TERMINAL_STATUSES


class SubagentRegistry:
    """In-memory registry for tracking live and recently finished subagent runs."""

    def __init__(
        self,
        *,
        finished_ttl_seconds: float = DEFAULT_FINISHED_TTL_SECONDS,
        max_runs_per_scope: int = DEFAULT_MAX_RUNS_PER_SCOPE,
        max_recent_steps: int = DEFAULT_MAX_RECENT_STEPS,
        max_inbox_size: int = DEFAULT_MAX_INBOX_SIZE,
        unread_ttl_seconds: float = DEFAULT_UNREAD_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.finished_ttl_seconds = max(0.0, float(finished_ttl_seconds))
        self.max_runs_per_scope = max(1, int(max_runs_per_scope))
        self.max_recent_steps = max(1, int(max_recent_steps))
        self.max_inbox_size = max(1, int(max_inbox_size))
        self.unread_ttl_seconds = max(0.0, float(unread_ttl_seconds))
        # База хранит копию запусков; без неё реестр живёт только в памяти
        self.store: Optional[SubagentStore] = None
        self._clock = clock
        self._monotonic_clock = monotonic_clock
        self._runs: Dict[str, SubagentRunRecord] = {}
        self._scope_index: Dict[str, List[str]] = {}
        # Сколько раз scope удаляли: загрузка из базы, начатая до удаления, отбрасывается
        self._scope_resets: Dict[str, int] = {}
        # Бот останавливается: новые и продолжаемые запуски не начинаем
        self.closed = False

    def _evict_scope_overflow(self, scope: str) -> None:
        scope_ids = self._scope_index.get(scope)
        if not scope_ids or len(scope_ids) <= self.max_runs_per_scope:
            return

        overflow = len(scope_ids) - self.max_runs_per_scope
        active_groups = {
            record.group_id
            for rid in scope_ids
            if (record := self._runs.get(rid)) is not None and record.is_active and record.group_id
        }
        remaining: List[str] = []
        removed = 0
        for rid in scope_ids:
            record = self._runs.get(rid)
            if record is None:
                removed += 1
                continue
            if (
                removed < overflow
                and record.is_finished
                and not record.unacknowledged
                and record.group_id not in active_groups
            ):
                self._runs.pop(rid, None)
                removed += 1
                continue
            remaining.append(rid)

        if remaining:
            self._scope_index[scope] = remaining
        else:
            self._scope_index.pop(scope, None)

    def create_run(
        self,
        *,
        subagent_id: str,
        role: str,
        task: str,
        scope: str,
        chat_id: Optional[int] = None,
        user_id: Optional[int] = None,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        background: bool = False,
        max_rounds: int = 0,
        run_id: Optional[str] = None,
        group_id: Optional[str] = None,
        position: int = 0,
        status: str = "running",
        settings: Optional[Dict[str, Any]] = None,
    ) -> SubagentRunRecord:
        if not _is_valid_scope(scope):
            raise ValueError("scope must be a non-empty string")
        if status not in ("running", "queued"):
            raise ValueError(f"Invalid initial status {status!r}; expected 'running' or 'queued'")
        self.prune_expired()

        if run_id:
            if run_id in self._runs:
                raise ValueError(f"Subagent run_id already exists: {run_id}")
            resolved_run_id = run_id
        else:
            resolved_run_id = f"sub_{uuid.uuid4().hex[:12]}"
            while resolved_run_id in self._runs:
                resolved_run_id = f"sub_{uuid.uuid4().hex[:12]}"

        now = float(self._clock())
        mono = float(self._monotonic_clock())
        record = SubagentRunRecord(
            run_id=resolved_run_id,
            subagent_id=subagent_id,
            role=role,
            task=task,
            scope=scope,
            chat_id=chat_id,
            user_id=user_id,
            session_id=session_id,
            model=model,
            background=bool(background),
            status=status,
            group_id=group_id,
            position=int(position),
            settings=copy.deepcopy(settings),
            rounds_used=0,
            max_rounds=max(0, int(max_rounds)),
            created_at=now,
            started_at=now if status == "running" else 0.0,
            updated_at=now,
            _started_monotonic=mono if status == "running" else 0.0,
        )
        self._runs[resolved_run_id] = record
        self._scope_index.setdefault(scope, []).append(resolved_run_id)
        self._evict_scope_overflow(scope)
        self._save(record)
        return record

    def mark_running(self, run_id: str) -> Optional[SubagentRunRecord]:
        record = self._runs.get(run_id)
        if record is None or record.status != "queued":
            return record
        now = float(self._clock())
        record.status = "running"
        record.started_at = now
        record.updated_at = now
        record._started_monotonic = float(self._monotonic_clock())
        self._save(record)
        return record

    def save_transcript(
        self,
        run_id: str,
        messages: List[Dict[str, Any]],
        observed_paths: Iterable[str],
        *,
        executed_checks: Optional[List[Dict[str, Any]]] = None,
        published: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        record = self._runs.get(run_id)
        if record is None or record.is_finished:
            return
        record.transcript = copy.deepcopy(messages)
        record.observed_paths = sorted(str(path) for path in observed_paths)
        self._apply_outcome(record, published, None, None, executed_checks)
        if self.store is not None:
            self.store.save_transcript(
                run_id, record.transcript, record.observed_paths, record.rounds_used,
                executed_checks=None if executed_checks is None else record.executed_checks,
                published=None if published is None else record.published,
            )

    def set_tool_names(self, run_id: str, names: Iterable[str]) -> None:
        """Набор инструментов первого запуска: продолжение не получит сверх него."""
        record = self._runs.get(run_id)
        if record is None or record.settings is None or "tool_names" in record.settings:
            return
        record.settings["tool_names"] = sorted(names)
        self._save(record)

    def reopen_run(self, run_id: str, *, scope: str) -> tuple[Optional[SubagentRunRecord], str]:
        """Возвращает законченный запуск в очередь под тем же run_id: (запись, ошибка).

        Без await: из двух одновременных продолжений проходит только первое.
        """
        record = self.get_run(run_id, scope=scope)
        if record is None:
            return None, f"Subagent run '{run_id}' not found"
        if not record.is_finished:
            return None, f"Subagent run '{run_id}' is still running (status: {record.status})"
        # Прежняя задача ещё пишет в запись и историю
        if record.task_handle is not None and not record.task_handle.done():
            return None, f"Subagent run '{run_id}' is still stopping, retry shortly"
        record.attempt += 1
        record.status = "queued"
        record.background = True
        record.updated_at = float(self._clock())
        record.finished_at = record.duration_ms = record.result = record.error = None
        record.pending_question = record._pending_answer = None
        record.inbox = []
        record.current_action = ""
        record.unacknowledged = record._stopped = record._outcome_pending = False
        record.started_at = record._started_monotonic = 0.0
        record.finished_event.clear()
        record.input_or_finish_event.clear()
        record.answer_event.clear()
        self._save(record)
        return record, ""

    def _save(self, record: SubagentRunRecord) -> None:
        if self.store is not None:
            self.store.save_run(record)

    def _mark_read(self, record: SubagentRunRecord) -> None:
        if record.unacknowledged:
            record.unacknowledged = False
            self._save(record)

    def restore(self, rows: List[Dict[str, Any]]) -> None:
        """Возвращает в память законченные запуски из базы; уже имеющиеся не трогает."""
        now = float(self._clock())
        scopes = set()
        for row in rows:
            if row["run_id"] in self._runs or row["status"] not in SUBAGENT_TERMINAL_STATUSES:
                continue
            record = SubagentRunRecord(**{
                **row,
                "background": bool(row["background"]),
                "unacknowledged": bool(row["unacknowledged"]),
                "started_at": row["started_at"] or 0.0,
                "published_count": len(row["published"]),
                "_retained_from": now,
            })
            record.finished_event.set()
            record.input_or_finish_event.set()
            record.answer_event.set()
            self._runs[record.run_id] = record
            self._scope_index.setdefault(record.scope, []).append(record.run_id)
            scopes.add(record.scope)
        for scope in scopes:
            self._scope_index[scope].sort(key=lambda rid: self._runs[rid].created_at)

    async def load_run(self, run_id: str, *, scope: str) -> Optional[SubagentRunRecord]:
        if self.store is not None and run_id not in self._runs:
            resets = self._scope_resets.get(scope, 0)
            row = await self.store.fetch_run(run_id, scope)
            if row is not None and resets == self._scope_resets.get(scope, 0):
                self.restore([row])
        return self.get_run(run_id, scope=scope)

    async def load_scope(self, scope: str) -> None:
        if self.store is None:
            return
        resets = self._scope_resets.get(scope, 0)
        rows = await self.store.fetch_runs(scope)
        if resets == self._scope_resets.get(scope, 0):
            self.restore(rows)

    def attach_task(
        self,
        run_id: str,
        task: asyncio.Task[Any],
    ) -> Optional[SubagentRunRecord]:
        record = self._runs.get(run_id)
        if record is None:
            return None
        if task.done():
            record.task_handle = None
            return record
        record.task_handle = task

        def _clear_handle(done_task: asyncio.Task[Any]) -> None:
            if record.task_handle is done_task:
                record.task_handle = None

        task.add_done_callback(_clear_handle)
        if record.status == "cancelled" and not task.done():
            task.cancel()
        return record

    def get_run(
        self,
        run_id: str,
        *,
        scope: Optional[str] = None,
    ) -> Optional[SubagentRunRecord]:
        self.prune_expired()
        record = self._runs.get(run_id)
        if record is None:
            return None
        if scope is not None and record.scope != scope:
            return None
        return record

    def list_runs(
        self,
        scope: str,
        *,
        status: Optional[str] = None,
        include_finished: bool = True,
    ) -> List[SubagentRunRecord]:
        if scope not in self._scope_index:
            return []
        self.prune_expired()
        results: List[SubagentRunRecord] = []
        for rid in self._scope_index.get(scope, ()):
            record = self._runs.get(rid)
            if record is None:
                continue
            if not include_finished and record.is_finished:
                continue
            if status is not None and record.status != status:
                continue
            results.append(record)
        return results

    def unread_finished_count(self, scope: str) -> int:
        if scope not in self._scope_index:
            return 0
        self.prune_expired()
        count = 0
        for rid in self._scope_index.get(scope, ()):
            record = self._runs.get(rid)
            if record is not None and record.is_finished and record.unacknowledged:
                count += 1
        return count

    def has_pending_summary(self, scope: str) -> bool:
        if scope not in self._scope_index:
            return False
        self.prune_expired()
        for rid in self._scope_index.get(scope, ()):
            record = self._runs.get(rid)
            if record is None:
                continue
            if record.is_active or (record.is_finished and record.unacknowledged):
                return True
        return False

    def active_count(self, scope: Optional[str] = None) -> int:
        if scope is not None:
            if scope not in self._scope_index:
                return 0
            return sum(
                1
                for rid in self._scope_index.get(scope, ())
                if (rec := self._runs.get(rid)) is not None and rec.is_active
            )
        return sum(1 for rec in self._runs.values() if rec.is_active)

    def update_progress(
        self,
        run_id: str,
        *,
        rounds_used: Optional[int] = None,
        current_action: Optional[str] = None,
        step_note: Optional[str] = None,
        model: Optional[str] = None,
        published_count: Optional[int] = None,
    ) -> Optional[SubagentRunRecord]:
        record = self._runs.get(run_id)
        if record is None or record.is_finished:
            return record

        now = float(self._clock())
        if rounds_used is not None:
            record.rounds_used = max(0, int(rounds_used))
        if current_action is not None:
            record.current_action = _truncate(str(current_action), DEFAULT_MAX_STEP_NOTE_CHARS)
        if model is not None:
            record.model = str(model)
        if published_count is not None:
            record.published_count = max(0, int(published_count))
        if step_note is not None:
            note_text = _truncate(str(step_note).strip(), DEFAULT_MAX_STEP_NOTE_CHARS)
            if note_text:
                record.recent_steps.append(
                    {
                        "ts": now,
                        "round": record.rounds_used,
                        "note": note_text,
                    }
                )
                if len(record.recent_steps) > self.max_recent_steps:
                    del record.recent_steps[: -self.max_recent_steps]

        record.updated_at = now
        return record

    def enqueue_message(
        self,
        run_id: str,
        text: str,
        *,
        scope: str,
        sender: str = "parent",
    ) -> Dict[str, Any]:
        if not _is_valid_scope(scope):
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }
        record = self.get_run(run_id, scope=scope)
        if record is None:
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }
        if record.is_finished:
            return {
                "success": False,
                "run_id": run_id,
                "status": record.status,
                "error": f"Subagent run '{run_id}' is already finished ({record.status})",
            }

        clean_text = _truncate(str(text or "").strip(), DEFAULT_MAX_MESSAGE_CHARS)
        if not clean_text:
            return {
                "success": False,
                "run_id": run_id,
                "error": "Message text must not be empty",
            }

        now = float(self._clock())
        payload = {
            "text": clean_text,
            "sender": str(sender or "parent"),
            "ts": now,
        }

        if record.status == "waiting_input" and record.pending_question is not None:
            answer_payload = dict(payload)
            answer_payload["question_id"] = record.pending_question.get("question_id")
            record._pending_answer = answer_payload
            record.pending_question = None
            record.status = "running"
            record.updated_at = now
            record.input_or_finish_event.clear()
            record.answer_event.set()
            return {
                "success": True,
                "run_id": run_id,
                "delivered": "answer",
                "status": "running",
            }

        record.inbox.append(payload)
        if len(record.inbox) > self.max_inbox_size:
            del record.inbox[: -self.max_inbox_size]
        record.updated_at = now
        return {
            "success": True,
            "run_id": run_id,
            "delivered": "inbox",
            "status": record.status,
            "inbox_size": len(record.inbox),
        }

    def drain_inbox(self, run_id: str) -> List[Dict[str, Any]]:
        record = self._runs.get(run_id)
        if record is None or not record.inbox:
            return []
        messages = list(record.inbox)
        record.inbox.clear()
        record.updated_at = float(self._clock())
        return messages

    async def ask_parent(
        self,
        run_id: str,
        question: str,
        *,
        context: str = "",
        options: Optional[List[str]] = None,
        timeout_seconds: float = 120.0,
    ) -> Dict[str, Any]:
        record = self._runs.get(run_id)
        if record is None:
            return {
                "answered": False,
                "error": f"Subagent run '{run_id}' not found",
            }
        if record.is_finished:
            return {
                "answered": False,
                "cancelled": record.status == "cancelled",
                "status": record.status,
                "error": f"Subagent run '{run_id}' is already finished ({record.status})",
            }
        if record.status == "waiting_input" or record.pending_question is not None:
            return {
                "answered": False,
                "error": "Another question is already pending for this run",
            }

        clean_question = _truncate(str(question or "").strip(), DEFAULT_MAX_MESSAGE_CHARS)
        if not clean_question:
            return {
                "answered": False,
                "error": "Question must not be empty",
            }

        question_id = f"q_{uuid.uuid4().hex[:8]}"
        timeout_val = max(0.0, float(timeout_seconds))
        if timeout_val <= 0.0:
            return {
                "answered": False,
                "timed_out": True,
                "question_id": question_id,
                "timeout_seconds": timeout_val,
            }

        now = float(self._clock())
        record._pending_answer = None
        record.pending_question = {
            "question_id": question_id,
            "question": clean_question,
            "context": _truncate(str(context or "").strip(), DEFAULT_MAX_MESSAGE_CHARS),
            "options": [str(opt) for opt in options] if options else [],
            "asked_at": now,
        }
        record.status = "waiting_input"
        record.updated_at = now
        record.answer_event.clear()
        record.input_or_finish_event.set()

        try:
            try:
                await asyncio.wait_for(record.answer_event.wait(), timeout=timeout_val)
            except asyncio.TimeoutError:
                ans = record._pending_answer
                if (
                    ans is not None
                    and not record.is_finished
                    and ans.get("question_id") in (None, question_id)
                ):
                    record._pending_answer = None
                    return {
                        "answered": True,
                        "question_id": question_id,
                        "answer": ans["text"],
                        "sender": ans["sender"],
                        "ts": ans["ts"],
                    }
                return {
                    "answered": False,
                    "timed_out": True,
                    "question_id": question_id,
                    "timeout_seconds": timeout_val,
                }
            except asyncio.CancelledError:
                raise

            ans = record._pending_answer
            if (
                ans is not None
                and not record.is_finished
                and ans.get("question_id") in (None, question_id)
            ):
                record._pending_answer = None
                return {
                    "answered": True,
                    "question_id": question_id,
                    "answer": ans["text"],
                    "sender": ans["sender"],
                    "ts": ans["ts"],
                }

            return {
                "answered": False,
                "cancelled": record.status == "cancelled",
                "question_id": question_id,
                "status": record.status,
                "error": (
                    record.error
                    or f"Subagent run ended with status '{record.status}' while waiting for answer"
                ),
            }
        finally:
            owns_question = (
                record.pending_question is not None
                and record.pending_question.get("question_id") == question_id
            )
            if owns_question:
                record.pending_question = None
                if record.status == "waiting_input":
                    record.status = "running"
                    record.input_or_finish_event.clear()
            if (
                record._pending_answer is not None
                and record._pending_answer.get("question_id") in (None, question_id)
            ):
                record._pending_answer = None
            if not record.is_finished:
                record.updated_at = float(self._clock())

    def mark_finished(
        self,
        run_id: str,
        *,
        status: str,
        result: Optional[str] = None,
        error: Optional[str] = None,
        published: Optional[List[Dict[str, Any]]] = None,
        partial_artifacts: Optional[List[str]] = None,
        rounds_used: Optional[int] = None,
        duration_ms: Optional[int] = None,
        executed_checks: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[SubagentRunRecord]:
        if status not in SUBAGENT_TERMINAL_STATUSES:
            raise ValueError(
                f"Invalid terminal status {status!r}; expected one of {sorted(SUBAGENT_TERMINAL_STATUSES)}"
            )

        record = self._runs.get(run_id)
        if record is None:
            return None
        if record.is_finished:
            # Отмена и остановка заканчивают запись раньше самой задачи: статус и ошибка
            # остаются, а записанное субагентом принимается.
            if record._outcome_pending and executed_checks is not None:
                record._outcome_pending = False
                self._apply_outcome(record, published, rounds_used, duration_ms, executed_checks)
                self._save(record)
            return record

        now = float(self._clock())
        record.status = status
        record.pending_question = None
        record._pending_answer = None
        record._outcome_pending = executed_checks is None and status in ("cancelled", "interrupted")

        if result is not None:
            record.result = str(result)
        if error is not None:
            record.error = str(error)
        if partial_artifacts is not None:
            record.partial_artifacts = [str(item) for item in partial_artifacts]

        record.finished_at = now
        record.updated_at = now
        if duration_ms is None:
            if record._started_monotonic > 0.0:
                elapsed = max(0.0, float(self._monotonic_clock()) - record._started_monotonic)
            elif record.started_at > 0.0:
                elapsed = max(0.0, now - record.started_at)
            else:
                elapsed = 0.0  # отменён, не выйдя из очереди
            duration_ms = int(round(elapsed * 1000.0))
        self._apply_outcome(record, published, rounds_used, duration_ms, executed_checks)

        # Прерванный не дошёл до родителя, даже если запуск был не фоновым
        record.unacknowledged = status == "interrupted" or bool(record.background and status != "cancelled")
        self._save(record)
        if self.store is not None:
            # История уже в очереди на запись, дальше её читают из базы
            record.transcript = None
            record.observed_paths = []
        record.finished_event.set()
        record.input_or_finish_event.set()
        record.answer_event.set()
        return record

    @staticmethod
    def _apply_outcome(
        record: SubagentRunRecord,
        published: Optional[List[Dict[str, Any]]],
        rounds_used: Optional[int],
        duration_ms: Optional[int],
        executed_checks: Optional[List[Dict[str, Any]]],
    ) -> None:
        if published is not None:
            record.published = [dict(item) for item in published]
        record.published_count = len(record.published)
        if rounds_used is not None:
            record.rounds_used = max(0, int(rounds_used))
        if duration_ms is not None:
            record.duration_ms = max(0, int(duration_ms))
        if executed_checks is not None:
            record.executed_checks = [dict(item) for item in executed_checks]

    def acknowledge_run(self, run_id: str, *, scope: str) -> bool:
        if not _is_valid_scope(scope):
            return False
        record = self.get_run(run_id, scope=scope)
        if record is None:
            return False
        record.updated_at = float(self._clock())
        self._mark_read(record)
        return True

    async def wait_for_run(
        self,
        run_id: str,
        *,
        scope: str,
        timeout_seconds: float = 15.0,
    ) -> Dict[str, Any]:
        if not _is_valid_scope(scope):
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }
        record = self.get_run(run_id, scope=scope)
        if record is None:
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }

        if not record.is_finished and record.status != "waiting_input":
            timeout_val = max(0.0, float(timeout_seconds))
            deadline = float(self._monotonic_clock()) + timeout_val
            while not record.is_finished and record.status != "waiting_input":
                remaining = deadline - float(self._monotonic_clock())
                if remaining <= 0.0:
                    break
                try:
                    await asyncio.wait_for(
                        record.input_or_finish_event.wait(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    break

        if record.is_finished:
            if not record._stopped:
                self._mark_read(record)
            return {
                "success": True,
                "finished": True,
                "waiting_input": False,
                "timed_out": False,
                "run": self.to_public_dict(record, include_result=True, include_steps=True),
            }

        if record.status == "waiting_input":
            return {
                "success": True,
                "finished": False,
                "waiting_input": True,
                "timed_out": False,
                "run": self.to_public_dict(record, include_result=False, include_steps=True),
            }

        return {
            "success": True,
            "finished": False,
            "waiting_input": False,
            "timed_out": True,
            "run": self.to_public_dict(record, include_result=False, include_steps=True),
        }

    def cancel_run(
        self,
        run_id: str,
        *,
        scope: str,
        reason: str = "Cancelled by parent",
    ) -> Dict[str, Any]:
        if not _is_valid_scope(scope):
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }
        record = self.get_run(run_id, scope=scope)
        if record is None:
            return {
                "success": False,
                "run_id": run_id,
                "error": f"Subagent run '{run_id}' not found",
            }
        if record.is_finished:
            return {
                "success": True,
                "run_id": run_id,
                "cancelled": False,
                "already_finished": True,
                "status": record.status,
            }

        self.mark_finished(run_id, status="cancelled", error=reason)
        if record.task_handle is not None and not record.task_handle.done():
            record.task_handle.cancel()

        return {
            "success": True,
            "run_id": run_id,
            "cancelled": True,
            "status": "cancelled",
            "reason": reason,
        }

    def _collect_active_tasks(self, run_ids: List[str]) -> List[asyncio.Task[Any]]:
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        tasks: List[asyncio.Task[Any]] = []
        for rid in run_ids:
            record = self._runs.get(rid)
            if (
                record is not None
                and record.is_active
                and record.task_handle is not None
                and not record.task_handle.done()
                and record.task_handle is not current
            ):
                tasks.append(record.task_handle)
        return tasks

    def cancel_scope(
        self,
        scope: str,
        *,
        reason: str = "Session reset",
        clear: bool = False,
    ) -> int:
        scope_ids = list(self._scope_index.get(scope, ()))
        cancelled = 0
        for rid in scope_ids:
            record = self._runs.get(rid)
            if record is None:
                continue
            if record.is_active:
                self.mark_finished(rid, status="cancelled", error=reason)
                if record.task_handle is not None and not record.task_handle.done():
                    record.task_handle.cancel()
                cancelled += 1

        if clear:
            for rid in scope_ids:
                self._runs.pop(rid, None)
            self._scope_index.pop(scope, None)
            self._scope_resets[scope] = self._scope_resets.get(scope, 0) + 1
            if self.store is not None:
                self.store.delete_scope(scope)

        return cancelled

    async def cancel_scope_async(
        self,
        scope: str,
        *,
        reason: str = "Session reset",
        clear: bool = False,
    ) -> int:
        scope_ids = list(self._scope_index.get(scope, ()))
        tasks = self._collect_active_tasks(scope_ids)
        cancelled = self.cancel_scope(scope, reason=reason, clear=clear)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if clear and self.store is not None:
            await self.store.flush()
        return cancelled

    def cancel_all(
        self,
        *,
        reason: str = "Plugin shutdown",
        clear: bool = False,
    ) -> int:
        self.closed = True
        all_ids = list(self._runs.keys())
        cancelled = 0
        for rid in all_ids:
            record = self._runs.get(rid)
            if record is None:
                continue
            if record.is_active:
                record._stopped = True
                self.mark_finished(rid, status="interrupted", error=reason)
                if record.task_handle is not None and not record.task_handle.done():
                    record.task_handle.cancel()
                cancelled += 1

        if clear:
            self._runs.clear()
            self._scope_index.clear()

        return cancelled

    async def cancel_all_async(
        self,
        *,
        reason: str = "Plugin shutdown",
        clear: bool = False,
    ) -> int:
        all_ids = list(self._runs.keys())
        tasks = self._collect_active_tasks(all_ids)
        cancelled = self.cancel_all(reason=reason)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Память чистим после задач, чтобы их поздний mark_finished дошёл до записи
        if clear:
            self._runs.clear()
            self._scope_index.clear()
        return cancelled

    def prune_expired(self, *, now: Optional[float] = None) -> int:
        current_time = float(self._clock()) if now is None else float(now)
        expired_ids: List[str] = []
        for rid, record in self._runs.items():
            if not record.is_finished or record.finished_at is None:
                continue
            ttl = self.unread_ttl_seconds if record.unacknowledged else self.finished_ttl_seconds
            if current_time - max(record.finished_at, record._retained_from) >= ttl:
                expired_ids.append(rid)

        if not expired_ids:
            return 0

        expired_set = set(expired_ids)
        affected_scopes = set()
        for rid in expired_ids:
            removed = self._runs.pop(rid)
            affected_scopes.add(removed.scope)

        for scope in affected_scopes:
            scope_ids = self._scope_index.get(scope)
            if scope_ids is None:
                continue
            remaining = [rid for rid in scope_ids if rid not in expired_set]
            if remaining:
                self._scope_index[scope] = remaining
            else:
                self._scope_index.pop(scope, None)

        return len(expired_ids)

    def format_scope_summary(self, scope: str) -> str:
        if scope not in self._scope_index:
            return ""
        self.prune_expired()

        relevant: List[SubagentRunRecord] = []
        for rid in self._scope_index.get(scope, ()):
            record = self._runs.get(rid)
            if record is None:
                continue
            if record.is_active or (record.is_finished and record.unacknowledged):
                relevant.append(record)

        if not relevant:
            return ""

        group_sizes = Counter(record.group_id for record in relevant if record.group_id)
        collapsed: Dict[str, List[SubagentRunRecord]] = {}
        questions: List[str] = []
        lines: List[str] = []
        for record in relevant:
            waiting = record.status == "waiting_input"
            if group_sizes.get(record.group_id or "", 0) >= SUMMARY_GROUP_COLLAPSE_SIZE:
                collapsed.setdefault(record.group_id or "", []).append(record)
                if not waiting:
                    continue
            progress = (
                f" round {record.rounds_used}/{record.max_rounds}"
                if record.max_rounds > 0
                else ""
            )
            header = f"- {record.run_id} ({record.role}) [{record.status}]{progress}"
            details: List[str] = []
            if record.status == "waiting_input" and record.pending_question:
                q_text = _truncate(_collapse_ws(record.pending_question.get("question")), 200)
                details.append(f"waiting for answer: {q_text}")
            elif record.status == "running" and record.current_action:
                details.append(f"action: {_truncate(_collapse_ws(record.current_action), 160)}")
            elif record.is_finished:
                if record.error:
                    details.append(f"error: {_truncate(_collapse_ws(record.error), 200)}")
                elif record.result:
                    details.append(f"result: {_truncate(_collapse_ws(record.result), 200)}")
                if record.published_count > 0:
                    details.append(f"published: {record.published_count}")

            line = f"{header} — {'; '.join(details)}" if details else header
            (questions if waiting else lines).append(line)

        group_lines = []
        for group_id, records in collapsed.items():
            statuses = Counter(record.status for record in records)
            counts = ", ".join(f"{status} {count}" for status, count in statuses.items())
            unread = sum(1 for record in records if record.is_finished and record.unacknowledged)
            group_lines.append(f"- group {group_id}: {len(records)} runs ({counts}), unread {unread}")

        # Вопросы идут первыми: обрезка по длине не должна их съесть
        return _truncate(
            "\n".join(["[Subagent Runs]", *questions, *group_lines, *lines]), DEFAULT_MAX_SUMMARY_CHARS
        )

    def to_public_dict(
        self,
        record: SubagentRunRecord,
        *,
        include_result: bool = False,
        include_steps: bool = False,
    ) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "run_id": record.run_id,
            "subagent_id": record.subagent_id,
            "role": record.role,
            "task": record.task,
            "status": record.status,
            "background": record.background,
            "model": record.model,
            "rounds_used": record.rounds_used,
            "max_rounds": record.max_rounds,
            "current_action": record.current_action,
            "pending_question": _copy_pending_question(record.pending_question),
            "inbox_size": len(record.inbox),
            "published_count": record.published_count,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "updated_at": record.updated_at,
            "finished_at": record.finished_at,
            "duration_ms": record.duration_ms,
            "unacknowledged": record.unacknowledged,
            "group_id": record.group_id,
        }
        if include_result or include_steps:
            data["executed_checks"] = [dict(item) for item in record.executed_checks]
        if include_steps:
            data["recent_steps"] = [dict(step) for step in record.recent_steps]
        if include_result:
            data["result"] = record.result
            data["error"] = record.error
            data["published"] = [dict(item) for item in record.published]
            data["partial_artifacts"] = list(record.partial_artifacts)
        elif record.error is not None:
            data["error"] = record.error
        return data
