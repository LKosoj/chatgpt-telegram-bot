from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from ...utils import compute_session_scope_key
from ..hooks import BeforeChatRequestPayload
from ...chat_response_utils import late_system_message
from .skills_mixin import _dynamic_insert_index


CLOSED_STATUSES = {"completed", "cancelled"}
TASK_STATUSES = {"pending", "in_progress", "completed", "cancelled", "blocked"}
DELIVERY_ACTION_WORDS = (
    "attach",
    "deliver",
    "return",
    "send",
    "верн",
    "достав",
    "отправ",
    "переда",
    "прикреп",
)
DELIVERY_TARGET_WORDS = (
    "artifact",
    "document",
    "file",
    "pptx",
    "presentation",
    "user",
    "артефакт",
    "документ",
    "пользовател",
    "презентац",
    "файл",
)
_CONTRACT_UNSET = object()

_REPLAN_TRIGGER_MARKER = "[re-plan trigger-v1] "
_REPLAN_ERROR_THRESHOLD = 2
_VERIFY_TRIGGER_MARKER = "[verify-step-v1] "

_PLAN_RULE_MARKER = "[plan-rule-v1] "
_WORKING_CHECKPOINT_MARKER = "[working-checkpoint-v1] "
_PLAN_RULE_TEXT = (
    "Если для выполнения запроса понадобится больше двух шагов или последовательная "
    "координация (несколько разных тулов, проверка промежуточных результатов, "
    "исправление ошибок) — первым шагом вызови agent_tools.manage_plan_tasks с "
    "goal/success_criteria/verification, чтобы зафиксировать план и критерии готовности. "
    "Для простых запросов (быстрый ответ из знаний, один очевидный тул, перевод/время/факт) "
    "план не создавай."
)
_CHECKPOINT_MAX_TEXT_CHARS = 1600
_CHECKPOINT_MAX_LIST_ITEMS = 8


def describe_plan_lifecycle() -> Dict[str, Any]:
    """Data-shaped description of the plan task lifecycle.

    Single source of truth for documentation/tests: it reads ``TASK_STATUSES``/
    ``CLOSED_STATUSES`` directly instead of holding a separate copy, so it cannot
    drift from what ``_manage_plan_tasks``/``_validate_plan_tasks`` actually
    enforce. Not consumed by ``get_spec()`` — costs zero prompt tokens.
    """
    return {
        "statuses": sorted(TASK_STATUSES),
        "closed_statuses": sorted(CLOSED_STATUSES),
        "open_statuses": sorted(TASK_STATUSES - CLOSED_STATUSES),
        "invariants": [
            "task ids are unique within a plan",
            "a task cannot list its own id in depends_on",
            "depends_on must reference task ids that exist in the same plan",
            "the depends_on graph must not contain a cycle",
            "at most one task may have status in_progress at a time",
            "a task can only move to in_progress once its declared dependencies "
            "are closed, or, when it has none, once every earlier task in list "
            "order is closed",
            "at most one open (non-closed) delivery-shaped task may exist at a time",
        ],
        "side_effects": {
            "blocked": (
                "schedules a one-shot re-plan trigger, delivered as a system "
                "message on the next on_before_chat_request"
            ),
            "completed": (
                "when all tasks in the plan are closed, schedules a one-shot final "
                "verify trigger delivered as a system message on the next on_before_chat_request"
            ),
        },
    }


class _PlansMixin:
    """Durable plan tasks, DoD contracts, working checkpoints, and replan/verify triggers."""

    # Предоставляют класс плагина и другие его части:
    PLAN_SCOPE_LOCKS_MAX: Any
    TASKS_TTL_SECONDS: Any
    _db_prune_closed_questions: Any
    _normalize_optional_int: Any
    _pending_replan: Any
    _pending_verify: Any
    _plan_scope_locks: Any
    _replan_lock: Any
    _resolve_waiting_questions_on_turn: Any
    _tool_error_streaks: Any
    db: Any
    db_handle: Any
    get_function_prefix: Any
    get_plugin_id: Any

    async def _on_before_chat_request_agent(
        self,
        messages: List[Dict[str, Any]],
        payload: BeforeChatRequestPayload,
    ) -> Optional[List[Dict[str, Any]]]:
        """Inject a system-level reminder to call ``manage_plan_tasks`` for non-trivial work.

        Skipped when ``agent_tools`` is not in the active mode's allow-list, when the
        marker is already present (idempotency), or when the leading system prompt
        already mentions ``manage_plan_tasks`` (mode prompt covers the rule itself).

        Also delivers a one-shot re-plan trigger system message scheduled by
        :meth:`_schedule_replan`. The trigger is popped under a lock so concurrent
        chat requests cannot duplicate the inject.

        Returns ``None`` for "no change".
        """
        helper = getattr(self, "openai", None)
        if helper is None:
            return None
        chat_id = getattr(payload, "chat_id", None)
        if chat_id is None:
            return None
        user_id = getattr(payload, "user_id", None)
        session_id = getattr(payload, "session_id", None)

        # Resolve any waiting user-clarification questions for this turn (text reply
        # or callback turn); never touch kind='skill_confirm'.
        try:
            await self._resolve_waiting_questions_on_turn(
                int(chat_id),
                user_id=self._normalize_optional_int(user_id),
                session_id=str(session_id) if session_id is not None else None,
            )
        except Exception:
            logging.debug("agent_tools: pending question turn resolution failed", exc_info=True)

        # Pop pending re-plan / verify triggers ONCE per scope; idempotent.
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        pending = None
        pending_verify = None
        try:
            async with self._get_replan_lock():
                pending = self._pending_replan.pop(scope, None)
                pending_verify = self._pending_verify.pop(scope, None)
        except Exception:
            logging.debug("agent_tools: replan-pop failed", exc_info=True)
            pending = None
            pending_verify = None

        # Cheap idempotency / mode-prompt checks BEFORE the SQL-backed
        # ``resolve_allowed_plugins`` call: this mutator runs on the hot path
        # of every chat request, so short-circuit before touching the DB
        # whenever possible.
        plan_rule_present = False
        checkpoint_present = False
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "system":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.startswith(_PLAN_RULE_MARKER):
                plan_rule_present = True
            if isinstance(content, str) and content.startswith(_WORKING_CHECKPOINT_MARKER):
                checkpoint_present = True
            if plan_rule_present and checkpoint_present:
                break

        mode_prompt_covers_rule = False
        first_system = next(
            (m for m in messages
             if isinstance(m, dict) and m.get("role") == "system"),
            None,
        )
        if first_system is not None:
            content = first_system.get("content")
            if isinstance(content, str) and "manage_plan_tasks" in content:
                mode_prompt_covers_rule = True

        inject_plan_rule = not (plan_rule_present or mode_prompt_covers_rule)
        allowed = None
        agent_tools_allowed = False
        if inject_plan_rule or (self.db is not None and not checkpoint_present):
            try:
                allowed = await helper.resolve_allowed_plugins(
                    chat_id, session_id=getattr(payload, "session_id", None), user_id=user_id,
                )
            except Exception:
                logging.debug(
                    "agent_tools plan-rule: resolve_allowed_plugins failed",
                    exc_info=True,
                )
                allowed = None
                inject_plan_rule = False
            if allowed is not None:
                plugin_id = self.get_plugin_id()
                agent_tools_allowed = allowed == ['All'] or plugin_id in (allowed or [])
                if not agent_tools_allowed:
                    inject_plan_rule = False

        checkpoint = None
        if agent_tools_allowed and self.db is not None and not checkpoint_present:
            try:
                checkpoint = await asyncio.to_thread(self._db_get_checkpoint, scope)
            except Exception:
                logging.debug("agent_tools: checkpoint read failed", exc_info=True)
                checkpoint = None

        if not inject_plan_rule and not pending and not pending_verify and not checkpoint:
            return None

        new_messages = list(messages)
        insert_at = 0
        for msg in new_messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                insert_at += 1
            else:
                break
        if inject_plan_rule:
            new_messages.insert(insert_at, {
                "role": "system",
                "content": _PLAN_RULE_MARKER + _PLAN_RULE_TEXT,
            })

        dyn_idx = _dynamic_insert_index(new_messages)
        if checkpoint:
            new_messages.insert(dyn_idx, late_system_message(
                _WORKING_CHECKPOINT_MARKER + self._format_working_checkpoint(checkpoint),
            ))
            dyn_idx += 1
        if pending:
            reason = str(pending.get("reason") or "errors")
            task_id = str(pending.get("task_id") or "")
            body = self._replan_message_body(reason, task_id)
            new_messages.insert(dyn_idx, late_system_message(body))
            dyn_idx += 1
        if pending_verify:
            task_id = str(pending_verify.get("task_id") or "")
            new_messages.insert(dyn_idx, late_system_message(self._verify_message_body(task_id)))
        return new_messages


    def _db_save_plan(
        self,
        scope: str,
        tasks: List[Dict[str, Any]],
        contract: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist the full agent plan for a scope."""
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM agent_plan_tasks WHERE scope = ?', (scope,))
                for position, task in enumerate(tasks):
                    cursor.execute('''
                        INSERT INTO agent_plan_tasks
                        (scope, task_id, position, content, status, depends_on, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        scope,
                        str(task.get('id') or ''),
                        position,
                        str(task.get('content') or ''),
                        str(task.get('status') or 'pending'),
                        json.dumps(task.get('depends_on') or [], ensure_ascii=False),
                        int(task.get('created_at') or 0),
                        int(task.get('updated_at') or 0),
                    ))
                if contract is not None:
                    cursor.execute('''
                        INSERT INTO agent_plan_contracts (scope, contract)
                        VALUES (?, ?)
                        ON CONFLICT(scope) DO UPDATE SET
                        contract = excluded.contract,
                        updated_at = CURRENT_TIMESTAMP
                    ''', (scope, json.dumps(contract, ensure_ascii=False)))
        except Exception as e:
            logging.error(f'Error saving agent plan: {e}', exc_info=True)
            raise

    def _db_get_plan(self, scope: str) -> Dict[str, Any]:
        """Return persisted agent plan tasks and optional DoD contract."""
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT task_id, content, status, depends_on, created_at, updated_at
                    FROM agent_plan_tasks
                    WHERE scope = ?
                    ORDER BY position ASC
                ''', (scope,))
                tasks = []
                for row in cursor.fetchall():
                    try:
                        depends_on = json.loads(row['depends_on'] or '[]')
                    except json.JSONDecodeError:
                        depends_on = []
                    tasks.append({
                        'id': row['task_id'],
                        'content': row['content'],
                        'status': row['status'],
                        'depends_on': depends_on if isinstance(depends_on, list) else [],
                        'created_at': int(row['created_at']),
                        'updated_at': int(row['updated_at']),
                    })

                cursor.execute(
                    'SELECT contract FROM agent_plan_contracts WHERE scope = ?',
                    (scope,),
                )
                result = cursor.fetchone()
                contract = None
                if result:
                    try:
                        loaded = json.loads(result['contract'])
                    except json.JSONDecodeError:
                        loaded = None
                    contract = loaded if isinstance(loaded, dict) else None
                return {'tasks': tasks, 'contract': contract}
        except Exception as e:
            logging.error(f'Error getting agent plan: {e}', exc_info=True)
            raise

    def _db_clear_plan(self, scope: str, *, clear_contract: bool = False) -> None:
        """Remove persisted agent plan tasks and optionally the DoD contract."""
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM agent_plan_tasks WHERE scope = ?', (scope,))
                if clear_contract:
                    cursor.execute('DELETE FROM agent_plan_contracts WHERE scope = ?', (scope,))
        except Exception as e:
            logging.error(f'Error clearing agent plan: {e}', exc_info=True)
            raise

    def _db_prune_plans(self, cutoff_timestamp: int) -> int:
        """Delete stale agent plan tasks and empty contracts older than cutoff."""
        try:
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                # 4e: delete only scopes where ALL tasks are older than cutoff so
                # depends_on references within a scope are never orphaned.
                # 4d: updated_at is INTEGER (unix epoch) in agent_plan_tasks so the
                # comparison is integer<integer — no cast needed here.
                cursor.execute(
                    '''
                    DELETE FROM agent_plan_tasks
                    WHERE scope IN (
                        SELECT scope FROM agent_plan_tasks
                        GROUP BY scope
                        HAVING MAX(updated_at) < ?
                    )
                    ''',
                    (int(cutoff_timestamp),),
                )
                deleted = cursor.rowcount
                # 4d: agent_plan_contracts.updated_at is TIMESTAMP (text), so cast
                # to integer before comparing with the integer cutoff parameter.
                cursor.execute('''
                    DELETE FROM agent_plan_contracts
                    WHERE scope NOT IN (SELECT DISTINCT scope FROM agent_plan_tasks)
                    AND CAST(strftime('%s', updated_at) AS INTEGER) < ?
                ''', (int(cutoff_timestamp),))
                return deleted
        except Exception as e:
            logging.error(f'Error pruning agent plans: {e}', exc_info=True)
            raise

    def _db_get_checkpoint(self, scope: str) -> Dict[str, Any] | None:
        try:
            with self.db.get_connection() as conn:
                cursor = conn.execute(
                    "SELECT checkpoint FROM agent_working_checkpoints WHERE scope = ?",
                    (scope,),
                )
                row = cursor.fetchone()
            if not row:
                return None
            raw = row["checkpoint"] if hasattr(row, "keys") else row[0]
            loaded = json.loads(raw)
            return loaded if isinstance(loaded, dict) else None
        except Exception as e:
            logging.error(f"Error getting agent checkpoint: {e}", exc_info=True)
            raise

    def _db_save_checkpoint(self, scope: str, checkpoint: Dict[str, Any]) -> None:
        now = int(time.time())
        try:
            with self.db.get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO agent_working_checkpoints (scope, checkpoint, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(scope) DO UPDATE SET
                    checkpoint = excluded.checkpoint,
                    updated_at = excluded.updated_at
                    """,
                    (scope, json.dumps(checkpoint, ensure_ascii=False), now, now),
                )
        except Exception as e:
            logging.error(f"Error saving agent checkpoint: {e}", exc_info=True)
            raise

    def _db_clear_checkpoint(self, scope: str) -> bool:
        try:
            with self.db.get_connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM agent_working_checkpoints WHERE scope = ?",
                    (scope,),
                )
                return bool(cursor.rowcount)
        except Exception as e:
            logging.error(f"Error clearing agent checkpoint: {e}", exc_info=True)
            raise

    def _db_prune_checkpoints(self, cutoff_timestamp: int) -> int:
        try:
            with self.db.get_connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM agent_working_checkpoints WHERE updated_at < ?",
                    (int(cutoff_timestamp),),
                )
                return int(cursor.rowcount or 0)
        except Exception as e:
            logging.error(f"Error pruning agent checkpoints: {e}", exc_info=True)
            raise


    async def _db_clear_terminal_tasks_async(self, scope: str) -> bool:
        """Remove all tasks under scope IFF every task is in a closed status. Returns True if cleared."""
        rows = await self.db_handle.fetch_all(
            "SELECT status FROM agent_plan_tasks WHERE scope = ?", (scope,)
        )
        contract_rows = await self.db_handle.fetch_all(
            "SELECT 1 AS one FROM agent_plan_contracts WHERE scope = ? LIMIT 1", (scope,)
        )
        if not rows and not contract_rows:
            return False
        if any(r["status"] not in CLOSED_STATUSES for r in rows):
            return False
        async with self.db_handle.transaction() as tx:
            await tx.execute("DELETE FROM agent_plan_tasks WHERE scope = ?", (scope,))
            await tx.execute("DELETE FROM agent_plan_contracts WHERE scope = ?", (scope,))
            await tx.execute("DELETE FROM agent_working_checkpoints WHERE scope = ?", (scope,))
        return True

    async def _db_clear_all_tasks_async(self, scope: str) -> bool:
        rows = await self.db_handle.fetch_all(
            """
            SELECT 1 AS one FROM agent_plan_tasks WHERE scope = ?
            UNION ALL
            SELECT 1 AS one FROM agent_plan_contracts WHERE scope = ?
            UNION ALL
            SELECT 1 AS one FROM agent_working_checkpoints WHERE scope = ?
            LIMIT 1
            """,
            (scope, scope, scope),
        )
        if not rows:
            return False
        async with self.db_handle.transaction() as tx:
            await tx.execute("DELETE FROM agent_plan_tasks WHERE scope = ?", (scope,))
            await tx.execute("DELETE FROM agent_plan_contracts WHERE scope = ?", (scope,))
            await tx.execute("DELETE FROM agent_working_checkpoints WHERE scope = ?", (scope,))
        return True


    def _prune_stale_tasks(self) -> bool:
        cutoff = int(time.time()) - self.TASKS_TTL_SECONDS
        if self.db is not None:
            try:
                deleted_plans = self._db_prune_plans(cutoff)
                deleted_checkpoints = self._db_prune_checkpoints(cutoff)
                deleted_questions = self._db_prune_closed_questions(cutoff)
                return bool(deleted_plans or deleted_checkpoints or deleted_questions)
            except Exception:
                logging.exception("Failed to prune stale agent plans from database")
                return False

        return False

    def _get_scope_plan(self, scope: str) -> Dict[str, Any]:
        if self.db is not None:
            plan = self._db_get_plan(scope)
            return {
                "tasks": [
                    self._normalize_existing_task(task)
                    for task in (plan.get("tasks") or [])
                ],
                "contract": self._normalize_existing_contract(plan.get("contract")),
            }
        return {"tasks": [], "contract": None}

    def _get_active_plan_contract(self, scope: str) -> Dict[str, Any] | None:
        if self.db is None:
            return None
        plan = self._get_scope_plan(scope)
        tasks = plan.get("tasks") or []
        if not any(task.get("status") not in CLOSED_STATUSES for task in tasks):
            return None
        contract = plan.get("contract")
        return contract if isinstance(contract, dict) else None

    def _save_scope_plan(
        self,
        scope: str,
        tasks: List[Dict[str, Any]],
        *,
        contract: Any = _CONTRACT_UNSET,
    ) -> None:
        normalized_tasks = [self._normalize_existing_task(task) for task in tasks]
        if self.db is not None:
            current_contract = self._db_get_plan(scope).get("contract")
            contract_to_save = current_contract if contract is _CONTRACT_UNSET else contract
            self._db_save_plan(scope, normalized_tasks, contract_to_save)
            return
        raise RuntimeError("agent_tools plan storage requires database")

    def _clear_scope_tasks(self, scope: str) -> None:
        if self.db is not None:
            self._db_clear_plan(scope, clear_contract=False)
            return

    # ---- re-plan trigger helpers --------------------------------------------------

    def _get_replan_lock(self) -> asyncio.Lock:
        # Lazy-init: __init__ may run before any event loop exists.
        if self._replan_lock is None:
            self._replan_lock = asyncio.Lock()
        return self._replan_lock

    def _get_plan_scope_lock(self, scope: str) -> asyncio.Lock:
        lock = self._plan_scope_locks.get(scope)
        if lock is None:
            lock = asyncio.Lock()
            self._plan_scope_locks[scope] = lock
        else:
            self._plan_scope_locks.move_to_end(scope)
        self._evict_plan_scope_locks(current_scope=scope)
        return lock

    def _evict_plan_scope_locks(self, *, current_scope: str | None = None) -> None:
        while len(self._plan_scope_locks) > self.PLAN_SCOPE_LOCKS_MAX:
            evicted = False
            for scope, lock in list(self._plan_scope_locks.items()):
                if scope == current_scope:
                    continue
                if not lock.locked():
                    self._plan_scope_locks.pop(scope, None)
                    evicted = True
                    break
            if not evicted:
                break

    def _current_in_progress_task_id(self, scope: str) -> Optional[str]:
        if self.db is None:
            return None
        try:
            plan = self._get_scope_plan(scope)
        except Exception:
            logging.debug("agent_tools: _current_in_progress_task_id read failed", exc_info=True)
            return None
        for task in plan.get("tasks") or []:
            if task.get("status") == "in_progress":
                task_id = str(task.get("id") or "").strip()
                return task_id or None
        return None

    def _current_active_plan_task_id(self, scope: str) -> Optional[str]:
        if self.db is None:
            return None
        try:
            plan = self._get_scope_plan(scope)
        except Exception:
            logging.debug("agent_tools: _current_active_plan_task_id read failed", exc_info=True)
            return None
        fallback_open_id: Optional[str] = None
        for task in plan.get("tasks") or []:
            status = str(task.get("status") or "").strip()
            task_id = str(task.get("id") or "").strip()
            if not task_id:
                continue
            if status == "in_progress":
                return task_id
            if fallback_open_id is None and status not in CLOSED_STATUSES:
                fallback_open_id = task_id
        return fallback_open_id

    def _schedule_replan_locked(self, scope: str, reason: str, task_id: str) -> None:
        if not scope or not task_id:
            return
        existing = self._pending_replan.get(scope)
        new_entry = {"reason": reason, "task_id": task_id}
        if existing == new_entry:
            return
        self._pending_replan[scope] = new_entry

    def _schedule_replan(self, scope: str, reason: str, task_id: str) -> None:
        self._schedule_replan_locked(scope, reason, task_id)

    def _schedule_verify_locked(self, scope: str, task_id: str) -> None:
        if not scope or not task_id:
            return
        new_entry = {"task_id": task_id}
        if self._pending_verify.get(scope) == new_entry:
            return
        self._pending_verify[scope] = new_entry

    def _schedule_verify(self, scope: str, task_id: str) -> None:
        self._schedule_verify_locked(scope, task_id)

    def _clear_runtime_scope_locked(self, scope: str) -> None:
        self._tool_error_streaks.pop(scope, None)
        self._pending_replan.pop(scope, None)
        self._pending_verify.pop(scope, None)

    async def _apply_plan_runtime_effects(self, result: Dict[str, Any]) -> None:
        effects = result.pop("_agent_runtime_effects", None)
        if not isinstance(effects, dict):
            return
        scope = str(effects.get("scope") or "")
        if not scope:
            return
        async with self._get_replan_lock():
            if effects.get("clear_scope"):
                self._clear_runtime_scope_locked(scope)
            for item in effects.get("replan") or []:
                if not isinstance(item, dict):
                    continue
                self._schedule_replan_locked(
                    scope,
                    str(item.get("reason") or ""),
                    str(item.get("task_id") or ""),
                )
            for item in effects.get("verify") or []:
                if not isinstance(item, dict):
                    continue
                self._schedule_verify_locked(scope, str(item.get("task_id") or ""))

    async def on_tool_batch_start(
        self, *, chat_id: Any, user_id: Any, session_id: Any
    ) -> tuple[str, Optional[str]] | None:
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        pre_task_id = await asyncio.to_thread(
            self._current_in_progress_task_id,
            scope,
        )
        return (scope, pre_task_id)

    async def on_tool_batch_end(
        self, context: Any, tool_outcomes: list[tuple[str, bool]]
    ) -> None:
        if context is None or not tool_outcomes:
            return
        replan_scope, in_progress_task_id = context
        planner_tool = f"{self.get_function_prefix()}.manage_plan_tasks"
        exec_outcomes = [
            (name, success)
            for name, success in tool_outcomes
            if name != planner_tool
        ]
        if not exec_outcomes:
            return
        batch_success = all(success for _, success in exec_outcomes)
        representative_name = next(
            (name for name, success in exec_outcomes if not success),
            exec_outcomes[0][0],
        )
        await self._record_tool_outcome(
            replan_scope,
            in_progress_task_id,
            batch_success,
            representative_name,
        )

    async def _record_tool_outcome(
        self,
        scope: str,
        task_id: Optional[str],
        success: bool,
        tool_name: str,
    ) -> None:
        """Update consecutive-error streak and schedule re-plan if threshold reached.

        Args:
            scope: canonical scope key from ``compute_scope_key``.
            task_id: id of the in_progress task at the start of the batch, may be None.
            success: whether the tool call succeeded.
            tool_name: tool function name (unused for now; reserved for filtering).
        """
        if not scope:
            return
        async with self._get_replan_lock():
            if success:
                self._tool_error_streaks.pop(scope, None)
                return
            if not task_id:
                # No in_progress task — no task-scoped streak to track.
                return
            entry = self._tool_error_streaks.get(scope)
            if not entry or entry.get("task_id") != task_id:
                self._tool_error_streaks[scope] = {"task_id": task_id, "count": 1}
                return
            entry["count"] = int(entry.get("count") or 0) + 1
            if entry["count"] >= _REPLAN_ERROR_THRESHOLD:
                self._schedule_replan_locked(scope, "errors", task_id)
                # Reset streak so the next streak must accumulate from zero
                # (prevents trigger spam on subsequent failures).
                self._tool_error_streaks.pop(scope, None)

    async def on_steering_injected(
        self,
        *,
        chat_id: Any,
        user_id: Any,
        session_id: Any,
        steering_texts: Optional[List[str]] = None,
    ) -> None:
        del steering_texts
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        active_task_id = await asyncio.to_thread(
            self._current_active_plan_task_id,
            scope,
        )
        if not active_task_id:
            return
        async with self._get_replan_lock():
            self._schedule_replan_locked(scope, "steering", active_task_id)

    @staticmethod
    def _replan_message_body(reason: str, task_id: str) -> str:
        if reason == "blocked":
            return (
                f"{_REPLAN_TRIGGER_MARKER}task {task_id} marked blocked. "
                "Опиши блок и предложи альтернативную ветку через manage_plan_tasks(action=update)."
            )
        if reason == "steering":
            return (
                f"{_REPLAN_TRIGGER_MARKER}user sent mid-run steering while working on task {task_id}. "
                "Если уточнение пользователя меняет подход, шаги или критерии готовности — "
                "сначала обнови текущий план через manage_plan_tasks(action=update/add/cancel) "
                "(и контракт, если изменились требования), а затем продолжай выполнение."
            )
        # default to "errors"
        return (
            f"{_REPLAN_TRIGGER_MARKER}consecutive errors on task {task_id}. "
            "Пересмотри план через manage_plan_tasks(action=update). "
            "Опиши, что не сработало, и предложи альтернативную ветку плана."
        )

    @staticmethod
    def _verify_message_body(task_id: str) -> str:
        return (
            f"{_VERIFY_TRIGGER_MARKER}все задачи плана закрыты (последняя: task {task_id}, completed). "
            "Перед финальным ответом сверь итоговый результат с success_criteria/verification "
            "из контракта плана; если что-то не закрыто — верни задачу в работу через "
            "manage_plan_tasks(action=update)."
        )

    @staticmethod
    def _normalize_existing_task(task: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": str(task.get("id") or task.get("task_id") or "").strip(),
            "content": str(task.get("content") or "").strip(),
            "status": str(task.get("status") or "pending").strip(),
            "depends_on": _PlansMixin._normalize_depends_on(task.get("depends_on")),
            "created_at": int(task.get("created_at") or int(time.time())),
            "updated_at": int(task.get("updated_at") or task.get("created_at") or int(time.time())),
        }

    @staticmethod
    def _normalize_existing_contract(contract: Any) -> Dict[str, Any] | None:
        if not isinstance(contract, dict):
            return None
        normalized = {
            "goal": str(contract.get("goal") or "").strip(),
            "success_criteria": _PlansMixin._normalize_string_list(
                contract.get("success_criteria") or contract.get("criteria")
            ),
            "verification": _PlansMixin._normalize_string_list(contract.get("verification")),
            "constraints": _PlansMixin._normalize_string_list(contract.get("constraints")),
        }
        if not normalized["goal"] and not any(
            normalized[key] for key in ("success_criteria", "verification", "constraints")
        ):
            return None
        return normalized

    @staticmethod
    def _normalize_string_list(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, list):
            candidates = value
        else:
            candidates = [value]
        normalized: List[str] = []
        for item in candidates:
            text = str(item or "").strip()
            if text and text not in normalized:
                normalized.append(text)
        return normalized

    @staticmethod
    def _normalize_depends_on(value: Any) -> List[str]:
        return _PlansMixin._normalize_string_list(value)

    def _task_public_view(self, task: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": str(task.get("id") or ""),
            "content": str(task.get("content") or ""),
            "status": str(task.get("status") or "pending"),
            "depends_on": self._normalize_depends_on(task.get("depends_on")),
        }

    def _contract_from_kwargs(self, kwargs: Dict[str, Any]) -> tuple[Any, str | None]:
        if "definition_of_done" not in kwargs:
            return _CONTRACT_UNSET, None
        contract = self._normalize_existing_contract(kwargs.get("definition_of_done"))
        if contract is None:
            return _CONTRACT_UNSET, "definition_of_done must include goal, success_criteria, verification, or constraints"
        validation_error = self._contract_validation_error(contract)
        if validation_error:
            return _CONTRACT_UNSET, validation_error
        return contract, None

    @staticmethod
    def _contract_validation_error(contract: Dict[str, Any] | None) -> str | None:
        if not contract:
            return "definition_of_done is required for durable agent plans"
        if not str(contract.get("goal") or "").strip():
            return "definition_of_done.goal is required"
        if not contract.get("success_criteria"):
            return "definition_of_done.success_criteria must include at least one item"
        if not contract.get("verification"):
            return "definition_of_done.verification must include at least one item"
        return None


    def get_plan_tasks(self, chat_id=None, user_id=None, session_id=None) -> List[Dict[str, Any]]:
        """
        Return a snapshot of the current plan tasks for the given scope, ordered as stored.
        Used by the live status message to render plan progress to the user.
        """
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        tasks = self._get_scope_plan(scope).get("tasks") or []
        return [self._task_public_view(task) for task in tasks]

    def clear_plan_tasks(self, chat_id=None, user_id=None, session_id=None) -> bool:
        """Remove all plan tasks for the given scope."""
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        tasks = self._get_scope_plan(scope).get("tasks") or []
        if not tasks:
            return False
        self._clear_scope_tasks(scope)
        return True

    def clear_terminal_plan_tasks(self, chat_id=None, user_id=None, session_id=None) -> bool:
        """Remove the plan only when every task in the scope is already closed."""
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        tasks = self._get_scope_plan(scope).get("tasks") or []
        if not tasks:
            return False
        if any(task.get("status") not in CLOSED_STATUSES for task in tasks):
            return False
        self._clear_scope_tasks(scope)
        return True

    @staticmethod
    def _copy_plan_tasks(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [dict(task) for task in tasks]

    @staticmethod
    def _is_delivery_task(content: str) -> bool:
        lowered = content.lower()
        has_action = any(word in lowered for word in DELIVERY_ACTION_WORDS)
        has_target = any(word in lowered for word in DELIVERY_TARGET_WORDS)
        return has_action and has_target

    def _validate_plan_tasks(self, tasks: List[Dict[str, Any]]) -> str | None:
        task_ids = [str(task.get("id") or "") for task in tasks]
        duplicate_ids = sorted({task_id for task_id in task_ids if task_ids.count(task_id) > 1})
        if duplicate_ids:
            return f"Duplicate plan task id(s): {', '.join(duplicate_ids)}"

        task_by_id = {
            str(task.get("id") or ""): task
            for task in tasks
            if str(task.get("id") or "")
        }
        for task in tasks:
            task_id = str(task.get("id") or "")
            dependencies = self._normalize_depends_on(task.get("depends_on"))
            task["depends_on"] = dependencies
            if task_id in dependencies:
                return f"Task {task_id} cannot depend on itself"
            missing = [dep for dep in dependencies if dep not in task_by_id]
            if missing:
                return f"Task {task_id} depends on unknown task(s): {', '.join(missing)}"

        cycle = self._find_dependency_cycle(task_by_id)
        if cycle:
            return f"Plan task dependency cycle detected: {' -> '.join(cycle)}"

        in_progress = [
            (index, task)
            for index, task in enumerate(tasks)
            if task.get("status") == "in_progress"
        ]
        if len(in_progress) > 1:
            ids = ", ".join(str(task.get("id") or "") for _, task in in_progress)
            return f"Only one plan task may be in_progress at a time: {ids}"

        if in_progress:
            active_index, active_task = in_progress[0]
            dependencies = self._normalize_depends_on(active_task.get("depends_on"))
            if dependencies:
                open_dependencies = [
                    dep for dep in dependencies
                    if (task_by_id.get(dep) or {}).get("status") not in CLOSED_STATUSES
                ]
                if open_dependencies:
                    return (
                        f"Cannot set {active_task.get('id')} in_progress while "
                        f"dependencies are still open: {', '.join(open_dependencies)}"
                    )
            else:
                earlier_open = [
                    str(task.get("id") or "")
                    for task in tasks[:active_index]
                    if task.get("status") not in CLOSED_STATUSES
                ]
                if earlier_open:
                    return (
                        f"Cannot set {active_task.get('id')} in_progress while earlier "
                        f"tasks are still open: {', '.join(earlier_open)}"
                    )

        delivery_tasks = [
            task
            for task in tasks
            if task.get("status") not in CLOSED_STATUSES
            and self._is_delivery_task(str(task.get("content") or ""))
        ]
        if len(delivery_tasks) > 1:
            first_id = delivery_tasks[0].get("id")
            duplicate_delivery_ids = ", ".join(str(task.get("id") or "") for task in delivery_tasks[1:])
            return (
                f"Plan already has open delivery task {first_id}; update it instead "
                f"of adding duplicate delivery task(s): {duplicate_delivery_ids}"
            )

        return None

    @staticmethod
    def _find_dependency_cycle(task_by_id: Dict[str, Dict[str, Any]]) -> List[str] | None:
        visiting: set[str] = set()
        visited: set[str] = set()
        path: List[str] = []

        def visit(task_id: str) -> List[str] | None:
            if task_id in visited:
                return None
            if task_id in visiting:
                if task_id in path:
                    return path[path.index(task_id):] + [task_id]
                return [task_id, task_id]
            visiting.add(task_id)
            path.append(task_id)
            for dependency in task_by_id.get(task_id, {}).get("depends_on") or []:
                cycle = visit(str(dependency))
                if cycle:
                    return cycle
            path.pop()
            visiting.remove(task_id)
            visited.add(task_id)
            return None

        for task_id in task_by_id:
            cycle = visit(task_id)
            if cycle:
                return cycle
        return None

    @staticmethod
    def _trim_text(value: Any, limit: int = _CHECKPOINT_MAX_TEXT_CHARS) -> str:
        text = str(value or "").strip()
        if len(text) > limit:
            return text[:limit].rstrip() + "..."
        return text

    @staticmethod
    def _trim_list(value: Any) -> List[str]:
        return [
            _PlansMixin._trim_text(item, 320)
            for item in _PlansMixin._normalize_string_list(value)[:_CHECKPOINT_MAX_LIST_ITEMS]
        ]

    @staticmethod
    def _normalize_checkpoint(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        checkpoint: Dict[str, Any] = {
            "summary": _PlansMixin._trim_text(kwargs.get("summary")),
            "current_task_id": _PlansMixin._trim_text(kwargs.get("current_task_id"), 80),
            "next_step": _PlansMixin._trim_text(kwargs.get("next_step"), 800),
            "evidence": _PlansMixin._trim_list(kwargs.get("evidence")),
            "blockers": _PlansMixin._trim_list(kwargs.get("blockers")),
            "files_touched": _PlansMixin._trim_list(kwargs.get("files_touched")),
            "verification_status": _PlansMixin._trim_text(kwargs.get("verification_status"), 800),
        }
        normalized = {key: value for key, value in checkpoint.items() if value not in ("", [], None)}
        if normalized:
            normalized["updated_at"] = int(time.time())
        return normalized

    @staticmethod
    def _format_working_checkpoint(checkpoint: Dict[str, Any]) -> str:
        lines = ["Working checkpoint for this agent task:"]
        for key, label in (
            ("summary", "Summary"),
            ("current_task_id", "Current task"),
            ("next_step", "Next step"),
            ("verification_status", "Verification"),
        ):
            value = checkpoint.get(key)
            if value:
                lines.append(f"- {label}: {value}")
        for key, label in (
            ("evidence", "Evidence"),
            ("blockers", "Blockers"),
            ("files_touched", "Files touched"),
        ):
            values = checkpoint.get(key)
            if values:
                rendered = "; ".join(str(item) for item in values)
                lines.append(f"- {label}: {rendered}")
        lines.append("Treat this as operational scratch state; current user input and tool results take precedence.")
        return "\n".join(lines)

    def _checkpoint_response(
        self,
        action: str,
        checkpoint: Dict[str, Any] | None,
        *,
        changed: bool,
    ) -> Dict[str, Any]:
        if checkpoint:
            output = self._format_working_checkpoint(checkpoint)
        else:
            output = "No working checkpoint."
        return {
            "success": True,
            "output": output,
            "working_checkpoint": {
                "action": action,
                "changed": changed,
                "checkpoint": checkpoint,
            },
        }

    def _manage_working_checkpoint(self, helper, **kwargs) -> Dict[str, Any]:
        if self.db is None:
            return {"success": False, "error": "agent_tools checkpoint storage requires database"}
        action = str(kwargs.get("action") or "").strip().lower()
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        if action == "list":
            return self._checkpoint_response(action, self._db_get_checkpoint(scope), changed=False)
        if action == "clear":
            changed = self._db_clear_checkpoint(scope)
            return self._checkpoint_response(action, None, changed=changed)
        if action == "update":
            checkpoint = self._normalize_checkpoint(kwargs)
            if not checkpoint:
                return {"success": False, "error": "checkpoint update requires at least one content field"}
            self._db_save_checkpoint(scope, checkpoint)
            return self._checkpoint_response(action, checkpoint, changed=True)
        return {"success": False, "error": f"Unknown checkpoint action: {action}"}

    def _manage_plan_tasks(self, helper, **kwargs) -> Dict:
        if self.db is None:
            return {"success": False, "error": "agent_tools plan storage requires database"}
        action = str(kwargs.get("action") or "").strip()
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        runtime_effects: Dict[str, Any] = {"scope": scope}
        plan = self._get_scope_plan(scope)
        tasks = plan.get("tasks") or []
        current_contract = plan.get("contract")
        contract_update, contract_error = self._contract_from_kwargs(kwargs)
        if contract_error:
            if action == "add":
                return self._plan_contract_repair_response(contract_error, kwargs.get("tasks") or [])
            return {"success": False, "error": contract_error}
        effective_contract = current_contract if contract_update is _CONTRACT_UNSET else contract_update
        contract_changed = contract_update is not _CONTRACT_UNSET and contract_update != current_contract

        if action == "add":
            items = kwargs.get("tasks") or []
            if not items and contract_update is _CONTRACT_UNSET:
                return {"success": False, "error": "No tasks provided"}
            candidate_tasks = self._copy_plan_tasks(tasks)
            blocked_transitions: List[str] = []
            completed_transitions: List[str] = []
            for item in items:
                task_id = str(item.get("id") or "").strip()
                content = str(item.get("content") or "").strip()
                status = str(item.get("status") or "pending").strip()
                depends_on = self._normalize_depends_on(item.get("depends_on"))
                if not task_id or not content:
                    return {"success": False, "error": "Task requires id and content"}
                if status not in TASK_STATUSES:
                    return {"success": False, "error": f"Invalid task status: {status}"}
                existing = next((task for task in candidate_tasks if task.get("id") == task_id), None)
                previous_status = existing.get("status") if existing else None
                if existing:
                    existing["content"] = content
                    existing["status"] = status
                    existing["depends_on"] = depends_on
                    existing["updated_at"] = int(time.time())
                else:
                    now = int(time.time())
                    candidate_tasks.append(
                        {
                            "id": task_id,
                            "content": content,
                            "status": status,
                            "depends_on": depends_on,
                            "created_at": now,
                            "updated_at": now,
                        }
                    )
                if status == "blocked" and previous_status != "blocked":
                    blocked_transitions.append(task_id)
                if status == "completed" and previous_status != "completed":
                    completed_transitions.append(task_id)
            validation_error = self._validate_plan_tasks(candidate_tasks)
            if validation_error:
                return {"success": False, "error": validation_error}
            if candidate_tasks:
                contract_validation_error = self._contract_validation_error(effective_contract)
                if contract_validation_error:
                    return self._plan_contract_repair_response(contract_validation_error, items)
            changed = bool(items) or contract_changed
            if changed:
                self._save_scope_plan(scope, candidate_tasks, contract=effective_contract)
                runtime_effects["replan"] = [
                    {"reason": "blocked", "task_id": task_id}
                    for task_id in blocked_transitions
                ]
                all_closed = bool(candidate_tasks) and all(
                    t.get("status") in CLOSED_STATUSES for t in candidate_tasks
                )
                runtime_effects["verify"] = (
                    [{"task_id": completed_transitions[-1]}]
                    if completed_transitions and all_closed
                    else []
                )
            response = self._tasks_response(
                action,
                candidate_tasks,
                changed=changed,
                contract=effective_contract,
            )
            if changed:
                response["_agent_runtime_effects"] = runtime_effects
            return response

        if action == "update":
            items = kwargs.get("tasks") or []
            if not items and contract_update is _CONTRACT_UNSET:
                return {"success": False, "error": "No tasks provided"}
            candidate_tasks = self._copy_plan_tasks(tasks)
            changed = contract_changed
            blocked_transitions = []
            completed_transitions = []
            for item in items:
                task_id = str(item.get("id") or "").strip()
                existing = next((task for task in candidate_tasks if task.get("id") == task_id), None)
                if not existing:
                    continue
                item_changed = False
                if "content" in item:
                    content = str(item.get("content") or "").strip()
                    if content and existing.get("content") != content:
                        existing["content"] = content
                        item_changed = True
                if "status" in item:
                    status = str(item.get("status") or "").strip()
                    if status not in TASK_STATUSES:
                        return {"success": False, "error": f"Invalid task status: {status}"}
                    if existing.get("status") != status:
                        existing["status"] = status
                        item_changed = True
                        if status == "blocked":
                            blocked_transitions.append(task_id)
                        if status == "completed":
                            completed_transitions.append(task_id)
                if "depends_on" in item:
                    depends_on = self._normalize_depends_on(item.get("depends_on"))
                    if self._normalize_depends_on(existing.get("depends_on")) != depends_on:
                        existing["depends_on"] = depends_on
                        item_changed = True
                if item_changed:
                    existing["updated_at"] = int(time.time())
                    changed = True
            if changed:
                validation_error = self._validate_plan_tasks(candidate_tasks)
                if validation_error:
                    return {"success": False, "error": validation_error}
                self._save_scope_plan(scope, candidate_tasks, contract=effective_contract)
                runtime_effects["replan"] = [
                    {"reason": "blocked", "task_id": task_id}
                    for task_id in blocked_transitions
                ]
                all_closed = bool(candidate_tasks) and all(
                    t.get("status") in CLOSED_STATUSES for t in candidate_tasks
                )
                runtime_effects["verify"] = (
                    [{"task_id": completed_transitions[-1]}]
                    if completed_transitions and all_closed
                    else []
                )
            response = self._tasks_response(
                action,
                candidate_tasks,
                changed=changed,
                contract=effective_contract,
            )
            if changed:
                response["_agent_runtime_effects"] = runtime_effects
            return response

        if action == "list":
            return self._tasks_response(action, tasks, changed=False, contract=current_contract)

        if action == "clear":
            changed = bool(tasks) or current_contract is not None
            checkpoint_cleared = self._db_clear_checkpoint(scope)
            if changed:
                self._db_clear_plan(scope, clear_contract=True)
            changed = changed or checkpoint_cleared
            response = self._tasks_response(
                action,
                [],
                changed=changed,
                contract=None,
            )
            response["_agent_runtime_effects"] = {"scope": scope, "clear_scope": True}
            return response

        return {"success": False, "error": f"Unknown action: {action}"}

    @staticmethod
    def _plan_contract_repair_response(error: str, tasks: Any) -> Dict[str, Any]:
        return {
            "success": False,
            "error": error,
            "retryable": True,
            "retry_instruction": (
                "Retry agent_tools.manage_plan_tasks with action='add', the same tasks, "
                "and definition_of_done containing goal, success_criteria, and verification."
            ),
            "required_definition_of_done": {
                "goal": "Concrete end state for this user request.",
                "success_criteria": ["Observable condition that means the work is done."],
                "verification": ["Specific check to run before final delivery."],
                "constraints": ["Optional constraints from the user or active skill."],
            },
            "tasks_to_retry": tasks if isinstance(tasks, list) else [],
        }

    def _tasks_response(
        self,
        action: str,
        tasks: List[Dict[str, Any]],
        *,
        changed: bool,
        contract: Dict[str, Any] | None = None,
    ) -> Dict:
        snapshot = [self._task_public_view(task) for task in tasks]
        total = len(snapshot)
        closed = sum(1 for task in snapshot if task.get("status") in CLOSED_STATUSES)
        if snapshot:
            lines = [f"{task['id']} [{task['status']}]: {task['content']}" for task in snapshot]
            output = "\n".join(lines)
        else:
            output = "No plan tasks."
        return {
            "success": True,
            "output": output,
            "plan_tasks": {
                "action": action,
                "changed": changed,
                "tasks": snapshot,
                "definition_of_done": contract,
                "progress": {
                    "total": total,
                    "closed": closed,
                    "open": total - closed,
                },
            },
        }

    def _delivery_plan_error(self, scope: str, status: str, verification_summary: str) -> str | None:
        if status != "completed":
            return None
        plan = self._get_scope_plan(scope)
        tasks = plan.get("tasks") or []
        open_tasks = [task for task in tasks if task.get("status") not in CLOSED_STATUSES]
        if open_tasks:
            ids = ", ".join(str(task.get("id") or "") for task in open_tasks)
            return f"Cannot deliver completed status while plan tasks are still open: {ids}"
        contract = plan.get("contract")
        if isinstance(contract, dict) and contract.get("verification") and not verification_summary:
            return "deliver_to_user completed status requires verification_summary for the active plan"
        return None

