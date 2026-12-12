from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, List, cast

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from ...agent_delivery import resolve_delivery_session_id, send_agent_response, send_text_chunks
from ...session_activity import forget_session, remember_session
from ...i18n import localized_text
from ...request_context import GoalTokenBudgetExceeded, RequestContext
from ...tool_result import json_dict
from ...utils import compute_scope_key, get_thread_id, message_text
from ..hooks import DashboardTaskItem


BACKGROUND_CLOSED_STATUSES = {"completed", "failed", "cancelled", "interrupted", "delivery_partial", "delivery_failed"}
GOAL_RUN_CLOSED_STATUSES = {
    "completed",
    "blocked",
    "failed",
    "cancelled",
    "interrupted",
    "budget_exhausted",
    "delivery_partial",
    "delivery_failed",
}
GOAL_RUN_DEFAULT_LIMITS = {
    "max_runtime_seconds": 1800,
}
GOAL_RUN_MAX_CONCURRENCY = 2


def _get_send_agent_response():
    import sys

    for pkg in (
        sys.modules.get(__package__ or ""),
        getattr(sys.modules.get("bot.plugins"), "agent_tools", None),
    ):
        fn = getattr(pkg, "send_agent_response", None)
        if fn is not None and fn is not send_agent_response:
            return fn
    return send_agent_response


class _BackgroundRunsMixin:
    """Background jobs (/background) and persistent goal runs (manage_goal_runs)."""

    def _bg_t(self, key: str, fallback: str, **kwargs: Any) -> str:
        lang = self.get_bot_language() if hasattr(self, "get_bot_language") else "en"
        text = localized_text(key, lang)
        if text == key:
            text = fallback
        if kwargs:
            try:
                return text.format(**kwargs)
            except Exception:
                return fallback.format(**kwargs)
        return text

    @staticmethod
    async def _safe_edit_bg_message(query, text: str, **kwargs: Any) -> None:
        try:
            await query.edit_message_text(text, **kwargs)
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            raise

    @staticmethod
    def _is_bg_callback_owner(query, user_id: int) -> bool:
        msg = getattr(query, "message", None)
        reply_to = getattr(msg, "reply_to_message", None)
        origin_user = getattr(reply_to, "from_user", None)
        origin_user_id = getattr(origin_user, "id", None)
        if origin_user_id is not None and int(origin_user_id) != int(user_id):
            return False
        return True

    def _build_background_keyboard(self, chat_id: int, user_id: int) -> InlineKeyboardMarkup:
        scope = self._background_scope(chat_id, user_id)
        jobs = [job for job in (self.background_jobs.get(scope) or {}).values()
                if job.get("user_id") == user_id and job.get("chat_id") == chat_id]
        jobs.sort(key=lambda item: item.get("created_at", 0), reverse=True)
        rows: List[List[InlineKeyboardButton]] = []
        status_label = self._bg_t("bg_ui_btn_details", "ℹ️ Status")
        cancel_label = self._bg_t("bg_ui_btn_cancel", "❌ Cancel")
        active_idx = 0
        for job in jobs[:10]:
            if job.get("status") in BACKGROUND_CLOSED_STATUSES:
                continue
            active_idx += 1
            job_id = str(job["id"])
            rows.append([
                InlineKeyboardButton(
                    f"{active_idx}. {status_label}",
                    callback_data=f"bg_ui:status:{job_id}",
                ),
                InlineKeyboardButton(
                    cancel_label,
                    callback_data=f"bg_ui:cancel:{job_id}",
                ),
            ])
        rows.append([
            InlineKeyboardButton(self._bg_t("bg_ui_btn_refresh", "🔄 Refresh"), callback_data="bg_ui:refresh"),
            InlineKeyboardButton(self._bg_t("bg_ui_clear", "🧹 Clear done"), callback_data="bg_ui:clear"),
        ])
        return InlineKeyboardMarkup(rows)

    async def handle_background_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool | None:
        query = update.callback_query
        message = getattr(query, "message", None)
        user = update.effective_user
        if not query or not message or not user:
            return
        data = str(query.data or "")
        if data.startswith("goal_ui:"):
            return await self.handle_goal_callback(update, context)
        chat_id = int(message.chat_id)
        user_id = int(user.id)
        if not self._is_bg_callback_owner(query, user_id):
            try:
                await query.answer(
                    self._bg_t("bg_ui_unauthorized", "You cannot manage another user's background jobs."),
                    show_alert=True,
                )
            except TelegramError:
                pass
            return

        if not data.startswith("bg_ui:"):
            return
        rest = data[len("bg_ui:"):]
        action, _, target = rest.partition(":")
        scope = self._background_scope(chat_id, user_id)

        if action == "refresh":
            try:
                await query.answer()
            except TelegramError:
                pass
            await self._safe_edit_bg_message(
                query,
                await self._format_background_jobs(chat_id, user_id),
                reply_markup=self._build_background_keyboard(chat_id, user_id),
            )
            return

        if action == "clear":
            notice = self._clear_background_jobs(chat_id, user_id)
            try:
                await query.answer(notice)
            except TelegramError:
                pass
            await self._safe_edit_bg_message(
                query,
                await self._format_background_jobs(chat_id, user_id),
                reply_markup=self._build_background_keyboard(chat_id, user_id),
            )
            return

        if action in {"status", "cancel"}:
            job_id = target.strip()
            job = self._get_background_job(scope, job_id)
            if not job or int(job.get("user_id", -1)) != user_id or int(job.get("chat_id", -1)) != chat_id:
                try:
                    await query.answer(
                        self._bg_t("bg_ui_unauthorized", "Background job not found or access denied."),
                        show_alert=True,
                    )
                except TelegramError:
                    pass
                return

            if action == "status":
                try:
                    await query.answer()
                except TelegramError:
                    pass
                buttons: List[List[InlineKeyboardButton]] = []
                if job.get("status") not in BACKGROUND_CLOSED_STATUSES:
                    buttons.append([
                        InlineKeyboardButton(
                            self._bg_t("bg_ui_btn_cancel", "❌ Cancel"),
                            callback_data=f"bg_ui:cancel:{job_id}",
                        )
                    ])
                from ...telegram.tasks_controller import tasks_dashboard_refresh_callback
                buttons.append([
                    InlineKeyboardButton(
                        self._bg_t("bg_ui_btn_back", "⬅️ Back"),
                        callback_data=tasks_dashboard_refresh_callback(query) or "bg_ui:refresh",
                    )
                ])
                await self._safe_edit_bg_message(
                    query,
                    await self._format_background_job_status(chat_id, user_id, job_id),
                    reply_markup=InlineKeyboardMarkup(buttons),
                )
                return

            notice = await self._cancel_background_job(chat_id, user_id, job_id)
            try:
                await query.answer(notice)
            except TelegramError:
                pass
            from ...telegram.tasks_controller import tasks_dashboard_refresh_callback
            if tasks_dashboard_refresh_callback(query):
                return True
            await self._safe_edit_bg_message(
                query,
                await self._format_background_jobs(chat_id, user_id),
                reply_markup=self._build_background_keyboard(chat_id, user_id),
            )
            return

        try:
            await query.answer()
        except TelegramError:
            pass

    async def handle_goal_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool | None:
        query = update.callback_query
        message = getattr(query, "message", None)
        user = update.effective_user
        if not query or not message or not user:
            return
        chat_id = int(message.chat_id)
        user_id = int(user.id)
        if not self._is_bg_callback_owner(query, user_id):
            try:
                await query.answer(
                    self._bg_t("bg_ui_unauthorized", "You cannot manage another user's goal runs."),
                    show_alert=True,
                )
            except TelegramError:
                pass
            return

        data = str(query.data or "")
        if not data.startswith("goal_ui:"):
            return
        rest = data[len("goal_ui:"):]
        action, _, target = rest.partition(":")
        run_id = target.strip()

        if action == "cancel":
            if self.db_handle is None or not run_id:
                try:
                    await query.answer(self._bg_t("goal_not_found", "Goal run not found."), show_alert=True)
                except TelegramError:
                    pass
                return
            scope = self._background_scope(chat_id, user_id)
            row = await self._get_goal_run(scope, run_id, user_id=user_id)
            if not row or int(row.get("user_id", -1)) != user_id or int(row.get("chat_id", -1)) != chat_id:
                try:
                    await query.answer(
                        self._bg_t("bg_ui_unauthorized", "Goal run not found or access denied."),
                        show_alert=True,
                    )
                except TelegramError:
                    pass
                return
            result = await self._manage_goal_runs(
                None,
                action="cancel",
                run_id=run_id,
                chat_id=chat_id,
                user_id=user_id,
            )
            notice = str(result.get("output") or result.get("error") or "Updated.")
            try:
                await query.answer(notice, show_alert=not bool(result.get("success")))
            except TelegramError:
                pass
            if result.get("success") and row.get("status") not in GOAL_RUN_CLOSED_STATUSES and row.get("status") != "cancelling":
                return True
            return

        try:
            await query.answer()
        except TelegramError:
            pass

    async def contribute_prompt_fragment(self, slot: str, payload: Any) -> Any | None:
        if slot != "tasks_dashboard":
            super_fn = getattr(super(), "contribute_prompt_fragment", None)
            if super_fn is not None:
                return await super_fn(slot, payload)
            return None

        scope_mode = getattr(payload, "scope", "user")
        chat_id = int(getattr(payload, "chat_id", 0))
        user_id = int(getattr(payload, "user_id", 0))
        scope = self._background_scope(chat_id, user_id)

        details_label = self._bg_t("bg_ui_btn_details", "ℹ️ Details")
        cancel_label = self._bg_t("bg_ui_btn_cancel", "❌ Cancel")

        items: List[DashboardTaskItem] = []

        # 1. Background jobs
        if scope_mode == "all":
            bg_jobs = [
                job
                for scoped_jobs in (self.background_jobs or {}).values()
                if isinstance(scoped_jobs, dict)
                for job in scoped_jobs.values()
                if isinstance(job, dict)
            ]
        else:
            bg_jobs = [job for job in (self.background_jobs.get(scope) or {}).values()
                       if int(job.get("user_id", 0)) == user_id]
        bg_jobs.sort(key=lambda item: item.get("created_at", 0), reverse=True)
        questions = {}
        if any(job.get("question_id") for job in bg_jobs):
            if self.db_handle is not None:
                if scope_mode == "all":
                    rows = await self.db_handle.fetch_all(
                        "SELECT question_id, chat_id, user_id, status FROM agent_pending_questions WHERE status = 'waiting'", ()
                    )
                else:
                    rows = await self.db_handle.fetch_all(
                        "SELECT question_id, chat_id, user_id, status FROM agent_pending_questions WHERE status = 'waiting' AND chat_id = ? AND user_id = ?",
                        (chat_id, user_id),
                    )
            else:
                rows = self._mem_pending_questions.values()
            questions = {row["question_id"]: row for row in rows if row.get("status") == "waiting"}
        for job in bg_jobs:
            job_id = str(job.get("id") or "")
            if not job_id:
                continue
            status = str(job.get("status") or "queued")
            if job.get("question_id"):
                question = questions.get(job["question_id"])
                if (question and question.get("status") == "waiting"
                        and question.get("chat_id") == job.get("chat_id")
                        and question.get("user_id") == job.get("user_id")):
                    status = "waiting_for_input"
            prompt = str(job.get("prompt") or "").replace("\n", " ").strip()
            actions: List[tuple[str, str]] = [(details_label, f"bg_ui:status:{job_id}")]
            if job.get("status") not in BACKGROUND_CLOSED_STATUSES:
                actions.append((cancel_label, f"bg_ui:cancel:{job_id}"))
            items.append(
                DashboardTaskItem(
                    source="agent_tools",
                    category="background",
                    item_id=job_id,
                    title=prompt,
                    status=status,
                    schedule_or_meta="",
                    actions=tuple(actions),
                )
            )

        # 2. Persistent goal runs
        if self.db_handle is not None:
            if scope_mode == "all":
                goal_rows = await self.db_handle.fetch_all(
                    """
                    SELECT run_id, status, prompt, turns_used, tool_calls_used, tokens_used,
                           result_preview, error, created_at, updated_at, finished_at
                    FROM agent_goal_runs
                    ORDER BY created_at DESC
                    LIMIT 15
                    """,
                    (),
                )
            else:
                goal_rows = await self._list_goal_runs(scope, limit=-1, user_id=user_id)

            for row in goal_rows:
                run_id = str(row.get("run_id") or "")
                if not run_id:
                    continue
                status = str(row.get("status") or "queued")
                prompt = str(row.get("prompt") or "").replace("\n", " ").strip()
                meta_parts: List[str] = []
                if row.get("turns_used") is not None:
                    meta_parts.append(f"{self._bg_t('tasks_turns', 'turns')}: {row['turns_used']}")
                if row.get("tokens_used") is not None:
                    meta_parts.append(f"{self._bg_t('tasks_tokens', 'tokens')}: {row['tokens_used']}")
                goal_actions: tuple[tuple[str, str], ...] = (
                    ((cancel_label, f"goal_ui:cancel:{run_id}"),)
                    if status not in GOAL_RUN_CLOSED_STATUSES
                    else ()
                )
                items.append(
                    DashboardTaskItem(
                        source="agent_tools",
                        category="goal_runs",
                        item_id=run_id,
                        title=prompt,
                        status=status,
                        schedule_or_meta=" · ".join(meta_parts),
                        actions=goal_actions,
                    )
                )

        return items

    async def handle_background_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.effective_message
        if not message:
            return
        chat_id = message.chat_id
        user_id = update.effective_user.id if update.effective_user else chat_id
        args_text = "" if update.callback_query else message_text(message).strip()
        if not args_text or args_text == "list":
            await message.reply_text(
                await self._format_background_jobs(chat_id, user_id),
                reply_markup=self._build_background_keyboard(chat_id, user_id),
            )
            return

        action, _, rest = args_text.partition(" ")
        action = action.lower().strip()
        if action == "status":
            await message.reply_text(
                await self._format_background_job_status(chat_id, user_id, rest.strip()),
            )
            return
        if action == "cancel":
            await message.reply_text(
                await self._cancel_background_job(chat_id, user_id, rest.strip()),
                parse_mode="Markdown",
            )
            return
        if action == "clear":
            await message.reply_text(self._clear_background_jobs(chat_id, user_id), parse_mode="Markdown")
            return

        if await self.openai.get_user_remaining_budget(user_id) <= 0:
            await message.reply_text(localized_text("budget_limit", self.openai.config["bot_language"]))
            return

        job = self._create_background_job(
            chat_id=chat_id,
            user_id=user_id,
            prompt=args_text,
            reply_to_message_id=message.message_id,
            message_thread_id=get_thread_id(update),
        )
        task = context.application.create_task(
            self._run_background_job(context.bot, job["scope"], job["id"]),
            update=update,
        )
        self._background_job_tasks[job["id"]] = task
        job_id = job["id"]
        task.add_done_callback(lambda _task: self._background_job_tasks.pop(job_id, None))
        await message.reply_text(
            self._bg_t("bg_started", "Background job `{job_id}` started.\nUse `/background status {job_id}` or `/background cancel {job_id}`.", job_id=job["id"]),
            parse_mode="Markdown",
        )

    def _background_scope(self, chat_id: int | None, user_id: int | None) -> str:
        return compute_scope_key(chat_id=chat_id, user_id=user_id)

    def _load_background_jobs(self) -> None:
        try:
            if not self.background_jobs_file:
                self.background_jobs = {}
                return
            if not os.path.exists(self.background_jobs_file):
                self.background_jobs = {}
                return
            with open(self.background_jobs_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.background_jobs = data if isinstance(data, dict) else {}
            changed = False
            for jobs in self.background_jobs.values():
                if not isinstance(jobs, dict):
                    continue
                for job in jobs.values():
                    if isinstance(job, dict) and job.get("status") in {"queued", "running"}:
                        job["status"] = "interrupted"
                        job["finished_at"] = int(time.time())
                        changed = True
            if changed:
                self._save_background_jobs()
        except Exception:
            logging.exception("Failed to load agent background jobs")
            self.background_jobs = {}

    def _save_background_jobs(self) -> None:
        try:
            if not self.background_jobs_file:
                return
            jobs_dir = os.path.dirname(self.background_jobs_file) or "."
            os.makedirs(jobs_dir, exist_ok=True)
            tmp_path = f"{self.background_jobs_file}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(self.background_jobs, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.background_jobs_file)
        except Exception:
            logging.exception("Failed to save agent background jobs")

    def _create_background_job(
        self,
        *,
        chat_id: int,
        user_id: int,
        prompt: str,
        reply_to_message_id: int | None,
        message_thread_id: int | None,
    ) -> Dict[str, Any]:
        scope = self._background_scope(chat_id, user_id)
        job_id = time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
        job = {
            "id": job_id,
            "scope": scope,
            "chat_id": chat_id,
            "user_id": user_id,
            "prompt": prompt,
            "status": "queued",
            "created_at": int(time.time()),
            "reply_to_message_id": reply_to_message_id,
            "message_thread_id": message_thread_id,
        }
        self.background_jobs.setdefault(scope, {})[job_id] = job
        self._save_background_jobs()
        return job

    def _get_background_job(self, scope: str, job_id: str) -> Dict[str, Any] | None:
        if not job_id:
            return None
        return (self.background_jobs.get(scope) or {}).get(job_id)

    async def _background_display_status(self, job: Dict[str, Any]) -> str:
        if job.get("question_id"):
            question = await self._pq_get(job["question_id"])
            if (question and question.get("status") == "waiting"
                    and question.get("chat_id") == job.get("chat_id")
                    and question.get("user_id") == job.get("user_id")):
                return self._bg_t("tasks_status_waiting_for_input", "waiting for input")
        status = str(job.get("status") or "queued")
        return self._bg_t(f"tasks_status_{status}", status)

    async def _format_background_jobs(self, chat_id: int, user_id: int) -> str:
        scope = self._background_scope(chat_id, user_id)
        jobs = [job for job in (self.background_jobs.get(scope) or {}).values()
                if job.get("user_id") == user_id and job.get("chat_id") == chat_id]
        if not jobs:
            return self._bg_t("bg_empty", "No background jobs yet.\n\nUsage:\n`/background summarize the latest uploaded document`\n`/background status <job_id>`\n`/background cancel <job_id>`")
        jobs.sort(key=lambda item: item.get("created_at", 0), reverse=True)
        lines = [self._bg_t("bg_list_title", "Background jobs:")]
        for job in jobs[:10]:
            prompt = str(job.get("prompt") or "").replace("\n", " ")
            if len(prompt) > 80:
                prompt = prompt[:77] + "..."
            status = await self._background_display_status(job)
            lines.append(f"- `{job.get('id')}` {status}: {prompt}")
        lines.append(self._bg_t("bg_clear_hint", "\nUse `/background clear` to remove closed jobs from this list."))
        return "\n".join(lines)

    async def _format_background_job_status(self, chat_id: int, user_id: int, job_id: str) -> str:
        scope = self._background_scope(chat_id, user_id)
        job = self._get_background_job(scope, job_id)
        if not job or job.get("user_id") != user_id or job.get("chat_id") != chat_id:
            return self._bg_t("bg_not_found", "Background job not found.")
        lines = [
            self._bg_t("bg_detail_title", "Background job `{job_id}`", job_id=job["id"]),
            f"{self._bg_t('bg_status_label', 'Status')}: {await self._background_display_status(job)}",
            self._bg_t("bg_prompt", "Prompt: {prompt}", prompt=job.get("prompt")),
        ]
        if job.get("result_preview"):
            lines.append(self._bg_t("bg_result_preview", "Result preview: {result}", result=job["result_preview"]))
        if job.get("error"):
            lines.append(self._bg_t("bg_error", "Error: {error}", error=self.t("generic_error_try_again")))
        return "\n".join(lines)

    async def _cancel_background_job(self, chat_id: int, user_id: int, job_id: str) -> str:
        scope = self._background_scope(chat_id, user_id)
        job = self._get_background_job(scope, job_id)
        if not job or job.get("user_id") != user_id or job.get("chat_id") != chat_id:
            return self._bg_t("bg_not_found", "Background job not found.")
        if job.get("status") in BACKGROUND_CLOSED_STATUSES:
            return self._bg_t("bg_already_closed", "Background job `{job_id}` is already {status}.", job_id=job_id, status=self._bg_t(f"tasks_status_{job.get('status')}", str(job.get("status"))))
        job["status"] = "cancelled"
        job["finished_at"] = int(time.time())
        task = self._background_job_tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        self._save_background_jobs()
        return self._bg_t("bg_cancelled", "Background job `{job_id}` cancelled.", job_id=job_id)

    def _clear_background_jobs(self, chat_id: int, user_id: int) -> str:
        scope = self._background_scope(chat_id, user_id)
        jobs = self.background_jobs.get(scope) or {}
        before = len(jobs)
        self.background_jobs[scope] = {
            job_id: job
            for job_id, job in jobs.items()
            if job.get("status") not in BACKGROUND_CLOSED_STATUSES
            or job.get("user_id") != user_id or job.get("chat_id") != chat_id
        }
        removed = before - len(self.background_jobs[scope])
        self._save_background_jobs()
        return self._bg_t("bg_cleared", "Removed {count} closed background job(s).", count=removed)

    async def _run_background_job(self, bot, scope: str, job_id: str) -> None:
        job = self._get_background_job(scope, job_id)
        if not job:
            return
        job["status"] = "running"
        job["started_at"] = int(time.time())
        self._save_background_jobs()
        chat_id = int(job["chat_id"])
        session_id = None
        try:
            helper = getattr(self, "openai", None)
            if not helper or not hasattr(helper, "get_chat_response"):
                raise RuntimeError("OpenAI helper is not available for background jobs")
            # Сессию закрепляем до запуска: и инструменты, и доставка файлов видят одну и ту же
            session_id = await resolve_delivery_session_id(helper, chat_id)
            remember_session(chat_id, session_id)
            request_context = RequestContext(
                chat_id=int(job["chat_id"]),
                user_id=int(job["user_id"]),
                message_id=job.get("reply_to_message_id"),
                request_id=f"background_{job_id}",
                background=True,
                session_id=session_id,
            )
            response, total_tokens = await helper.get_chat_response(
                chat_id=int(job["chat_id"]),
                query=str(job["prompt"]),
                request_id=f"background_{job_id}",
                user_id=int(job["user_id"]),
                request_context=request_context,
            )
            if job.get("status") == "cancelled":
                return
            payload = (json_dict(response) or {}).get("direct_result")
            if isinstance(payload, dict) and payload.get("kind") == "already_delivered":
                job["question_id"] = payload.get("question_id")
            job["finished_at"] = int(time.time())
            job["tokens"] = total_tokens
            job["result_preview"] = self._background_result_preview(response)
            delivery_outcomes = []
            try:
                await _get_send_agent_response()(
                    bot,
                    chat_id=int(job["chat_id"]),
                    response=response,
                    reply_to_message_id=job.get("reply_to_message_id"),
                    message_thread_id=job.get("message_thread_id"),
                    title=self._bg_t("bg_delivery_completed", "Background job `{job_id}` completed.", job_id=job_id),
                    config=getattr(helper, "config", None),
                    db=getattr(helper, "db", None),
                    session_id=session_id,
                    user_id=job.get("user_id"),
                    storage_root=self.storage_root,
                    delivery_outcomes=delivery_outcomes,
                )
                if all(delivery_outcomes):
                    job["status"] = "completed"
                else:
                    job["status"] = "delivery_partial" if any(delivery_outcomes) else "delivery_failed"
            except Exception:
                logging.exception("Background job %s delivery failed", job_id)
                job["status"] = "delivery_failed"
            self._save_background_jobs()
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["finished_at"] = int(time.time())
            self._save_background_jobs()
            return
        except Exception as exc:
            logging.exception("Background job %s failed", job_id)
            job["status"] = "failed"
            job["finished_at"] = int(time.time())
            job["error"] = str(exc)
            self._save_background_jobs()
            await send_text_chunks(
                bot,
                chat_id=int(job["chat_id"]),
                text=self._bg_t("bg_failed", "Background job `{job_id}` failed: {error}", job_id=job_id, error=self.t("generic_error_try_again")),
                reply_to_message_id=job.get("reply_to_message_id"),
                message_thread_id=job.get("message_thread_id"),
                config=getattr(locals().get("helper"), "config", None),
            )
        finally:
            forget_session(chat_id, session_id)

    @staticmethod
    def _background_result_preview(response: Any) -> str:
        if isinstance(response, dict):
            payload = response.get("direct_result")
            if isinstance(payload, dict):
                text = payload.get("text") or payload.get("value") or payload.get("caption") or payload.get("kind")
                return str(text or "")[:300]
        return str(response or "")[:300]

    @staticmethod
    def _goal_status_from_response(response: Any) -> str:
        if isinstance(response, dict):
            payload = response.get("direct_result")
            if isinstance(payload, dict):
                status = str(payload.get("status") or "").strip().lower()
                if status in {"completed", "blocked"}:
                    return status
        return "completed"

    @staticmethod
    def _normalize_goal_limits(value: Any) -> Dict[str, int]:
        raw = value if isinstance(value, dict) else {}

        def bounded_int(name: str, default: int, lower: int, upper: int) -> int:
            try:
                requested = int(raw.get(name, default))
            except (TypeError, ValueError):
                requested = default
            return max(lower, min(requested, upper))

        limits = {
            "max_runtime_seconds": bounded_int(
                "max_runtime_seconds",
                GOAL_RUN_DEFAULT_LIMITS["max_runtime_seconds"],
                60,
                14400,
            ),
        }
        token_budget = raw.get("token_budget")
        if token_budget is not None:
            try:
                limits["token_budget"] = max(1, int(token_budget))
            except (TypeError, ValueError):
                pass
        return limits

    @staticmethod
    def _goal_run_prompt(prompt: str, definition_of_done: Dict[str, Any] | None, limits: Dict[str, int]) -> str:
        dod_text = (
            json.dumps(definition_of_done, ensure_ascii=False, sort_keys=True)
            if definition_of_done else "{}"
        )
        return (
            "Controlled background goal run.\n"
            f"Objective:\n{prompt}\n\n"
            f"Definition of done:\n{dod_text}\n\n"
            "Limits to respect:\n"
            f"- max_runtime_seconds: {limits.get('max_runtime_seconds')}\n"
            f"- token_budget: {limits.get('token_budget', 'not set')}\n\n"
            "Use tools only when needed. If you hit an environment or harness problem "
            "(missing file, broken credential, silent tool failure), log it via "
            "agent_tools.report_environment_issue. Finish through agent_tools.deliver_to_user with "
            "status=completed or status=blocked and include verification_summary or blocked_reason."
        )

    async def _manage_goal_runs(self, helper, *, request_context=None, **kwargs) -> Dict[str, Any]:
        if self.db_handle is None:
            return {"success": False, "error": "agent_tools goal runs require database"}
        action = str(kwargs.get("action") or "").strip().lower()
        chat_id = kwargs.get("chat_id")
        user_id = kwargs.get("user_id")
        if request_context is not None:
            chat_id = getattr(request_context, "plugin_chat_id", None) or chat_id
            user_id = getattr(request_context, "user_id", None) or user_id
        if chat_id is None or user_id is None:
            return {"success": False, "error": "Chat and user are required"}
        scope = self._background_scope(chat_id, user_id)
        if action == "start":
            prompt = str(kwargs.get("prompt") or "").strip()
            if not prompt:
                return {"success": False, "error": "manage_goal_runs start requires prompt"}
            definition = self._normalize_existing_contract(kwargs.get("definition_of_done"))
            if definition is None:
                return {
                    "success": False,
                    "error": "manage_goal_runs start requires definition_of_done with goal, success_criteria, and verification",
                }
            validation_error = self._contract_validation_error(definition)
            if validation_error:
                return {"success": False, "error": validation_error}
            limits = self._normalize_goal_limits(kwargs.get("limits"))
            run_id = time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
            now = int(time.time())
            await self.db_handle.execute(
                """
                INSERT INTO agent_goal_runs
                (run_id, scope, chat_id, user_id, reply_to_message_id, message_thread_id,
                 prompt, definition_of_done, status, limits, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                """,
                (
                    run_id,
                    scope,
                    int(cast(int, chat_id)),
                    int(cast(int, user_id if user_id is not None else chat_id)),
                    kwargs.get("message_id"),
                    getattr(request_context, "message_thread_id", None) if request_context is not None else None,
                    prompt,
                    json.dumps(definition, ensure_ascii=False),
                    json.dumps(limits, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            await self._append_goal_event(run_id, "queued", "Goal run queued", {"limits": limits})
            return {
                "success": True,
                "goal_run": {
                    "run_id": run_id,
                    "status": "queued",
                    "limits": limits,
                    "definition_of_done": definition,
                },
                "output": self._bg_t("goal_queued", "Goal run `{run_id}` queued.", run_id=run_id),
            }
        if action == "list":
            rows = await self._list_goal_runs(scope, user_id=user_id)
            return {"success": True, "goal_runs": rows, "output": self._format_goal_run_list(rows)}
        if action == "status":
            run_id = str(kwargs.get("run_id") or "").strip()
            row = await self._get_goal_run(scope, run_id, user_id=user_id)
            if not row:
                return {"success": False, "error": self._bg_t("goal_not_found", "Goal run not found.")}
            return {"success": True, "goal_run": row, "output": self._format_goal_run_status(row)}
        if action == "cancel":
            run_id = str(kwargs.get("run_id") or "").strip()
            row = await self._get_goal_run(scope, run_id, user_id=user_id)
            if not row:
                return {"success": False, "error": self._bg_t("goal_not_found", "Goal run not found.")}
            if row.get("status") in GOAL_RUN_CLOSED_STATUSES:
                return {"success": True, "goal_run": row, "output": self._bg_t("goal_already_closed", "Goal run `{run_id}` is already {status}.", run_id=run_id, status=self._bg_t(f"tasks_status_{row.get('status')}", str(row.get("status"))))}
            now = int(time.time())
            if row.get("status") == "queued":
                cancelled = await self.db_handle.fetch_one(
                    """
                    UPDATE agent_goal_runs
                    SET cancel_requested = 1, status = 'cancelled', finished_at = ?, updated_at = ?
                    WHERE scope = ? AND run_id = ? AND status = 'queued'
                    RETURNING *
                    """,
                    (now, now, scope, run_id),
                )
                if cancelled:
                    await self._append_goal_event(run_id, "cancelled", "Queued goal run cancelled", {})
                    return {"success": True, "run_id": run_id, "output": self._bg_t("goal_cancelled", "Goal run `{run_id}` cancelled.", run_id=run_id)}
                row = await self._get_goal_run(scope, run_id, user_id=user_id)
                if not row:
                    return {"success": False, "error": self._bg_t("goal_not_found", "Goal run not found.")}
                if row.get("status") in GOAL_RUN_CLOSED_STATUSES:
                    return {"success": True, "goal_run": row, "output": self._bg_t("goal_already_closed", "Goal run `{run_id}` is already {status}.", run_id=run_id, status=self._bg_t(f"tasks_status_{row.get('status')}", str(row.get("status"))))}
            if row.get("status") == "cancelling":
                return {"success": True, "run_id": run_id, "output": self._bg_t("goal_already_cancelling", "Goal run `{run_id}` cancellation already requested.", run_id=run_id)}
            cancelling = await self.db_handle.fetch_one(
                """
                UPDATE agent_goal_runs
                SET cancel_requested = 1, status = 'cancelling', updated_at = ?
                WHERE scope = ? AND run_id = ? AND status = 'running'
                RETURNING *
                """,
                (now, scope, run_id),
            )
            if not cancelling:
                row = await self._get_goal_run(scope, run_id, user_id=user_id)
                if row and row.get("status") in GOAL_RUN_CLOSED_STATUSES:
                    return {"success": True, "goal_run": row, "output": self._bg_t("goal_already_closed", "Goal run `{run_id}` is already {status}.", run_id=run_id, status=self._bg_t(f"tasks_status_{row.get('status')}", str(row.get("status"))))}
                return {"success": False, "error": self._bg_t("goal_cannot_cancel", "Goal run could not be cancelled from its current state")}
            task = self._goal_run_tasks.get(run_id)
            if task and not task.done():
                task.cancel()
            await self._append_goal_event(run_id, "cancel_requested", "Goal run cancellation requested", {})
            return {"success": True, "run_id": run_id, "output": self._bg_t("goal_cancelling", "Goal run `{run_id}` cancellation requested.", run_id=run_id)}
        if action == "clear":
            rows = await self.db_handle.fetch_all(
                f"SELECT run_id FROM agent_goal_runs WHERE scope = ? AND user_id = ? AND status IN ({','.join('?' for _ in GOAL_RUN_CLOSED_STATUSES)})",
                (scope, user_id, *sorted(GOAL_RUN_CLOSED_STATUSES)),
            )
            run_ids = [str(row["run_id"]) for row in rows]
            if run_ids:
                placeholders = ",".join("?" for _ in run_ids)
                async with self.db_handle.transaction() as tx:
                    await tx.execute(f"DELETE FROM agent_goal_run_events WHERE run_id IN ({placeholders})", tuple(run_ids))
                    await tx.execute(f"DELETE FROM agent_goal_runs WHERE run_id IN ({placeholders})", tuple(run_ids))
            return {"success": True, "cleared": len(run_ids), "output": self._bg_t("goal_cleared", "Removed {count} closed goal run(s).", count=len(run_ids))}
        return {"success": False, "error": f"Unknown goal run action: {action}"}

    async def _list_goal_runs(self, scope: str, *, limit: int = 10, user_id: int | None = None) -> List[Dict[str, Any]]:
        rows = await self.db_handle.fetch_all(
            """
            SELECT run_id, status, prompt, turns_used, tool_calls_used, tokens_used,
                   result_preview, error, created_at, updated_at, finished_at
            FROM agent_goal_runs
            WHERE scope = ? AND (? IS NULL OR user_id = ?)
            ORDER BY created_at DESC, run_id DESC
            LIMIT ?
            """,
            (scope, user_id, user_id, limit),
        )
        return rows

    async def _get_goal_run(self, scope: str, run_id: str, *, user_id: int | None = None) -> Dict[str, Any] | None:
        if not run_id:
            return None
        return await self.db_handle.fetch_one(
            """
            SELECT *
            FROM agent_goal_runs
            WHERE scope = ? AND run_id = ? AND (? IS NULL OR user_id = ?)
            """,
            (scope, run_id, user_id, user_id),
        )

    async def _append_goal_event(self, run_id: str, event_type: str, message: str, payload: Any) -> None:
        if self.db_handle is None:
            return
        await self.db_handle.execute(
            """
            INSERT INTO agent_goal_run_events (run_id, event_type, message, payload, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event_type,
                message,
                json.dumps(payload or {}, ensure_ascii=False),
                int(time.time()),
            ),
        )

    def _format_goal_run_list(self, rows: List[Dict[str, Any]]) -> str:
        if not rows:
            return self._bg_t("goal_empty", "No goal runs yet.")
        lines = [self._bg_t("goal_list_title", "Goal runs:")]
        for row in rows:
            prompt = str(row.get("prompt") or "").replace("\n", " ")
            if len(prompt) > 80:
                prompt = prompt[:77] + "..."
            status = str(row.get("status") or "queued")
            lines.append(f"- `{row.get('run_id')}` {self._bg_t(f'tasks_status_{status}', status)}: {prompt}")
        return "\n".join(lines)

    def _format_goal_run_status(self, row: Dict[str, Any]) -> str:
        lines = [
            self._bg_t("goal_title", "Goal run `{run_id}`", run_id=row.get("run_id")),
            self._bg_t("bg_status_label", "Status") + ": " + self._bg_t(f"tasks_status_{row.get('status')}", str(row.get("status"))),
            self._bg_t("bg_prompt", "Prompt: {prompt}", prompt=row.get("prompt")),
        ]
        if row.get("tokens_used") is not None:
            lines.append(self._bg_t("goal_tokens", "Tokens: {count}", count=row.get("tokens_used")))
        if row.get("result_preview"):
            lines.append(self._bg_t("bg_result_preview", "Result preview: {result}", result=row.get("result_preview")))
        if row.get("error"):
            lines.append(self._bg_t("bg_error", "Error: {error}", error=self.t("generic_error_try_again")))
        return "\n".join(lines)

    async def _goal_runs_tick(self, *, application=None) -> None:
        if self.db_handle is None:
            return
        active = {run_id: task for run_id, task in self._goal_run_tasks.items() if not task.done()}
        self._goal_run_tasks = active
        await self._interrupt_orphaned_goal_runs(set(active))
        if len(active) >= GOAL_RUN_MAX_CONCURRENCY:
            return
        rows = await self.db_handle.fetch_all(
            """
            SELECT run_id
            FROM agent_goal_runs
            WHERE status = 'queued'
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (GOAL_RUN_MAX_CONCURRENCY - len(active),),
        )
        for row in rows:
            run_id = str(row.get("run_id") or "")
            if not run_id or run_id in self._goal_run_tasks:
                continue
            task = asyncio.create_task(self._run_goal_run(application, run_id))
            self._goal_run_tasks[run_id] = task

            def _forget_goal_run(_task: object, rid: str = run_id) -> None:
                self._goal_run_tasks.pop(rid, None)

            task.add_done_callback(_forget_goal_run)

    async def _interrupt_orphaned_goal_runs(self, active_run_ids: set[str]) -> None:
        rows = await self.db_handle.fetch_all(
            "SELECT run_id FROM agent_goal_runs WHERE status IN ('running', 'cancelling')",
            (),
        )
        now = int(time.time())
        for row in rows:
            run_id = str(row.get("run_id") or "")
            if not run_id or run_id in active_run_ids:
                continue
            interrupted = await self.db_handle.fetch_one(
                """
                UPDATE agent_goal_runs
                SET status = 'interrupted',
                    error = COALESCE(error, 'Goal run interrupted before completion'),
                    finished_at = COALESCE(finished_at, ?),
                    updated_at = ?
                WHERE run_id = ? AND status IN ('running', 'cancelling')
                RETURNING run_id
                """,
                (now, now, run_id),
            )
            if interrupted:
                await self._append_goal_event(
                    run_id,
                    "interrupted",
                    "Goal run interrupted before completion",
                    {},
                )

    async def _run_goal_run(self, application, run_id: str) -> None:
        now = int(time.time())
        row = await self.db_handle.fetch_one(
            """
            UPDATE agent_goal_runs
            SET status = 'running', started_at = ?, updated_at = ?
            WHERE run_id = ? AND status = 'queued' AND cancel_requested = 0
            RETURNING *
            """,
            (now, now, run_id),
        )
        if not row:
            return
        await self._append_goal_event(run_id, "started", "Goal run started", {})
        chat_id = int(row["chat_id"])
        session_id = None
        response = total_tokens = preview = None
        request_context = None
        try:
            helper = getattr(self, "openai", None)
            if not helper or not hasattr(helper, "get_chat_response"):
                raise RuntimeError("OpenAI helper is not available for goal runs")
            limits = json.loads(row.get("limits") or "{}")
            definition = json.loads(row.get("definition_of_done") or "{}")
            prompt = self._goal_run_prompt(str(row.get("prompt") or ""), definition, limits)
            bot = getattr(application, "bot", None) if application is not None else None
            session_id = await resolve_delivery_session_id(helper, chat_id)
            remember_session(chat_id, session_id)
            max_runtime_seconds = int(
                limits.get("max_runtime_seconds") or GOAL_RUN_DEFAULT_LIMITS["max_runtime_seconds"]
            )
            request_context = RequestContext(
                chat_id=int(row["chat_id"]),
                user_id=int(row["user_id"]),
                message_id=row.get("reply_to_message_id"),
                request_id=f"goal_{run_id}",
                background=True,
                session_id=session_id,
                runtime_limit_seconds=max_runtime_seconds,
                token_budget=limits.get("token_budget"),
            )
            response, total_tokens = await asyncio.wait_for(
                helper.get_chat_response(
                    chat_id=int(row["chat_id"]),
                    query=prompt,
                    request_id=f"goal_{run_id}",
                    user_id=int(row["user_id"]),
                    request_context=request_context,
                ),
                timeout=max_runtime_seconds,
            )
            if "used" in request_context.token_usage:
                total_tokens = request_context.token_usage["used"]
            preview = self._background_result_preview(response)
            current = await self.db_handle.fetch_one("SELECT cancel_requested FROM agent_goal_runs WHERE run_id = ?", (run_id,))
            if current and int(current.get("cancel_requested") or 0):
                await self._finish_goal_run(
                    run_id, "cancelled", tokens_used=total_tokens, result_preview=preview, final_result=response,
                )
                return
            status = self._goal_status_from_response(response)
            if limits.get("token_budget") and total_tokens and int(total_tokens) > int(limits["token_budget"]):
                status = "budget_exhausted"
            delivery_error = None
            if bot is not None:
                delivery_outcomes = []
                try:
                    sent = await _get_send_agent_response()(
                        bot,
                        chat_id=int(row["chat_id"]),
                        response=response,
                        reply_to_message_id=row.get("reply_to_message_id"),
                        message_thread_id=row.get("message_thread_id"),
                        title=self._bg_t("bg_goal_finished", "Goal run `{run_id}` {status}.", run_id=run_id, status=self._bg_t(f"tasks_status_{status}", status)),
                        config=getattr(helper, "config", None),
                        db=getattr(helper, "db", None),
                        session_id=session_id,
                        user_id=row.get("user_id"),
                        storage_root=self.storage_root,
                        delivery_outcomes=delivery_outcomes,
                    )
                    if delivery_outcomes and not all(delivery_outcomes):
                        status = "delivery_partial" if any(delivery_outcomes) else "delivery_failed"
                    elif not delivery_outcomes and not sent:
                        payload = (json_dict(response) or {}).get("direct_result")
                        if not isinstance(payload, dict) or payload.get("kind") != "already_delivered":
                            status = "delivery_failed"
                except Exception as exc:
                    logging.exception("Goal run %s delivery failed", run_id)
                    status = "delivery_partial" if any(delivery_outcomes) else "delivery_failed"
                    delivery_error = str(exc)
            await self._finish_goal_run(
                run_id, status, tokens_used=total_tokens, result_preview=preview,
                final_result=response, error=delivery_error,
            )
        except GoalTokenBudgetExceeded as exc:
            await self._finish_goal_run(run_id, "budget_exhausted", tokens_used=request_context.token_usage.get("used", 0), error=str(exc))
        except asyncio.TimeoutError:
            await self._finish_goal_run(run_id, "budget_exhausted", tokens_used=request_context.token_usage.get("used", total_tokens) if request_context else total_tokens, error="Goal run exceeded max_runtime_seconds")
        except asyncio.CancelledError:
            await self._finish_goal_run(
                run_id, "cancelled", tokens_used=request_context.token_usage.get("used", total_tokens) if request_context else total_tokens, result_preview=preview, final_result=response,
            )
            raise
        except Exception as exc:
            logging.exception("Goal run %s failed", run_id)
            await self._finish_goal_run(run_id, "failed", tokens_used=request_context.token_usage.get("used", total_tokens) if request_context else total_tokens, error=str(exc))
        finally:
            forget_session(chat_id, session_id)

    async def _finish_goal_run(
        self,
        run_id: str,
        status: str,
        *,
        tokens_used: int | None = None,
        result_preview: str | None = None,
        final_result: Any = None,
        error: str | None = None,
    ) -> None:
        now = int(time.time())
        await self.db_handle.execute(
            """
            UPDATE agent_goal_runs
            SET status = ?, tokens_used = COALESCE(?, tokens_used),
                result_preview = COALESCE(?, result_preview),
                final_result = COALESCE(?, final_result),
                error = COALESCE(?, error),
                finished_at = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (
                status,
                tokens_used,
                result_preview,
                json.dumps(final_result, ensure_ascii=False, default=str) if final_result is not None else None,
                error,
                now,
                now,
                run_id,
            ),
        )
        await self._append_goal_event(run_id, status, f"Goal run {status}", {"error": error} if error else {})

