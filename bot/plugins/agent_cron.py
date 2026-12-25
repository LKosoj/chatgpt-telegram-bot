from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, cast

from ..agent_delivery import resolve_delivery_session_id, send_agent_response, send_text_chunks
from ..session_activity import forget_session, remember_session
from ..i18n import localized_text
from ..messengers import BadRequest, Button, Context, ForceReply, Keyboard, MessengerError, Update
from ..request_context import RequestContext
from ..utils import compute_scope_key, get_thread_id, message_text
from .background import BackgroundTask
from .hooks import AssistantResponsePayload, DashboardTaskItem
from .plugin import Plugin


logger = logging.getLogger(__name__)


WEEKDAYS = {
    "mon": 0, "monday": 0, "понедельник": 0, "пн": 0,
    "tue": 1, "tuesday": 1, "вторник": 1, "вт": 1,
    "wed": 2, "wednesday": 2, "среда": 2, "ср": 2,
    "thu": 3, "thursday": 3, "четверг": 3, "чт": 3,
    "fri": 4, "friday": 4, "пятница": 4, "пт": 4,
    "sat": 5, "saturday": 5, "суббота": 5, "сб": 5,
    "sun": 6, "sunday": 6, "воскресенье": 6, "вс": 6,
}

# Lease window for a claimed-but-not-finished cron job. A run is a full agent
# turn (helper.get_chat_response, possibly several tool-call rounds), longer
# than a single hindsight-extraction lease (900s), so this is sized with extra
# headroom rather than copied from that unrelated worker.
AGENT_CRON_JOB_LEASE_SECONDS = 1800

CRON_UI_PRESETS = (
    ("every 1 hour", "every 1 hour"),
    ("every 6 hours", "every 6 hours"),
    ("daily 09:00", "daily 09:00"),
    ("weekly mon 09:00", "weekly mon 09:00"),
)
CRON_UI_PENDING_TTL_SECONDS = 600
CRON_UI_MAX_PENDING = 256

# Карточка без ответа перестаёт быть открытой через TTL, чтобы не блокировать новые предложения
SUGGESTION_TTL = timedelta(hours=24)
# Отклонённое или оставленное без ответа предложение не повторяется это время
SUGGESTION_REPEAT_AFTER = timedelta(days=30)
# После явного отказа пауза на любые предложения: модель могла лишь перефразировать то же самое
SUGGESTION_PAUSE_AFTER_DECLINE = timedelta(hours=24)
SUGGESTION_PROMPT_MAX_CHARS = 1000
SUGGESTION_REASON_MAX_CHARS = 300


class AgentCronPlugin(Plugin):
    plugin_id = "agent_cron"
    function_prefix = "agent_cron"
    dangerous_tools = frozenset({"create_cron_job"})

    def __init__(self):
        self.jobs_file = os.path.join(os.path.dirname(__file__), "agent_cron_jobs.json")
        self.db_handle: Any = None
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._claim_lock = asyncio.Lock()
        self._pending_cron_add: Dict[tuple[int, int], tuple[str, float, int | None]] = {}

    def get_source_name(self) -> str:
        return "Agent Cron"

    def initialize(self, openai=None, bot=None, storage_root: str | None = None,
                    db=None, plugin_config=None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        self.db_handle = db
        if storage_root:
            self.jobs_file = os.path.join(storage_root, "agent_cron_jobs.json")
        if self.db_handle is not None:
            self.db_handle.run_sync_blocking(self._import_json_jobs_sync)

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="check_due_jobs",
                interval_seconds=60.0,
                coroutine_factory=self._check_due_jobs_tick,
            )
        ]

    async def _check_due_jobs_tick(self, *, application) -> None:
        await self._check_due_jobs(application.bot)

    def close(self) -> None:
        for task in list(self._running_tasks.values()):
            task.cancel()
        self._running_tasks.clear()

    async def close_async(self) -> None:
        tasks = [task for task in self._running_tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._running_tasks.clear()
        if self.db_handle is not None:
            # Прерванные задания возвращаем в очередь, иначе после старта они ждут конца аренды
            await self.db_handle.execute(
                """UPDATE agent_cron_jobs SET status = 'active', locked_at = NULL, locked_by = NULL
                   WHERE status = 'running' AND locked_by = ?""",
                (str(os.getpid()),),
            )

    def register_schema(self) -> List[str]:
        return [
            '''
            CREATE TABLE IF NOT EXISTS agent_cron_jobs (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                schedule TEXT NOT NULL,
                prompt TEXT NOT NULL,
                schedule_type TEXT NOT NULL,
                next_run_at TEXT,
                interval_seconds INTEGER,
                hour INTEGER,
                minute INTEGER,
                weekday INTEGER,
                status TEXT NOT NULL DEFAULT 'active',
                paused INTEGER NOT NULL DEFAULT 0,
                reply_to_message_id INTEGER,
                message_thread_id INTEGER,
                created_at TEXT NOT NULL,
                last_started_at TEXT,
                last_finished_at TEXT,
                last_error TEXT,
                last_tokens INTEGER,
                locked_at TEXT,
                locked_by TEXT
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_agent_cron_jobs_due
                ON agent_cron_jobs(paused, next_run_at)
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_agent_cron_jobs_scope
                ON agent_cron_jobs(scope)
            ''',
            '''
            CREATE TABLE IF NOT EXISTS agent_cron_suggestions (
                id TEXT PRIMARY KEY,
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                schedule TEXT NOT NULL,
                prompt TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                reply_to_message_id INTEGER,
                created_at TEXT NOT NULL,
                decided_at TEXT
            )
            ''',
            '''
            CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_cron_suggestions_open
                ON agent_cron_suggestions(chat_id) WHERE status = 'pending'
            ''',
            '''
            CREATE TABLE IF NOT EXISTS agent_cron_suggestion_optout (
                user_id INTEGER PRIMARY KEY
            )
            ''',
        ]

    @staticmethod
    def _suggestions_enabled() -> bool:
        return os.environ.get("AGENT_CRON_SUGGESTIONS_ENABLED", "true").strip().lower() == "true"

    def get_spec(self) -> List[Dict]:
        specs = [{
            "name": "create_cron_job",
            "description": (
                "Schedule an agent task for this Telegram chat. Use only when the user explicitly "
                "asks for recurring or delayed agent work."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "schedule": {"type": "string", "description": "Natural schedule text, e.g. in 10 minutes, daily at 09:00."},
                    "prompt": {"type": "string", "description": "Agent task prompt to run at the scheduled time."},
                },
                "required": ["schedule", "prompt"],
            },
        }]
        if self._suggestions_enabled():
            specs.append({
                "name": "suggest_cron_job",
                "description": (
                    "Offer the user a scheduled agent task: shows a card with buttons, nothing is scheduled "
                    "until the user confirms. Use when the conversation is about something that changes or has "
                    "a date (price, rate, deadline, trip) and a later or repeated check would clearly help, but "
                    "the user has not asked for it. Do not use for one-off questions or small talk, or when the "
                    "user explicitly asks to schedule (use create_cron_job). Call at most once per answer, then "
                    "continue the normal answer."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "schedule": {"type": "string", "description": (
                            "One of: in 10 minutes, every 6 hours, daily at 09:00, weekly mon 09:00, "
                            "tomorrow 09:00, 2026-01-31 09:00."
                        )},
                        "prompt": {"type": "string", "description": "Self-contained task text in the user's language."},
                        "reason": {"type": "string", "description": "One sentence shown to the user: why this check helps."},
                    },
                    "required": ["schedule", "prompt", "reason"],
                },
            })
        return specs

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        if function_name == "suggest_cron_job":
            return await self._suggest_job(helper, **kwargs)
        if function_name != "create_cron_job":
            return {"error": f"Unknown agent cron function: {function_name}"}
        schedule = str(kwargs.get("schedule") or "").strip()
        prompt = str(kwargs.get("prompt") or "").strip()
        if not prompt:
            return {"error": self._t("cron_prompt_empty", "Cron job prompt must not be empty.")}
        parsed = self._parse_creation_schedule(schedule)
        if not parsed:
            return {"error": self._schedule_error(schedule)}

        request_context = kwargs.get("request_context")

        def _present(val: Any) -> Any:
            if val is None or str(val).strip() == "":
                return None
            return val

        raw_chat_id = _present(kwargs.get("chat_id"))
        if raw_chat_id is None and request_context is not None:
            raw_chat_id = _present(getattr(request_context, "chat_id", None))
        raw_user_id = _present(kwargs.get("user_id"))
        if raw_user_id is None and request_context is not None:
            raw_user_id = _present(getattr(request_context, "user_id", None))
        if raw_chat_id is None and raw_user_id is None:
            return {"error": "Telegram chat_id or user_id is required to schedule a cron job."}

        try:
            chat_id = int(cast(int, raw_chat_id if raw_chat_id is not None else raw_user_id))
            user_id = int(cast(int, raw_user_id if raw_user_id is not None else chat_id))
        except (ValueError, TypeError):
            return {"error": "Telegram chat_id and user_id must be valid integers."}

        reply_to_message_id = kwargs.get("reply_to_message_id")
        if reply_to_message_id is None and request_context is not None:
            reply_to_message_id = getattr(request_context, "message_id", None)
        if reply_to_message_id is None:
            reply_to_message_id = kwargs.get("message_id")

        message_thread_id = kwargs.get("message_thread_id")
        if message_thread_id is None and request_context is not None:
            message_thread_id = getattr(request_context, "message_thread_id", None)

        job = await self._create_job(
            chat_id=chat_id,
            user_id=user_id,
            schedule=schedule,
            prompt=prompt,
            parsed=parsed,
            reply_to_message_id=reply_to_message_id,
            message_thread_id=message_thread_id,
        )
        return {"direct_result": {"kind": "text", "format": "markdown", "value": self._format_created(job)}}

    @staticmethod
    def _suggestion_fingerprint(parsed: Dict[str, Any], prompt: str) -> str:
        """Отпечаток по разобранному расписанию: «daily at 9» и «ежедневно в 09:00» совпадают."""
        kind = parsed.get("schedule_type")
        if kind == "once":
            when: tuple = (str(parsed.get("next_run_at"))[:16],)
        elif kind == "interval":
            when = (parsed.get("interval_seconds"),)
        else:
            when = (parsed.get("hour"), parsed.get("minute"), parsed.get("weekday"))
        words = " ".join(re.sub(r"[^\w\s]", " ", prompt.casefold()).split())
        return hashlib.sha256(repr((kind, when, words)).encode("utf-8")).hexdigest()

    async def _suggest_job(self, helper, **kwargs) -> Dict:
        """Только показывает карточку: задачу создаёт нажатие владельца (_handle_suggestion_button)."""
        def refuse(reason: str) -> Dict:
            return {"success": False, "error": reason}

        if not self._suggestions_enabled():
            return refuse("Scheduled task suggestions are turned off on this bot.")
        if self.db_handle is None:
            return refuse("Database is not available, a suggestion cannot be stored.")
        request_context = kwargs.get("request_context")
        if request_context is None:
            return refuse("No request context: a suggestion needs a live user conversation.")
        if request_context.autonomous or request_context.background:
            return refuse("Suggestions are not allowed from scheduled or background runs.")
        bot = getattr(helper, "bot", None)
        if bot is None:
            return refuse("Messenger is not connected, the card cannot be sent.")

        schedule = str(kwargs.get("schedule") or "").strip()
        prompt = str(kwargs.get("prompt") or "").strip()
        reason = str(kwargs.get("reason") or "").strip()
        if not prompt or not reason:
            return refuse("prompt and reason must not be empty.")
        if len(prompt) > SUGGESTION_PROMPT_MAX_CHARS or len(reason) > SUGGESTION_REASON_MAX_CHARS:
            return refuse(
                f"Too long: prompt up to {SUGGESTION_PROMPT_MAX_CHARS} characters, "
                f"reason up to {SUGGESTION_REASON_MAX_CHARS}."
            )
        parsed = self._parse_creation_schedule(schedule)
        if parsed and parsed.get("schedule_type") == "once":
            # «tomorrow 9» и «in 2 hours» считались бы от нажатия, поэтому храним точное время
            schedule = str(parsed["next_run_at"])[:16].replace("T", " ")
            parsed = self._parse_creation_schedule(schedule)
        if not parsed:
            return refuse("Schedule is not recognized or is in the past.")

        chat_id, user_id = int(request_context.chat_id), int(request_context.user_id)
        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")
        repeat_cutoff = (now - SUGGESTION_REPEAT_AFTER).isoformat(timespec="seconds")
        await self.db_handle.execute(
            "UPDATE agent_cron_suggestions SET status = 'expired' "
            "WHERE chat_id = ? AND status = 'pending' AND created_at <= ?",
            (chat_id, (now - SUGGESTION_TTL).isoformat(timespec="seconds")),
        )
        await self.db_handle.execute(
            "DELETE FROM agent_cron_suggestions WHERE chat_id = ? AND COALESCE(decided_at, created_at) <= ?",
            (chat_id, repeat_cutoff),
        )
        if await self.db_handle.fetch_one(
            "SELECT 1 FROM agent_cron_suggestion_optout WHERE user_id = ?", (user_id,)
        ):
            return refuse("The user turned task suggestions off. Do not suggest again.")

        fingerprint = self._suggestion_fingerprint(parsed, prompt)
        for job in await self._list_jobs(chat_id, user_id):
            if not self._is_completed_once(job) and self._suggestion_fingerprint(job, job["prompt"]) == fingerprint:
                return refuse("The same task is already scheduled.")
        if await self.db_handle.fetch_one(
            "SELECT 1 FROM agent_cron_suggestions WHERE chat_id = ? AND user_id = ? AND fingerprint = ? "
            "AND status IN ('declined', 'expired') AND COALESCE(decided_at, created_at) > ?",
            (chat_id, user_id, fingerprint, repeat_cutoff),
        ):
            return refuse("The user declined or ignored this suggestion recently. Do not repeat it.")
        if await self.db_handle.fetch_one(
            "SELECT 1 FROM agent_cron_suggestions WHERE chat_id = ? AND user_id = ? "
            "AND status = 'declined' AND decided_at > ?",
            (chat_id, user_id, (now - SUGGESTION_PAUSE_AFTER_DECLINE).isoformat(timespec="seconds")),
        ):
            return refuse("The user declined a suggestion recently. Do not suggest anything for now.")

        suggestion_id = uuid.uuid4().hex[:12]
        try:
            # Уникальный индекс по открытым держит «одно на чат» и при параллельных вызовах
            inserted = await self.db_handle.fetch_one(
                "INSERT INTO agent_cron_suggestions (id, chat_id, user_id, schedule, prompt, fingerprint, "
                "reply_to_message_id, created_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING RETURNING id",
                (suggestion_id, chat_id, user_id, schedule, prompt, fingerprint, request_context.message_id, now_iso),
            )
            if inserted is None:
                return refuse("Another suggestion in this chat is still waiting for an answer.")

            text = self._t(
                "cron_suggest_card",
                "💡 Suggested scheduled task\n{reason}\n\nSchedule: {schedule}\nFirst run: {next_run}\n\nTask:\n{prompt}",
                reason=reason,
                schedule=schedule,
                next_run=self._format_next_run(parsed.get("next_run_at"), self.get_bot_language()),
                prompt=prompt,
            )
            buttons = [
                Button(self._t(key, fallback), callback_data=f"cron_ui:sg:{code}:{suggestion_id}")
                for code, key, fallback in (
                    ("y", "cron_suggest_btn_create", "✅ Create"),
                    ("n", "cron_suggest_btn_decline", "✖️ No thanks"),
                    ("x", "cron_suggest_btn_never", "🔕 Stop suggesting"),
                )
            ]
            # Без parse_mode: текст модели показывается как есть, экранировать нечего
            await bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=Keyboard([buttons[:2], buttons[2:]]),
                reply_to_message_id=request_context.message_id,
            )
        except BaseException:
            # Карточки нет (ошибка или отмена, в том числе во время записи) — открытого предложения тоже
            await self.db_handle.execute("DELETE FROM agent_cron_suggestions WHERE id = ?", (suggestion_id,))
            raise
        return {
            "success": True,
            "status": "awaiting_user_decision",
            "message": "Card shown, nothing is scheduled yet. Continue your answer and do not repeat the card.",
        }

    async def _mute_suggestions(self, user_id: int) -> None:
        await self.db_handle.execute(
            "INSERT OR IGNORE INTO agent_cron_suggestion_optout (user_id) VALUES (?)", (user_id,)
        )
        await self.db_handle.execute(
            "UPDATE agent_cron_suggestions SET status = 'declined', decided_at = ? "
            "WHERE user_id = ? AND status = 'pending'",
            (datetime.now().isoformat(timespec="seconds"), user_id),
        )

    async def _handle_suggestion_button(self, update: Update, query, chat_id: int, user_id: int) -> None:
        async def answer(text: str | None = None) -> None:
            try:
                await query.answer(text, show_alert=bool(text))
            except MessengerError:
                pass

        closed = self._t("cron_suggest_closed", "This suggestion is no longer active.")
        action, _, suggestion_id = str(query.data)[len("cron_ui:sg:"):].partition(":")
        if self.db_handle is None or action not in {"y", "n", "x"}:
            await answer(closed)
            return
        row = await self.db_handle.fetch_one(
            "SELECT * FROM agent_cron_suggestions WHERE id = ? AND chat_id = ?", (suggestion_id, chat_id)
        )
        if not row:
            await answer(closed)
            return
        # Владелец проверяется по базе: карточка может отвечать не на его сообщение
        if int(row["user_id"]) != user_id:
            await answer(self._t("cron_ui_unauthorized", "You cannot manage another user's cron jobs."))
            return

        if action == "x":
            await self._mute_suggestions(user_id)
            await answer()
            await self._safe_edit_message_text(query, self._t(
                "cron_suggest_muted", "Task suggestions are off. Turn them back on: /cron suggestions on",
            ))
            return

        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")
        claim = (
            "UPDATE agent_cron_suggestions SET status = ?, decided_at = ? "
            "WHERE id = ? AND status = 'pending' AND created_at > ? RETURNING *"
        )
        claim_args = (now_iso, suggestion_id, (now - SUGGESTION_TTL).isoformat(timespec="seconds"))

        if action == "n":
            if not await self.db_handle.fetch_one(claim, ("declined", *claim_args)):
                await answer(closed)
                return
            await answer()
            await self._safe_edit_message_text(query, self._t("cron_suggest_declined", "OK, not scheduled."))
            return

        parsed = self._parse_creation_schedule(row["schedule"])
        job = None
        # Принятие и создание задачи вместе: повторное нажатие ничего не найдёт, сбой вставки вернёт pending
        async with self.db_handle.transaction() as tx:
            claimed = await tx.fetch_one(claim, ("accepted" if parsed else "expired", *claim_args))
            if claimed and parsed:
                job = await self._create_job(
                    chat_id=chat_id,
                    user_id=user_id,
                    schedule=claimed["schedule"],
                    prompt=claimed["prompt"],
                    parsed=parsed,
                    reply_to_message_id=claimed["reply_to_message_id"],
                    message_thread_id=get_thread_id(update),
                    db=tx,
                )
        if not claimed:
            await answer(closed)
            return
        await answer()
        if job is None:
            await self._safe_edit_message_text(query, self._t(
                "cron_suggest_time_passed", "The suggested time has already passed, nothing was scheduled.",
            ))
            return
        await self._safe_edit_message_text(query, self._format_created(job), parse_mode="Markdown")

    def get_commands(self) -> List[Dict]:
        return [
            {
                "command": "cron",
                "description": "Schedule, list, pause, resume, run, or remove agent tasks.",
                "handler": self.handle_cron_command,
                "handler_kwargs": {},
                "add_to_menu": True,
            },
            {
                "callback_query_handler": self.handle_cron_callback,
                "callback_pattern": "^cron_ui:",
                "handler_kwargs": {},
                "add_to_menu": False,
            },
        ]

    def get_prompt_handlers(self) -> List[Dict]:
        return [
            {
                "handler": self.handle_cron_add_prompt,
                "plugin_name": "agent_cron",
                "mirror_in_session": False,
            }
        ]

    def _t(self, key: str, fallback: str, **kwargs: Any) -> str:
        text = localized_text(key, self.get_bot_language())
        if text == key:
            text = fallback
        if kwargs:
            try:
                return text.format(**kwargs)
            except Exception:
                return fallback.format(**kwargs)
        return text

    @staticmethod
    async def _safe_edit_message_text(query, text: str, **kwargs: Any) -> None:
        try:
            await query.edit_message_text(text, **kwargs)
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            raise

    @staticmethod
    def _is_callback_owner(query, user_id: int) -> bool:
        msg = getattr(query, "message", None)
        reply_to = getattr(msg, "reply_to_message", None)
        origin_user = getattr(reply_to, "from_user", None)
        origin_user_id = getattr(origin_user, "id", None)
        if origin_user_id is not None and int(origin_user_id) != int(user_id):
            return False
        return True

    def _prune_pending_cron_add(self) -> None:
        now = time.time()
        expired = [
            key
            for key, (_, ts, _) in self._pending_cron_add.items()
            if now - ts > CRON_UI_PENDING_TTL_SECONDS
        ]
        for key in expired:
            self._pending_cron_add.pop(key, None)
        while len(self._pending_cron_add) > CRON_UI_MAX_PENDING:
            oldest_key = min(self._pending_cron_add, key=lambda k: self._pending_cron_add[k][1])
            self._pending_cron_add.pop(oldest_key, None)

    async def handle_cron_add_prompt(
        self,
        *,
        prompt: str,
        update: Update,
        context: Context,
        helper=None,
        bot=None,
    ) -> bool:
        message = update.effective_message
        if not message or not update.effective_user:
            return False
        self._prune_pending_cron_add()
        key = (int(message.chat_id), int(update.effective_user.id))
        pending = self._pending_cron_add.get(key)
        if not pending:
            return False
        reply = getattr(message, "reply_to_message", None)
        if pending[2] is None or getattr(reply, "message_id", None) != pending[2]:
            return False
        text = str(prompt or "").strip()
        if not text:
            return False
        schedule, _, _ = self._pending_cron_add.pop(key)
        parsed = self._parse_creation_schedule(schedule)
        if not parsed:
            await message.reply_text(self._schedule_error(schedule), parse_mode="Markdown")
            return True
        job = await self._create_job(
            chat_id=int(message.chat_id),
            user_id=int(update.effective_user.id),
            schedule=schedule,
            prompt=text,
            parsed=parsed,
            reply_to_message_id=message.message_id,
            message_thread_id=get_thread_id(update),
        )
        await message.reply_text(self._format_created(job), parse_mode="Markdown")
        return True

    async def handle_cron_command(self, update: Update, context: Context):
        message = update.effective_message
        if not message:
            return
        chat_id = message.chat_id
        user_id = update.effective_user.id if update.effective_user else chat_id
        args_text = "" if update.callback_query else message_text(message).strip()
        if not args_text or args_text == "list":
            jobs = await self._list_jobs(chat_id, user_id)
            text = await self._format_jobs(chat_id, user_id, jobs=jobs)
            markup = self._build_cron_keyboard(jobs)
            await message.reply_text(text, reply_markup=markup)
            return

        action, _, rest = args_text.partition(" ")
        action = action.lower().strip()
        if action == "add":
            self._pending_cron_add.pop((int(chat_id), int(user_id)), None)
            schedule, sep, prompt = rest.partition("|")
            if not sep or not prompt.strip():
                await message.reply_text(self._usage(), parse_mode="Markdown")
                return
            parsed = self._parse_creation_schedule(schedule.strip())
            if not parsed:
                await message.reply_text(self._schedule_error(schedule.strip()), parse_mode="Markdown")
                return
            job = await self._create_job(
                chat_id=chat_id,
                user_id=user_id,
                schedule=schedule.strip(),
                prompt=prompt.strip(),
                parsed=parsed,
                reply_to_message_id=message.message_id,
                message_thread_id=get_thread_id(update),
            )
            await message.reply_text(self._format_created(job), parse_mode="Markdown")
            return

        if action == "suggestions" and rest.strip() in {"on", "off"}:
            if rest.strip() == "off":
                await self._mute_suggestions(user_id)
                await message.reply_text(self._t(
                    "cron_suggest_muted", "Task suggestions are off. Turn them back on: /cron suggestions on",
                ))
            else:
                await self.db_handle.execute(
                    "DELETE FROM agent_cron_suggestion_optout WHERE user_id = ?", (user_id,)
                )
                # Человек сам просит предложения: пауза после отказов снимается, запрет повтора остаётся
                await self.db_handle.execute(
                    "UPDATE agent_cron_suggestions SET status = 'expired' "
                    "WHERE user_id = ? AND status = 'declined'",
                    (user_id,),
                )
                await message.reply_text(self._t("cron_suggest_enabled", "Task suggestions are on."))
            return

        if action in {"pause", "resume", "remove", "run"}:
            await self._handle_job_action(action, rest.strip(), chat_id, user_id, context.bot, message)
            return

        await message.reply_text(self._usage(), parse_mode="Markdown")

    def _build_cron_keyboard(self, jobs: List[Dict[str, Any]], page: int = 0) -> Keyboard:
        rows: List[List[Button]] = []
        pause_label = self._t("cron_ui_btn_pause", "⏸️ Pause")
        resume_label = self._t("cron_ui_btn_resume", "▶️ Resume")
        run_label = self._t("cron_ui_btn_run", "⚡ Run")
        delete_label = self._t("cron_ui_btn_delete", "🗑 Delete")
        page = min(max(0, page), max(0, (len(jobs) - 1) // 10))
        page_suffix = f":{page}" if page else ""
        for idx, job in enumerate(jobs[page * 10:page * 10 + 10], start=page * 10 + 1):
            job_id = str(job["id"]) + page_suffix
            if self._is_completed_once(job):
                toggle_btn = None
            elif job.get("paused"):
                toggle_btn = Button(
                    f"{idx}. {resume_label}",
                    callback_data=f"cron_ui:resume:{job_id}",
                )
            else:
                toggle_btn = Button(
                    f"{idx}. {pause_label}",
                    callback_data=f"cron_ui:pause:{job_id}",
                )
            rows.append(([toggle_btn] if toggle_btn else []) + [
                Button(run_label if toggle_btn else f"{idx}. {run_label}", callback_data=f"cron_ui:run:{job_id}"),
                Button(delete_label, callback_data=f"cron_ui:delete:{job_id}"),
            ])
        nav = []
        if page:
            nav.append(Button("⬅️", callback_data=f"cron_ui:page:{page - 1}"))
        if (page + 1) * 10 < len(jobs):
            nav.append(Button("➡️", callback_data=f"cron_ui:page:{page + 1}"))
        if nav:
            rows.append(nav)
        rows.append([
            Button(self._t("cron_ui_add", "➕ Add"), callback_data="cron_ui:add_menu"),
            Button(self._t("cron_ui_btn_refresh", "🔄 Refresh"), callback_data=f"cron_ui:page:{page}" if page else "cron_ui:refresh"),
        ])
        return Keyboard(rows)

    def _build_cron_add_keyboard(self) -> Keyboard:
        rows: List[List[Button]] = []
        for i in range(0, len(CRON_UI_PRESETS), 2):
            row = []
            for label, schedule in CRON_UI_PRESETS[i:i + 2]:
                row.append(
                    Button(
                        f"🕒 {label}",
                        callback_data=f"cron_ui:add_preset:{schedule}",
                    )
                )
            rows.append(row)
        rows.append([
            Button(self._t("cron_ui_btn_back", "⬅️ Back"), callback_data="cron_ui:refresh"),
        ])
        return Keyboard(rows)

    async def handle_cron_callback(self, update: Update, context: Context) -> bool | None:
        query = update.callback_query
        message = getattr(query, "message", None)
        user = update.effective_user
        if not query or not message or not user:
            return None
        chat_id = int(message.chat_id)
        user_id = int(user.id)
        if str(query.data or "").startswith("cron_ui:sg:"):
            await self._handle_suggestion_button(update, query, chat_id, user_id)
            return None
        if not self._is_callback_owner(query, user_id):
            try:
                await query.answer(
                    self._t("cron_ui_unauthorized", "You cannot manage another user's cron jobs."),
                    show_alert=True,
                )
            except MessengerError:
                pass
            return None

        data = str(query.data or "")
        if not data.startswith("cron_ui:"):
            return None
        rest = data[len("cron_ui:"):]
        action, _, target = rest.partition(":")
        scope = compute_scope_key(chat_id=chat_id, user_id=user_id)

        if action == "add_menu":
            try:
                await query.answer()
            except MessengerError:
                pass
            prompt_text = self._t(
                "cron_ui_add_choose_schedule",
                "Choose a schedule preset for the new cron job, or use:\n`/cron add <schedule> | <prompt>`",
            )
            await self._safe_edit_message_text(
                query,
                prompt_text,
                reply_markup=self._build_cron_add_keyboard(),
                parse_mode="Markdown",
            )
            return None

        if action == "add_preset":
            schedule = target.strip()
            if not self._parse_schedule(schedule):
                try:
                    await query.answer(self._t("cron_ui_invalid_schedule", "Invalid schedule preset."), show_alert=True)
                except MessengerError:
                    pass
                return None
            self._prune_pending_cron_add()
            pending = (schedule, time.time(), None)
            self._pending_cron_add[(chat_id, user_id)] = pending
            try:
                await query.answer()
            except MessengerError:
                pass
            ask_text = self._t(
                "cron_ui_enter_prompt",
                "Schedule selected: `{schedule}`.\nReply to this message with the task prompt (or run `/cron add {schedule} | <prompt>`).",
                schedule=schedule,
            )
            invitation = await message.reply_text(
                ask_text,
                parse_mode="Markdown",
                reply_markup=ForceReply(selective=True),
            )
            if self._pending_cron_add.get((chat_id, user_id)) is not pending:
                return None
            self._pending_cron_add[(chat_id, user_id)] = (schedule, pending[1], invitation.message_id)
            cancel = Button(self._t("action_cancel", "Cancel"), callback_data="cron_ui:cancel")
            await self._safe_edit_message_text(query, schedule, reply_markup=Keyboard([[cancel]]))
            return None

        if action in {"refresh", "cancel", "page"}:
            self._pending_cron_add.pop((chat_id, user_id), None)
            try:
                await query.answer()
            except MessengerError:
                pass
            jobs = await self._list_jobs(chat_id, user_id)
            page = int(target) if action == "page" and target.isdigit() else 0
            page = min(page, max(0, (len(jobs) - 1) // 10))
            text = await self._format_jobs(chat_id, user_id, page=page, jobs=jobs)
            await self._safe_edit_message_text(query, text, reply_markup=self._build_cron_keyboard(jobs, page))
            return None

        if action in {"pause", "resume", "run", "delete"}:
            job_id, _, page_text = target.strip().partition(":")
            page = int(page_text) if page_text.isdigit() else 0
            if not job_id or self.db_handle is None:
                try:
                    await query.answer(self._t("cron_ui_not_found", "Cron job not found."), show_alert=True)
                except MessengerError:
                    pass
                return None
            job = await self.db_handle.fetch_one(
                "SELECT * FROM agent_cron_jobs WHERE id = ? AND scope = ?", (job_id, scope)
            )
            if not job or int(job.get("user_id", -1)) != user_id or int(job.get("chat_id", -1)) != chat_id:
                try:
                    await query.answer(
                        self._t("cron_ui_unauthorized", "Cron job not found or access denied."),
                        show_alert=True,
                    )
                except MessengerError:
                    pass
                return None

            notice = ""
            if action == "pause":
                await self.db_handle.execute(
                    "UPDATE agent_cron_jobs SET paused = 1 WHERE id = ? AND scope = ?", (job_id, scope)
                )
                notice = self._t("cron_ui_paused", "Job paused.")
            elif action == "resume":
                if self._is_completed_once(job):
                    await query.answer(self._t("cron_completed_no_resume", "This one-time job is complete. Use Run to start it manually."), show_alert=True)
                    return None
                if self._parse_iso(job.get("next_run_at")) is None:
                    parsed = self._parse_schedule(job.get("schedule", ""))
                    if parsed:
                        await self.db_handle.execute(
                            '''UPDATE agent_cron_jobs
                               SET paused = 0, schedule_type = ?, next_run_at = ?, interval_seconds = ?,
                                   hour = ?, minute = ?, weekday = ?
                               WHERE id = ? AND scope = ?''',
                            (
                                parsed.get("schedule_type"), parsed.get("next_run_at"), parsed.get("interval_seconds"),
                                parsed.get("hour"), parsed.get("minute"), parsed.get("weekday"), job_id, scope,
                            ),
                        )
                    else:
                        await self.db_handle.execute(
                            "UPDATE agent_cron_jobs SET paused = 0 WHERE id = ? AND scope = ?", (job_id, scope)
                        )
                else:
                    await self.db_handle.execute(
                        "UPDATE agent_cron_jobs SET paused = 0 WHERE id = ? AND scope = ?", (job_id, scope)
                    )
                notice = self._t("cron_ui_resumed", "Job resumed.")
            elif action == "delete":
                await self.db_handle.execute(
                    "DELETE FROM agent_cron_jobs WHERE id = ? AND scope = ?", (job_id, scope)
                )
                task = self._running_tasks.get(job_id)
                if task is not None and not task.done():
                    task.cancel()
                    notice = self._t("cron_ui_deleted_cancelled", "Job deleted and its running execution cancelled.")
                else:
                    notice = self._t("cron_ui_deleted", "Job deleted.")
            elif action == "run":
                async with self._claim_lock:
                    existing = self._running_tasks.get(job_id)
                    if existing is not None and not existing.done():
                        notice = self._t("cron_ui_already_running", "Job is already running.")
                    else:
                        task = asyncio.create_task(self._run_job(context.bot, scope, job_id, manual=True))
                        self._track_running_task(job_id, task)
                        notice = self._t("cron_ui_run_queued", "Manual run started.")

            try:
                await query.answer(notice)
            except MessengerError:
                pass
            from ..telegram.tasks_controller import tasks_dashboard_refresh_callback
            if tasks_dashboard_refresh_callback(query):
                return True
            jobs = await self._list_jobs(chat_id, user_id)
            page = min(page, max(0, (len(jobs) - 1) // 10))
            text = await self._format_jobs(chat_id, user_id, page=page, jobs=jobs)
            await self._safe_edit_message_text(query, text, reply_markup=self._build_cron_keyboard(jobs, page))
            return None

        try:
            await query.answer()
        except MessengerError:
            pass
        return None

    async def _handle_job_action(self, action: str, job_id: str, chat_id: int, user_id: int, bot, message) -> None:
        scope = compute_scope_key(chat_id=chat_id, user_id=user_id)
        job = await self.db_handle.fetch_one(
            "SELECT * FROM agent_cron_jobs WHERE id = ? AND scope = ?", (job_id, scope)
        )
        if not job or int(job.get("user_id", -1)) != user_id or int(job.get("chat_id", -1)) != chat_id:
            await message.reply_text(self._t("cron_ui_not_found", "Cron job not found."))
            return
        if action == "pause":
            await self.db_handle.execute(
                "UPDATE agent_cron_jobs SET paused = 1 WHERE id = ? AND scope = ?", (job_id, scope)
            )
            await message.reply_text(self._t("cron_action_paused", "Cron job `{job_id}` paused.", job_id=job_id), parse_mode="Markdown")
            return
        if action == "resume":
            if self._is_completed_once(job):
                await message.reply_text(self._t("cron_completed_no_resume", "This one-time job is complete. Use Run to start it manually."))
                return
            if self._parse_iso(job.get("next_run_at")) is None:
                parsed = self._parse_schedule(job.get("schedule", ""))
                if parsed:
                    await self.db_handle.execute(
                        '''UPDATE agent_cron_jobs
                           SET paused = 0, schedule_type = ?, next_run_at = ?, interval_seconds = ?,
                               hour = ?, minute = ?, weekday = ?
                           WHERE id = ? AND scope = ?''',
                        (
                            parsed.get("schedule_type"), parsed.get("next_run_at"), parsed.get("interval_seconds"),
                            parsed.get("hour"), parsed.get("minute"), parsed.get("weekday"), job_id, scope,
                        ),
                    )
                    await message.reply_text(self._t("cron_action_resumed", "Cron job `{job_id}` resumed.", job_id=job_id), parse_mode="Markdown")
                    return
            await self.db_handle.execute(
                "UPDATE agent_cron_jobs SET paused = 0 WHERE id = ? AND scope = ?", (job_id, scope)
            )
            await message.reply_text(self._t("cron_action_resumed", "Cron job `{job_id}` resumed.", job_id=job_id), parse_mode="Markdown")
            return
        if action == "remove":
            await self.db_handle.execute(
                "DELETE FROM agent_cron_jobs WHERE id = ? AND scope = ?", (job_id, scope)
            )
            task = self._running_tasks.get(job_id)
            if task is not None and not task.done():
                task.cancel()
                notice = self._t("cron_action_removed_cancelled", "Cron job `{job_id}` removed and its running execution cancelled.", job_id=job_id)
            else:
                notice = self._t("cron_action_removed", "Cron job `{job_id}` removed.", job_id=job_id)
            await message.reply_text(notice, parse_mode="Markdown")
            return
        async with self._claim_lock:
            existing = self._running_tasks.get(job_id)
            if existing is not None and not existing.done():
                notice = self._t("cron_action_running", "Cron job `{job_id}` is already running.", job_id=job_id)
            else:
                task = asyncio.create_task(self._run_job(bot, scope, job_id, manual=True))
                self._track_running_task(job_id, task)
                notice = self._t("cron_action_queued", "Cron job `{job_id}` queued for manual run.", job_id=job_id)
        await message.reply_text(notice, parse_mode="Markdown")

    def _track_running_task(self, job_id: str, task: asyncio.Task) -> None:
        self._running_tasks[job_id] = task

        def _forget_cron_job(done_task: asyncio.Task, jid: str = job_id) -> None:
            if self._running_tasks.get(jid) is done_task:
                self._running_tasks.pop(jid, None)

        task.add_done_callback(_forget_cron_job)

    async def _check_due_jobs(self, bot) -> None:
        if self.db_handle is None:
            return
        async with self._claim_lock:
            now_iso, lease_cutoff_iso, worker_id = self._lease_params()
            # Exclude ids already tracked in _running_tasks (e.g. a manual /cron run
            # queued moments ago, before it has performed its own DB claim) so the
            # automatic path never claims a row it isn't going to execute — see W1.
            claimed = await self.db_handle.run_sync(
                self._claim_due_jobs_sync, now_iso, lease_cutoff_iso, worker_id,
                frozenset(self._running_tasks.keys()),
            )
            for job in claimed:
                job_id = job["id"]
                task = asyncio.create_task(self._run_job(bot, job["scope"], job_id))
                self._track_running_task(job_id, task)

    @staticmethod
    def _lease_params() -> tuple[str, str, str]:
        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")
        lease_cutoff_iso = (now - timedelta(seconds=AGENT_CRON_JOB_LEASE_SECONDS)).isoformat(timespec="seconds")
        worker_id = str(os.getpid())
        return now_iso, lease_cutoff_iso, worker_id

    def _claim_due_jobs_sync(
        self, db, now_iso: str, lease_cutoff_iso: str, worker_id: str,
        exclude_ids: frozenset[str] = frozenset(),
    ) -> List[Dict[str, Any]]:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''
                SELECT id FROM agent_cron_jobs
                WHERE paused = 0
                  AND next_run_at IS NOT NULL
                  AND next_run_at <= ?
                  AND (status != 'running' OR locked_at IS NULL OR locked_at <= ?)
                ORDER BY next_run_at ASC
                ''',
                (now_iso, lease_cutoff_iso),
            )
            job_ids = [row[0] for row in cursor.fetchall() if row[0] not in exclude_ids]
            if not job_ids:
                return []
            placeholders = ",".join("?" for _ in job_ids)
            cursor.execute(
                f'''UPDATE agent_cron_jobs
                    SET status='running', locked_at=?, locked_by=?, last_started_at=?
                    WHERE id IN ({placeholders})''',
                (now_iso, worker_id, now_iso, *job_ids),
            )
            cursor.execute(f"SELECT * FROM agent_cron_jobs WHERE id IN ({placeholders})", job_ids)
            rows = [dict(r) for r in cursor.fetchall()]
        order = {jid: i for i, jid in enumerate(job_ids)}
        rows.sort(key=lambda r: order.get(r["id"], 0))
        return rows

    def _claim_job_by_id_sync(
        self, db, job_id: str, scope: str, now_iso: str, lease_cutoff_iso: str, worker_id: str
    ) -> Dict[str, Any] | None:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''UPDATE agent_cron_jobs
                   SET status='running', locked_at=?, locked_by=?, last_started_at=?
                   WHERE id = ? AND scope = ?
                     AND (status != 'running' OR locked_at IS NULL OR locked_at <= ?)''',
                (now_iso, worker_id, now_iso, job_id, scope, lease_cutoff_iso),
            )
            if cursor.rowcount == 0:
                return None
            cursor.execute("SELECT * FROM agent_cron_jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    async def _run_job(self, bot, scope: str, job_id: str, *, manual: bool = False) -> None:
        now_iso, lease_cutoff_iso, worker_id = self._lease_params()
        if manual:
            job = await self.db_handle.run_sync(
                self._claim_job_by_id_sync, job_id, scope, now_iso, lease_cutoff_iso, worker_id
            )
        else:
            job = await self.db_handle.fetch_one(
                "SELECT * FROM agent_cron_jobs WHERE id = ? AND scope = ?", (job_id, scope)
            )
        if not job:
            return
        chat_id = int(job["chat_id"])
        session_id = None
        try:
            helper = getattr(self, "openai", None)
            if not helper or not hasattr(helper, "get_chat_response"):
                raise RuntimeError("OpenAI helper is not available for agent cron")
            if await helper.get_user_remaining_budget(int(job["user_id"])) <= 0:
                job["status"] = "skipped_budget"
                job["last_error"] = self._t("cron_budget_exhausted", "Skipped: owner's budget is exhausted.")
                job["last_finished_at"] = datetime.now().isoformat(timespec="microseconds")
                job["last_tokens"] = None
                if not manual:
                    self._advance_job(job)
                await self._finish_job(job)
                return
            # Сессию закрепляем до запуска: и инструменты, и доставка файлов видят одну и ту же
            session_id = await resolve_delivery_session_id(helper, chat_id)
            remember_session(chat_id, session_id)
            request_context = RequestContext(
                chat_id=int(job["chat_id"]),
                user_id=int(job["user_id"]),
                request_id=f"agent_cron_{job_id}",
                autonomous=True,
                background=True,
                session_id=session_id,
            )
            cron_query = (
                f"{str(job['prompt'])}\n\n"
                "[autonomous run note] If an environment, credential, missing-file, or silent tool "
                "failure blocks or degrades this job, record it via agent_tools.report_environment_issue "
                "if that tool is available."
            )
            response, total_tokens = await helper.get_chat_response(
                chat_id=int(job["chat_id"]),
                query=cron_query,
                request_id=f"agent_cron_{job_id}",
                user_id=int(job["user_id"]),
                request_context=request_context,
            )
            live = await self.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job_id,))
            if live is None:
                return
            job = live
            job["status"] = "active"
            job["last_finished_at"] = datetime.now().isoformat(timespec="microseconds")
            job["last_error"] = ""
            job["last_tokens"] = total_tokens
            if not manual:
                self._advance_job(job)
            await self._finish_job(job)
            await self._maybe_dispatch_autonomous_response_hook(helper, job, job_id, response, total_tokens, session_id)
            try:
                delivery_outcomes: List[bool] = []
                await send_agent_response(
                    bot,
                    chat_id=int(job["chat_id"]),
                    response=response,
                    reply_to_message_id=job.get("reply_to_message_id"),
                    message_thread_id=job.get("message_thread_id"),
                    title=self._t("cron_delivery_completed", "Cron job `{job_id}` completed.", job_id=job_id),
                    config=getattr(helper, "config", None),
                    db=getattr(helper, "db", None),
                    session_id=session_id,
                    user_id=job.get("user_id"),
                    storage_root=getattr(self, "storage_root", None),
                    delivery_outcomes=delivery_outcomes,
                )
                if delivery_outcomes and not all(delivery_outcomes):
                    status = "delivery_partial" if any(delivery_outcomes) else "delivery_failed"
                    await self.db_handle.execute(
                        "UPDATE agent_cron_jobs SET status = ?, last_error = ? WHERE id = ? AND status = 'active' AND last_finished_at = ?",
                        (status, "Artifact delivery failed", job_id, job["last_finished_at"]),
                    )
            except Exception as exc:
                logger.exception("Failed to deliver response for completed agent cron job %s", job_id)
                try:
                    await self.db_handle.execute(
                        "UPDATE agent_cron_jobs SET status = ?, last_error = ? WHERE id = ? AND status = 'active' AND last_finished_at = ?",
                        ("delivery_failed", str(exc), job_id, job["last_finished_at"]),
                    )
                except Exception:
                    logger.exception("Failed to save delivery status for agent cron job %s", job_id)
        except Exception as exc:
            logger.exception("Agent cron job %s failed", job_id)
            live = await self.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job_id,))
            if live is None:
                return
            job = live
            job["status"] = "failed"
            job["last_error"] = f"{type(exc).__name__}: {exc}"
            job["last_finished_at"] = datetime.now().isoformat(timespec="microseconds")
            if not manual:
                self._advance_job(job)
            await self._finish_job(job)
            try:
                await send_text_chunks(
                    bot,
                    chat_id=int(job["chat_id"]),
                    text=self._t("cron_run_failed", "Cron job `{job_id}` failed: {error}", job_id=job_id, error=self._error_reason(job)),
                    reply_to_message_id=job.get("reply_to_message_id"),
                    message_thread_id=job.get("message_thread_id"),
                    config=getattr(locals().get("helper"), "config", None),
                )
            except Exception:
                logger.exception("Failed to send failure notification for agent cron job %s", job_id)
        finally:
            forget_session(chat_id, session_id)

    async def _finish_job(self, job: Dict[str, Any]) -> None:
        await self.db_handle.execute(
            '''UPDATE agent_cron_jobs
               SET status = ?, last_finished_at = ?, last_error = ?, last_tokens = ?,
                   paused = ?, next_run_at = ?, locked_at = NULL, locked_by = NULL
               WHERE id = ?''',
            (
                job.get("status"), job.get("last_finished_at"), job.get("last_error"),
                job.get("last_tokens"), int(bool(job.get("paused"))), job.get("next_run_at"),
                job["id"],
            ),
        )

    @staticmethod
    def _autonomous_capture_enabled() -> bool:
        return os.environ.get("HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED", "false").strip().lower() == "true"

    async def _maybe_dispatch_autonomous_response_hook(
        self, helper, job: Dict[str, Any], job_id: str, response: Any, total_tokens: int, session_id: str | None = None,
    ) -> None:
        """Fire the standard on_assistant_response observer hook for this cron turn,
        marked autonomous=True. Cron calls helper.get_chat_response() directly and
        never goes through telegram_bot.py, which is the only place this hook is
        normally dispatched from — without this, memory-capture plugins never see
        cron turns at all. Off by default (HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED):
        turning it on is a behavior change an operator must opt into.
        A dispatch failure must not turn a successful cron run into a failed one,
        so it is caught and logged rather than left to propagate to the caller.
        """
        if not self._autonomous_capture_enabled():
            return
        if not isinstance(response, str) or not response:
            return
        plugin_manager = getattr(helper, "plugin_manager", None)
        if plugin_manager is None:
            return
        try:
            user_id = int(job["user_id"])
            await plugin_manager.dispatch_observe(
                "on_assistant_response",
                AssistantResponsePayload(
                    chat_id=int(job["chat_id"]),
                    user_id=user_id,
                    request_id=f"agent_cron_{job_id}",
                    text=response,
                    tokens=int(total_tokens or 0),
                    model=str(getattr(helper, "config", {}).get("model", "")),
                    ts=time.time(),
                    autonomous=True,
                    session_id=session_id,
                ),
                user_id=user_id,
            )
        except Exception:
            logger.exception("Agent cron autonomous response hook dispatch failed for job_id=%s", job_id)

    def _import_json_jobs_sync(self, db) -> None:
        with db.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM agent_cron_jobs").fetchone()[0]
        if count > 0:
            # Table already has data: either import already ran, or the
            # process crashed after the INSERT commit below but before the
            # rename. Finish the rename so the legacy file doesn't linger
            # forever, but never re-import (idempotent).
            if os.path.exists(self.jobs_file):
                os.replace(self.jobs_file, self.jobs_file + ".migrated")
            return
        if not os.path.exists(self.jobs_file):
            return
        try:
            with open(self.jobs_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            logger.exception("Failed to read agent_cron_jobs.json for import")
            return
        if not isinstance(data, dict):
            return
        rows = []
        for scope, jobs in data.items():
            if not isinstance(jobs, dict):
                continue
            for job_id, job in jobs.items():
                if not isinstance(job, dict):
                    continue
                status = job.get("status")
                rows.append((
                    job_id, scope, job.get("chat_id"), job.get("user_id"),
                    job.get("schedule", ""), job.get("prompt", ""),
                    job.get("schedule_type", "once"), job.get("next_run_at"),
                    job.get("interval_seconds"), job.get("hour"), job.get("minute"),
                    job.get("weekday"), "active" if status == "running" else (status or "active"),
                    int(bool(job.get("paused"))), job.get("reply_to_message_id"),
                    job.get("message_thread_id"), job.get("created_at") or datetime.now().isoformat(timespec="seconds"),
                    job.get("last_started_at"), job.get("last_finished_at"),
                    job.get("last_error"), job.get("last_tokens"), None, None,
                ))
        with db.get_connection() as conn:
            conn.executemany(
                '''INSERT OR IGNORE INTO agent_cron_jobs (
                    id, scope, chat_id, user_id, schedule, prompt, schedule_type, next_run_at,
                    interval_seconds, hour, minute, weekday, status, paused, reply_to_message_id,
                    message_thread_id, created_at, last_started_at, last_finished_at, last_error,
                    last_tokens, locked_at, locked_by
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                rows,
            )
        os.replace(self.jobs_file, self.jobs_file + ".migrated")

    async def _create_job(
        self,
        *,
        chat_id: int,
        user_id: int,
        schedule: str,
        prompt: str,
        parsed: Dict[str, Any],
        reply_to_message_id: int | None = None,
        message_thread_id: int | None = None,
        db: Any = None,
    ) -> Dict[str, Any]:
        scope = compute_scope_key(chat_id=chat_id, user_id=user_id)
        job_id = time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
        job = {
            "id": job_id,
            "scope": scope,
            "chat_id": chat_id,
            "user_id": user_id,
            "schedule": schedule,
            "prompt": prompt,
            "status": "active",
            "paused": False,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "reply_to_message_id": reply_to_message_id,
            "message_thread_id": message_thread_id,
            **parsed,
        }
        await (db or self.db_handle).execute(
            '''INSERT INTO agent_cron_jobs (
                id, scope, chat_id, user_id, schedule, prompt, schedule_type, next_run_at,
                interval_seconds, hour, minute, weekday, status, paused, reply_to_message_id,
                message_thread_id, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (
                job["id"], job["scope"], job["chat_id"], job["user_id"], job["schedule"], job["prompt"],
                job.get("schedule_type"), job.get("next_run_at"), job.get("interval_seconds"),
                job.get("hour"), job.get("minute"), job.get("weekday"), job["status"],
                int(job["paused"]), job.get("reply_to_message_id"), job.get("message_thread_id"),
                job["created_at"],
            ),
        )
        return job

    def _advance_job(self, job: Dict[str, Any]) -> None:
        now = datetime.now()
        kind = job.get("schedule_type")
        if kind == "once":
            job["paused"] = True
            job["next_run_at"] = None
            return
        if kind == "interval":
            seconds = int(job.get("interval_seconds") or 0)
            if seconds <= 0:
                logger.error("Agent cron job %s has invalid interval_seconds=%r; pausing", job.get("id"), seconds)
                job["paused"] = True
                job["next_run_at"] = None
                return
            next_run = self._parse_iso(job.get("next_run_at")) or now
            while next_run <= now:
                next_run += timedelta(seconds=seconds)
            job["next_run_at"] = next_run.isoformat(timespec="seconds")
            return
        if kind == "daily":
            hour, minute = int(job["hour"]), int(job["minute"])
            next_run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if next_run <= now:
                next_run += timedelta(days=1)
            job["next_run_at"] = next_run.isoformat(timespec="seconds")
            return
        if kind == "weekly":
            hour, minute, weekday = int(job["hour"]), int(job["minute"]), int(job["weekday"])
            days_ahead = (weekday - now.weekday()) % 7
            next_run = (now + timedelta(days=days_ahead)).replace(hour=hour, minute=minute, second=0, microsecond=0)
            if next_run <= now:
                next_run += timedelta(days=7)
            job["next_run_at"] = next_run.isoformat(timespec="seconds")

    async def contribute_prompt_fragment(self, slot: str, payload: Any) -> Any | None:
        if slot != "tasks_dashboard" or self.db_handle is None:
            return None
        scope_mode = getattr(payload, "scope", "user")
        if scope_mode == "all":
            jobs = await self.db_handle.fetch_all(
                '''SELECT * FROM agent_cron_jobs
                   ORDER BY CASE WHEN paused = 0 AND next_run_at IS NOT NULL THEN 0 ELSE 1 END ASC,
                            created_at DESC
                   LIMIT 25''',
                (),
            )
        else:
            jobs = await self._list_jobs(int(payload.chat_id), int(payload.user_id), limit=-1)

        language = getattr(payload, "bot_language", None) or self.get_bot_language()
        pause_label = localized_text("cron_ui_btn_pause", language)
        resume_label = localized_text("cron_ui_btn_resume", language)
        run_label = localized_text("cron_ui_btn_run", language)
        delete_label = localized_text("cron_ui_btn_delete", language)

        items: List[DashboardTaskItem] = []
        for job in jobs:
            job_id = str(job["id"])
            is_paused = bool(job.get("paused"))
            status = self._status_key(job)
            schedule = str(job.get("schedule") or "").strip()
            next_run = self._format_next_run(job.get("next_run_at"), language) if job.get("next_run_at") else ""
            meta = f"{schedule} · {localized_text('cron_next', language)} {next_run}" if (schedule and next_run) else (schedule or next_run)
            toggle_action = () if self._is_completed_once(job) else ((
                (resume_label, f"cron_ui:resume:{job_id}")
                if is_paused
                else (pause_label, f"cron_ui:pause:{job_id}")
            ),)
            items.append(
                DashboardTaskItem(
                    source="agent_cron",
                    category="cron",
                    item_id=job_id,
                    title=str(job.get("prompt") or "").replace("\n", " ").strip(),
                    status=status,
                    schedule_or_meta=meta,
                    actions=toggle_action + (
                        (run_label, f"cron_ui:run:{job_id}"),
                        (delete_label, f"cron_ui:delete:{job_id}"),
                    ),
                )
            )
        return items

    async def _list_jobs(self, chat_id: int, user_id: int, *, limit: int = -1) -> List[Dict[str, Any]]:
        if self.db_handle is None:
            return []
        scope = compute_scope_key(chat_id=chat_id, user_id=user_id)
        return await self.db_handle.fetch_all(
            '''SELECT * FROM agent_cron_jobs
               WHERE scope = ? AND user_id = ?
               ORDER BY CASE WHEN paused = 0 AND next_run_at IS NOT NULL THEN 0 ELSE 1 END ASC,
                        created_at DESC, id DESC
               LIMIT ?''',
            (scope, user_id, limit),
        )

    async def _format_jobs(self, chat_id: int, user_id: int, *, page: int = 0, jobs=None) -> str:
        if jobs is None:
            jobs = await self._list_jobs(chat_id, user_id)
        page = min(max(0, page), max(0, (len(jobs) - 1) // 10))
        if not jobs:
            return self._usage()
        lines = [self._t("cron_ui_title", "Agent cron jobs:")]
        for idx, job in enumerate(jobs[page * 10:page * 10 + 10], start=page * 10 + 1):
            prompt = str(job.get("prompt") or "").replace("\n", " ")
            if len(prompt) > 70:
                prompt = prompt[:67] + "..."
            is_paused = bool(job.get("paused"))
            icon = "⏸️" if is_paused else "▶️"
            state = self._status_text(job, self.get_bot_language())
            lines.append(f"{idx}. {icon} `{job['id']}` {state}; {self._t('cron_next', 'next')}: {self._format_next_run(job.get('next_run_at'), self.get_bot_language())}; {prompt}")
            status = str(job.get("status") or "")
            if status in {"failed", "delivery_failed", "delivery_partial", "skipped_budget"}:
                reason = self._error_reason(job)
                when = self._format_next_run(job.get("last_finished_at"), self.get_bot_language())
                lines.append(f"   {self._t('cron_ui_error_time', 'Error time')}: {when}; {reason}")
        return "\n".join(lines)

    def _error_reason(self, job: Dict[str, Any]) -> str:
        status = str(job.get("status") or "")
        error = str(job.get("last_error") or "").lower()
        if status == "skipped_budget":
            return self._t("cron_ui_error_budget", "Budget exhausted")
        if status in {"delivery_failed", "delivery_partial"}:
            return self._t("cron_ui_error_delivery", "Could not deliver the reply")
        if "timeout" in error or "timed out" in error:
            return self._t("cron_ui_error_timeout", "Request timed out")
        if any(value in error for value in ("connection", "unavailable", "503", "502", "504")):
            return self._t("cron_ui_error_unavailable", "Service unavailable")
        return self._t("cron_ui_error_generic", "Task failed")

    def _status_text(self, job: Dict[str, Any], language: str) -> str:
        status = self._status_key(job)
        if status == "sending":
            return localized_text("tasks_status_sending", language)
        return localized_text("cron_ui_delivery_failed" if status == "delivery_failed" else f"cron_status_{status}", language)

    def _status_key(self, job: Dict[str, Any]) -> str:
        status = str(job.get("status") or "active")
        task = self._running_tasks.get(str(job.get("id") or ""))
        if status == "active" and task is not None and not task.done():
            return "sending"
        if status not in {"delivery_failed", "delivery_partial", "failed", "running", "skipped_budget"}:
            if job.get("paused"):
                status = "completed" if job.get("schedule_type") == "once" and job.get("last_finished_at") and not job.get("next_run_at") else "paused"
            else:
                status = "active"
        return status

    @staticmethod
    def _is_completed_once(job: Dict[str, Any]) -> bool:
        return job.get("schedule_type") == "once" and not job.get("next_run_at") and bool(job.get("paused"))

    def _format_next_run(self, value: Any, language: str) -> str:
        when = self._parse_iso(value)
        if when is None:
            return "-"
        now = datetime.now(when.tzinfo)
        days = (when.date() - now.date()).days
        if days == 0:
            date = localized_text("cron_today", language)
        elif days == 1:
            date = localized_text("cron_tomorrow", language)
        else:
            date = when.strftime("%d.%m.%Y")
        return f"{date} {when:%H:%M}"

    def _format_created(self, job: Dict[str, Any]) -> str:
        return self._t("cron_created", "Cron job `{job_id}` scheduled.\nNext run: `{next_run}`\nUse `/cron pause {job_id}`, `/cron resume {job_id}`, `/cron run {job_id}`, or `/cron remove {job_id}`.", job_id=job['id'], next_run=self._format_next_run(job.get('next_run_at'), self.get_bot_language()))

    def _usage(self) -> str:
        return self._t("cron_usage", (
            "Usage:\n"
            "`/cron add in 10 minutes | summarize this chat`\n"
            "`/cron add daily at 09:00 | send me a morning brief`\n"
            "`/cron add every 2 hours | check the project status`\n"
            "`/cron list`\n"
            "`/cron pause <job_id>` / `/cron resume <job_id>` / `/cron run <job_id>` / `/cron remove <job_id>`"
        ))

    def _parse_schedule(self, schedule: str) -> Dict[str, Any] | None:
        text = str(schedule or "").strip().lower()
        now = datetime.now()
        exact = self._parse_exact_datetime(text)
        if exact:
            return {"schedule_type": "once", "next_run_at": exact.isoformat(timespec="seconds")}

        match = re.fullmatch(r"(?:in|через)\s+(\d+)\s+([a-zа-я]+)", text)
        if match:
            seconds = self._unit_seconds(match.group(2))
            if seconds:
                next_run = now + timedelta(seconds=int(match.group(1)) * seconds)
                return {"schedule_type": "once", "next_run_at": next_run.isoformat(timespec="seconds")}

        match = re.fullmatch(r"(?:every|каждые|каждый|каждую)\s+(\d+)\s+([a-zа-я]+)", text)
        if match:
            seconds = self._unit_seconds(match.group(2))
            if seconds:
                interval_seconds = int(match.group(1)) * seconds
                if interval_seconds <= 0:
                    return None
                next_run = now + timedelta(seconds=interval_seconds)
                return {
                    "schedule_type": "interval",
                    "interval_seconds": interval_seconds,
                    "next_run_at": next_run.isoformat(timespec="seconds"),
                }

        match = re.fullmatch(r"(?:daily|every day|ежедневно|каждый день)(?:\s+(?:at|в))?\s+(\d{1,2})(?::(\d{2}))?", text)
        if match:
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            return self._daily_schedule(hour, minute, now)

        match = re.fullmatch(r"(?:tomorrow|завтра)(?:\s+(?:at|в))?\s+(\d{1,2})(?::(\d{2}))?", text)
        if match:
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                return None
            next_run = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
            return {"schedule_type": "once", "next_run_at": next_run.isoformat(timespec="seconds")}

        match = re.fullmatch(r"(?:weekly|еженедельно)\s+([a-zа-я]+)(?:\s+(?:at|в))?\s+(\d{1,2})(?::(\d{2}))?", text)
        if match:
            weekday = WEEKDAYS.get(match.group(1))
            if weekday is not None:
                return self._weekly_schedule(weekday, int(match.group(2)), int(match.group(3) or 0), now)
        return None

    def _parse_creation_schedule(self, schedule: str) -> Dict[str, Any] | None:
        parsed = self._parse_schedule(schedule)
        if parsed and parsed.get("schedule_type") == "once":
            next_run = self._parse_iso(parsed.get("next_run_at"))
            if next_run and next_run <= datetime.now():
                return None
        return parsed

    def _schedule_error(self, schedule: str) -> str:
        parsed = self._parse_schedule(schedule)
        if parsed and parsed.get("schedule_type") == "once":
            return self._t("cron_time_past", "Choose a future time for the job.")
        return self._usage()

    @staticmethod
    def _unit_seconds(unit: str) -> int | None:
        unit = unit.lower()
        if unit in {"min", "mins", "minute", "minutes", "мин", "минута", "минуту", "минуты", "минут"}:
            return 60
        if unit in {"hour", "hours", "час", "часа", "часов"}:
            return 3600
        if unit in {"day", "days", "день", "дня", "дней", "ден"}:
            return 86400
        return None

    @staticmethod
    def _parse_exact_datetime(text: str) -> datetime | None:
        if not re.fullmatch(r"(?:\d{4}-\d{2}-\d{2}[ t]|\d{2}\.\d{2}\.\d{4} )\d{1,2}:\d{2}", text):
            return None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%d.%m.%Y %H:%M"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _parse_iso(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(str(value))
        except ValueError:
            return None

    @staticmethod
    def _daily_schedule(hour: int, minute: int, now: datetime) -> Dict[str, Any] | None:
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        next_run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        return {
            "schedule_type": "daily",
            "hour": hour,
            "minute": minute,
            "next_run_at": next_run.isoformat(timespec="seconds"),
        }

    @staticmethod
    def _weekly_schedule(weekday: int, hour: int, minute: int, now: datetime) -> Dict[str, Any] | None:
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        days_ahead = (weekday - now.weekday()) % 7
        next_run = (now + timedelta(days=days_ahead)).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=7)
        return {
            "schedule_type": "weekly",
            "weekday": weekday,
            "hour": hour,
            "minute": minute,
            "next_run_at": next_run.isoformat(timespec="seconds"),
        }
