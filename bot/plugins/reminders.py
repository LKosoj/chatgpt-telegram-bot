import json
import logging
import os
import re
import uuid
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List
from .plugin import Plugin
from .background import BackgroundTask
from .hooks import DashboardTaskItem
import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.error import TelegramError, TimedOut
from telegram.ext import ContextTypes

# Lease window for a claimed-but-not-yet-delivered reminder. Short on purpose:
# sending is a single Telegram HTTP call, not an agent turn, so it only needs
# enough headroom over the 60s check tick (reminders.py `check`) to survive a
# slow send without another worker racing to reclaim the same row.
REMINDER_LEASE_SECONDS = 120


class RemindersPlugin(Plugin):
    """
    Плагин для управления напоминаниями и интеграциями
    """
    _MAX_SEND_ATTEMPTS = 3

    def __init__(self):
        self.reminders_file = os.path.join(os.path.dirname(__file__), "reminders.json")
        self.db_handle = None

    def get_source_name(self) -> str:
        return "Reminders"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "set_reminder",
            "description": (
                "Schedule a delayed Telegram notification for the current user at an absolute date/time. "
                "Call when the user asks to be reminded about something later — resolve any relative "
                "phrasing ('tomorrow', 'in 2 hours') into the absolute YYYY-MM-DD HH:MM 'time' value "
                "yourself before calling. For repeating reminders set repeat_frequency and optionally "
                "repeat_count (total sends including the first) and/or repeat_until (inclusive local date)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Target reminder date/time in 'YYYY-MM-DD HH:MM' 24-hour local format."
                    },
                    "message": {
                        "type": "string",
                        "description": "Text shown to the user when the reminder fires."
                    },
                    "current_time": {
                        "type": "string",
                        "description": (
                            "Caller's best estimate of the current local date/time as 'YYYY-MM-DD HH:MM', "
                            "used as the reference point for resolving relative phrasings into 'time'."
                        )
                    },
                    "integration": {
                        "type": "string",
                        "description": "Delivery channel for the reminder; only 'telegram' is supported.",
                        "enum": ["telegram",]
                    },
                    "repeat_frequency": {
                        "type": "string",
                        "enum": ["none", "daily", "weekly", "monthly"],
                        "description": "Default none (one-time). Monthly keeps the original day, using the last day in shorter months."
                    },
                    "repeat_count": {
                        "type": "integer", "minimum": 1,
                        "description": "Optional total number of sends, including the first; requires a repeat frequency."
                    },
                    "repeat_until": {
                        "type": "string",
                        "description": "Optional inclusive end date YYYY-MM-DD in the same local time as time; requires a repeat frequency. Both limits stop at whichever comes first."
                    },
                },
                "required": ["time", "message", "integration","current_time"]
            }
        },
        {
            "name": "list_reminders",
            "description": (
                "List the active (not yet fired) reminders for the current Telegram user with their ids "
                "and scheduled times. Call when the user asks what is on their reminder list or to look "
                "up an id before deleting one."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "current_time": {
                        "type": "string",
                        "description": (
                            "Caller's best estimate of the current local date/time as 'YYYY-MM-DD HH:MM'; "
                            "used only for formatting relative due times in the response."
                        )
                    }
                },
            }
        },
        {
            "name": "delete_reminder",
            "description": (
                "Remove one scheduled reminder belonging to the current Telegram user by its id. Call "
                "when the user explicitly asks to cancel a reminder — use list_reminders first if the "
                "id is not already known."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reminder_id": {
                        "type": "string",
                        "description": "Reminder id as returned by list_reminders."
                    }
                },
                "required": ["reminder_id"]
            }
        }]

    def get_commands(self) -> List[Dict]:
        """Возвращает список команд, которые поддерживает плагин"""
        return [
            {
                "command": "set_reminder",
                "description": self.t("reminders_command_set_description"),
                "handler": self.handle_set_reminder_command,
                "handler_kwargs": {},
                "args": self.t("reminders_args_set"),
                "plugin_name": "reminders",
                "add_to_menu": True,
            },
            {
                "command": "list_reminders",
                "description": self.t("reminders_command_list_description"),
                "handler": self.handle_prompt_constructor,
                "handler_kwargs": {},
                "plugin_name": "reminders",
                "add_to_menu": True,
            },
            {
                "command": "delete_reminder",
                "description": self.t("reminders_command_delete_description"),
                "args": self.t("reminders_args_delete"),
                "handler": self.handle_delete_reminder_command,
                "handler_kwargs": {},
                "plugin_name": "reminders",
                "add_to_menu": True,
            },
            {
                # Обработчик для всех callback_query плагина
                "callback_query_handler": self.handle_reminder_callback,
                "callback_pattern": "^reminder:",
                "plugin_name": "reminders",
                "handler_kwargs": {}
            },
            {
                "callback_query_handler": self.handle_rem_ui_callback,
                "callback_pattern": "^rem_ui:",
                "plugin_name": "reminders",
                "handler_kwargs": {}
            }
        ]

    @staticmethod
    def _extract_command_args(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
        args = getattr(context, "args", None) if context is not None else None
        if args:
            return " ".join(str(part) for part in args).strip()
        message = update.effective_message
        text = (getattr(message, "text", None) or "").strip()
        if text.startswith("/"):
            _, _, rest = text.partition(" ")
            return rest.strip()
        return text

    async def handle_set_reminder_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return
        raw_args = self._extract_command_args(update, context)
        match = re.match(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+(.+)$", raw_args, re.DOTALL)
        if not match:
            await message.reply_text(self.t("reminders_usage_set"), parse_mode="Markdown")
            return

        time_str = re.sub(r"\s+", " ", match.group(1).strip())
        reminder_text = match.group(2).strip()
        chat_id = update.effective_chat.id if update.effective_chat is not None else message.chat_id
        user_id = update.effective_user.id if update.effective_user is not None else chat_id

        result = await self.execute(
            "set_reminder",
            helper=getattr(self, "openai", None),
            user_id=str(user_id),
            chat_id=str(chat_id),
            time=time_str,
            message=reminder_text,
            integration="telegram",
            current_time=datetime.now().strftime("%Y-%m-%d %H:%M"),
            message_id=getattr(message, "message_id", None),
        )
        if "error" in result:
            await message.reply_text(result["error"])
            return
        value = result.get("direct_result", {}).get("value") or str(result)
        await message.reply_text(value)

    async def handle_delete_reminder_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return
        reminder_id = self._extract_command_args(update, context)
        if not reminder_id:
            await message.reply_text(self.t("reminders_usage_delete"), parse_mode="Markdown")
            return

        chat_id = update.effective_chat.id if update.effective_chat is not None else message.chat_id
        user_id = update.effective_user.id if update.effective_user is not None else chat_id

        result = await self.execute(
            "delete_reminder",
            helper=getattr(self, "openai", None),
            user_id=str(user_id),
            chat_id=str(chat_id),
            reminder_id=reminder_id,
        )
        if "error" in result:
            await message.reply_text(result["error"])
            return
        value = result.get("direct_result", {}).get("value") or str(result)
        await message.reply_text(value)

    def _build_reminders_keyboard(self, reminders: list) -> InlineKeyboardMarkup:
        """Строит клавиатуру списка напоминаний: ряд просмотр/удаление на каждое + кнопка закрытия"""
        keyboard = []

        for r in reminders:
            reminder_time = datetime.fromisoformat(r['time'])
            formatted_time = reminder_time.strftime('%d.%m.%Y %H:%M')

            # Создаем ряд из двух кнопок для каждого напоминания
            keyboard.append([
                InlineKeyboardButton(
                    text=self.t(
                        "reminders_button_label",
                        time=formatted_time,
                        message=r['message']
                    ) + self._repeat_summary(r),
                    callback_data=f"reminder:view:{r['id']}"
                ),
                InlineKeyboardButton(
                    text=self.t("reminders_delete_button"),
                    callback_data=f"reminder:delete:{r['id']}"
                )
            ])

        # Добавляем кнопку закрытия
        keyboard.append([
            InlineKeyboardButton(self.t("reminders_close_menu"), callback_data="reminder:close_menu:")
        ])

        return InlineKeyboardMarkup(keyboard)

    async def _list_for_chat(self, user_id, chat_id):
        query = "SELECT * FROM reminders WHERE owner_id = ? AND status != 'sent'"
        args = (str(user_id),)
        if str(chat_id).startswith("-"):
            query += " AND target_chat_id = ?"
            args += (str(chat_id),)
        query += " ORDER BY created_at ASC, id ASC"
        return await self.db_handle.fetch_all(query, args)

    async def _delete_for_chat(self, owner_id, chat_id, reminder_id) -> bool:
        row = await self.db_handle.fetch_one(
            "DELETE FROM reminders WHERE owner_id = ? AND id = ? "
            "AND status != 'sending' "
            "AND (? NOT LIKE '-%' OR target_chat_id = ?) RETURNING id",
            (owner_id, reminder_id, str(chat_id), str(chat_id)),
        )
        return row is not None

    async def _delete_error(self, owner_id, chat_id, reminder_id) -> str:
        row = await self.db_handle.fetch_one(
            "SELECT id FROM reminders WHERE owner_id = ? AND id = ? AND status = 'sending' "
            "AND (? NOT LIKE '-%' OR target_chat_id = ?)",
            (owner_id, reminder_id, str(chat_id), str(chat_id)),
        )
        return self.t("reminders_sending_retry") if row else self.t("reminders_not_found")

    async def handle_prompt_constructor(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик для конструктора промптов"""
        message = update.message
        if message is None:
            return
        assert update.effective_user is not None
        user_id = str(update.effective_user.id)
        rows = await self._list_for_chat(user_id, update.effective_chat.id)

        if not rows:
            await message.reply_text(
                self.t("reminders_none"),
                parse_mode='Markdown'
            )
            return

        # Создаем разметку с кнопками
        reply_markup = self._build_reminders_keyboard(rows)

        await message.reply_text(
            self.t("reminders_title"),
            reply_markup=reply_markup,
            parse_mode='Markdown'
        )

    def initialize(self, openai=None, bot=None, storage_root: str | None = None,
                    db=None, plugin_config=None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        self.db_handle = db
        if storage_root:
            self.reminders_file = os.path.join(storage_root, "reminders.json")
        if self.db_handle is not None:
            self.db_handle.run_sync_blocking(self._ensure_repeat_columns_sync)
            self.db_handle.run_sync_blocking(self._import_json_reminders_sync)

    def register_schema(self) -> List[str]:
        return [
            '''
            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                target_chat_id TEXT NOT NULL,
                time TEXT NOT NULL,
                fire_at_utc TEXT,
                message TEXT NOT NULL,
                integration TEXT NOT NULL,
                reply_to_message_id INTEGER,
                send_attempts INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                locked_at TEXT,
                locked_by TEXT,
                repeat_frequency TEXT,
                repeat_remaining INTEGER,
                repeat_until TEXT,
                repeat_day INTEGER,
                created_at TEXT NOT NULL
            )
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_reminders_owner ON reminders(owner_id)
            ''',
            '''
            CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(status, fire_at_utc, time)
            ''',
        ]

    def _ensure_repeat_columns_sync(self, db) -> None:
        with db.get_connection() as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(reminders)")}
            for name, column_type in (
                ("repeat_frequency", "TEXT"), ("repeat_remaining", "INTEGER"),
                ("repeat_until", "TEXT"), ("repeat_day", "INTEGER"),
            ):
                if name not in columns:
                    conn.execute(f"ALTER TABLE reminders ADD COLUMN {name} {column_type}")

    def _import_json_reminders_sync(self, db) -> None:
        with db.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0]
        if count > 0:
            # Table already has data: either import already ran, or the
            # process crashed after the INSERT commit below but before the
            # rename. Finish the rename so the legacy file doesn't linger
            # forever, but never re-import (idempotent).
            if os.path.exists(self.reminders_file):
                os.replace(self.reminders_file, self.reminders_file + ".migrated")
            return
        if not os.path.exists(self.reminders_file):
            return
        try:
            with open(self.reminders_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            logging.exception("Failed to read reminders.json for import")
            return
        if not isinstance(data, dict):
            return
        rows = []
        for owner_id, user_reminders in data.items():
            if not isinstance(user_reminders, dict):
                continue
            for reminder_id, reminder in user_reminders.items():
                if not isinstance(reminder, dict):
                    continue
                fire_at_utc = reminder.get("fire_at_utc")
                if fire_at_utc is not None:
                    try:
                        datetime.fromisoformat(str(fire_at_utc))
                    except ValueError:
                        # Corrupt fire_at_utc would otherwise sort unpredictably against
                        # the UTC claim cutoff (plain string comparison, see
                        # _claim_due_reminders_sync) — drop it so the row falls back to
                        # the legacy naive-'time' comparison instead.
                        fire_at_utc = None
                reminder_time = reminder.get("time")
                if fire_at_utc is None:
                    # No usable fire_at_utc: due-detection for this row falls back
                    # entirely to the legacy naive 'time' column (lexicographic compare
                    # in _claim_due_reminders_sync). HEAD's check_reminders caught
                    # ValueError/KeyError on a missing/invalid 'time' and skipped the
                    # record forever (logged, never sent) instead of firing it — mirror
                    # that here by not importing it, rather than inserting an empty
                    # string that would sort as immediately due.
                    try:
                        datetime.fromisoformat(str(reminder_time))
                    except ValueError:
                        logging.warning(
                            "Reminders: skipping legacy import of reminder %s for owner %s: missing/invalid time",
                            reminder_id, owner_id,
                        )
                        continue
                rows.append((
                    reminder_id, owner_id,
                    str(reminder.get("target_chat_id") or reminder.get("user_id") or owner_id),
                    reminder_time or "", fire_at_utc,
                    reminder.get("message", ""), reminder.get("integration", "telegram"),
                    reminder.get("reply_to_message_id"),
                    int(reminder.get("send_attempts") or 0), "pending",
                    reminder.get("created_at") or datetime.now().isoformat(timespec="seconds"),
                ))
        with db.get_connection() as conn:
            conn.executemany(
                '''INSERT OR IGNORE INTO reminders (
                    id, owner_id, target_chat_id, time, fire_at_utc, message, integration,
                    reply_to_message_id, send_attempts, status, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                rows,
            )
        os.replace(self.reminders_file, self.reminders_file + ".migrated")

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="check",
                interval_seconds=60.0,
                coroutine_factory=self._check_reminders_tick,
            )
        ]

    async def _check_reminders_tick(self, *, application) -> None:
        await self.check_reminders(application.bot)

    def _repeat_summary(self, reminder: Dict) -> str:
        frequency = reminder.get("repeat_frequency")
        if not frequency:
            return ""
        parts = [self.t(f"reminders_repeat_{frequency}")]
        if reminder.get("repeat_remaining") is not None:
            parts.append(self.t("reminders_repeat_remaining", count=reminder["repeat_remaining"]))
        if reminder.get("repeat_until"):
            parts.append(self.t("reminders_repeat_until", date=reminder["repeat_until"]))
        return " · " + " · ".join(parts)

    def _reminder_local_now(self, reminder: Dict) -> datetime:
        if reminder.get("fire_at_utc"):
            offset = datetime.fromisoformat(reminder["time"]) - datetime.fromisoformat(reminder["fire_at_utc"])
            return datetime.now(timezone.utc).replace(tzinfo=None) + offset
        return datetime.now()

    def _next_repeat_time(self, reminder: Dict) -> datetime | None:
        if reminder.get("repeat_remaining") is not None and reminder["repeat_remaining"] <= 1:
            return None
        next_time = datetime.fromisoformat(reminder["time"])
        anchor_day = reminder.get("repeat_day") or next_time.day
        now = self._reminder_local_now(reminder)
        while True:
            frequency = reminder["repeat_frequency"]
            if frequency == "monthly":
                year, month_index = divmod(next_time.year * 12 + next_time.month, 12)
                month = month_index + 1
                day = min(anchor_day, monthrange(year, month)[1])
                next_time = next_time.replace(year=year, month=month, day=day)
            else:
                next_time += timedelta(days=1 if frequency == "daily" else 7)
            if reminder.get("repeat_until") and next_time.date().isoformat() > reminder["repeat_until"]:
                return None
            if next_time > now:
                return next_time

    async def _finish_sent_reminder(self, reminder: Dict) -> None:
        next_time = self._next_repeat_time(reminder) if reminder.get("repeat_frequency") else None
        if next_time is None:
            await self.db_handle.execute(
                "DELETE FROM reminders WHERE id = ? AND status = 'sent'", (reminder["id"],)
            )
            return
        fire_at_utc = None
        if reminder.get("fire_at_utc"):
            delta = next_time - datetime.fromisoformat(reminder["time"])
            fire_at_utc = (datetime.fromisoformat(reminder["fire_at_utc"]) + delta).isoformat()
        remaining = reminder.get("repeat_remaining")
        await self.db_handle.execute(
            '''UPDATE reminders SET time = ?, fire_at_utc = ?, repeat_remaining = ?,
               status = 'pending', send_attempts = 0, locked_at = NULL, locked_by = NULL
               WHERE id = ? AND status = 'sent' AND time = ?''',
            (next_time.isoformat(), fire_at_utc, remaining - 1 if remaining is not None else None,
             reminder["id"], reminder["time"]),
        )

    def _claim_due_reminders_sync(
        self, db, now_local_iso: str, now_utc_iso: str, lease_cutoff_iso: str, worker_id: str
    ) -> List[Dict[str, Any]]:
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                '''
                SELECT id FROM reminders
                WHERE status != 'sent'
                  AND (status NOT IN ('processing', 'sending') OR locked_at IS NULL OR locked_at <= ?)
                  AND (
                        (fire_at_utc IS NOT NULL AND fire_at_utc <= ?)
                     OR (fire_at_utc IS NULL AND time <= ?)
                  )
                ''',
                (lease_cutoff_iso, now_utc_iso, now_local_iso),
            )
            ids = [r[0] for r in cursor.fetchall()]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            cursor.execute(
                f"UPDATE reminders SET status='processing', locked_at=?, locked_by=? WHERE id IN ({placeholders})",
                (now_local_iso, worker_id, *ids),
            )
            cursor.execute(f"SELECT * FROM reminders WHERE id IN ({placeholders})", ids)
            return [dict(r) for r in cursor.fetchall()]

    async def check_reminders(self, helper: Any) -> None:
        """
        Проверка и отправка напоминаний
        """
        if self.db_handle is None:
            return

        # Finish persisted successful sends before claiming anything due;
        # a failed delete/reschedule must never cause another send.
        sent_rows = await self.db_handle.fetch_all("SELECT * FROM reminders WHERE status = 'sent'")
        for row in sent_rows:
            try:
                await self._finish_sent_reminder(row)
            except Exception:
                logging.exception(
                    "Reminders: cleanup failed for reminder %s marked as sent", row["id"],
                )

        now_local_iso = datetime.now().isoformat(timespec="seconds")
        # No timespec="seconds" here: fire_at_utc is stored with full microsecond
        # precision (reminders.py set_reminder), and truncating this comparison
        # value to seconds could delay firing by up to ~1s at a second boundary.
        now_utc_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        lease_cutoff_iso = (datetime.now() - timedelta(seconds=REMINDER_LEASE_SECONDS)).isoformat(timespec="seconds")
        worker_id = str(os.getpid())

        reminders = await self.db_handle.run_sync(
            self._claim_due_reminders_sync, now_local_iso, now_utc_iso, lease_cutoff_iso, worker_id,
        )

        for reminder in reminders:
            reminder_id = reminder["id"]
            reminder = await self.db_handle.fetch_one(
                "UPDATE reminders SET status = 'sending' WHERE id = ? AND status = 'processing' AND locked_at = ? AND locked_by = ? RETURNING *",
                (reminder_id, now_local_iso, worker_id),
            )
            if reminder is None:
                continue
            if reminder.get("repeat_until") and self._reminder_local_now(reminder).date().isoformat() > reminder["repeat_until"]:
                await self.db_handle.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
                continue
            try:
                reminder_for_send = dict(reminder)
                reminder_for_send["user_id"] = reminder["owner_id"]
                try:
                    await self.send_reminder(reminder_for_send, helper)
                except TimedOut as exc:
                    # Запрос ушёл, не дождались только ответа: сообщение почти наверняка
                    # доставлено, и повтор прислал бы его ещё раз
                    if not isinstance(exc.__cause__, httpx.ReadTimeout):
                        raise
                    logging.warning(
                        "Reminders: no reply from Telegram for reminder %s, treating it as delivered", reminder_id,
                    )
            except Exception as exc:
                attempts = int(reminder.get("send_attempts") or 0) + 1
                if attempts >= self._MAX_SEND_ATTEMPTS:
                    remaining = reminder.get("repeat_remaining")
                    new_remaining = remaining - 1 if remaining is not None else None
                    next_time = (
                        self._next_repeat_time(reminder)
                        if reminder.get("repeat_frequency")
                        and (new_remaining is None or new_remaining > 0)
                        else None
                    )
                    if next_time is not None:
                        fire_at_utc = None
                        if reminder.get("fire_at_utc"):
                            delta = next_time - datetime.fromisoformat(reminder["time"])
                            fire_at_utc = (datetime.fromisoformat(reminder["fire_at_utc"]) + delta).isoformat()
                        logging.error(
                            "Reminders: giving up on occurrence of repeating reminder %s after %d attempts; rescheduling to %s: %s",
                            reminder_id, attempts, next_time.isoformat(), exc,
                        )
                        await self.db_handle.execute(
                            '''UPDATE reminders
                               SET time = ?, fire_at_utc = ?, repeat_remaining = ?,
                                   status = 'pending', send_attempts = 0, locked_at = NULL, locked_by = NULL
                               WHERE id = ?''',
                            (next_time.isoformat(), fire_at_utc, new_remaining, reminder_id),
                        )
                    else:
                        logging.error(
                            "Reminders: giving up on reminder %s for user %s after %d attempts: %s",
                            reminder_id, reminder.get("owner_id"), attempts, exc,
                        )
                        await self.db_handle.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
                else:
                    logging.warning(
                        "Reminders: send failed for reminder %s (attempt %d/%d): %s",
                        reminder_id, attempts, self._MAX_SEND_ATTEMPTS, exc,
                    )
                    await self.db_handle.execute(
                        '''UPDATE reminders
                           SET send_attempts = ?, status = 'pending', locked_at = NULL, locked_by = NULL
                           WHERE id = ?''',
                        (attempts, reminder_id),
                    )
                continue

            # Persist success before attempting deletion or rescheduling.
            try:
                await self.db_handle.execute("UPDATE reminders SET status = 'sent' WHERE id = ?", (reminder_id,))
                await self._finish_sent_reminder(reminder)
            except Exception:
                logging.exception(
                    "Reminders: failed to persist/finish successful send for reminder %s", reminder_id,
                )

    async def send_reminder(self, reminder: Dict, helper) -> None:
        """
        Отправка напоминания через выбранную интеграцию
        """
        if reminder["integration"] == "telegram":
            # target_chat_id — куда слать (группа или личка);
            # fallback на user_id для старых записей без target_chat_id
            chat_id = reminder.get("target_chat_id") or reminder.get("user_id")
            await helper.send_message(
                chat_id=chat_id,
                text=self.t("reminders_notification", message=reminder['message']),
                reply_to_message_id=reminder.get("reply_to_message_id")
            )
        # Здесь можно добавить другие интеграции (email, slack)

    def _get_reply_to_message_id(self, kwargs):
        request_context = kwargs.get("request_context")
        if request_context is not None:
            return request_context.message_id
        return kwargs.get("message_id")

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        """
        Выполнение функций плагина
        """
        # owner_id — кто создал (from_user.id), используется как ключ верхнего уровня.
        # В группах chat_id != user_id; берём user_id если он есть, иначе chat_id.
        raw_user_id = kwargs.get('user_id')
        raw_chat_id = kwargs.get('chat_id')
        if raw_user_id is not None and str(raw_user_id).strip() != "":
            owner_id = str(raw_user_id).strip()
        elif raw_chat_id is not None and str(raw_chat_id).strip() != "":
            owner_id = str(raw_chat_id).strip()
        else:
            return {"error": "Telegram user_id or chat_id is required for reminders"}
        if function_name == "set_reminder":
            reminder_id = f'{datetime.now().strftime("%Y%m%d%H%M%S")}_{owner_id}_{uuid.uuid4().hex[:6]}'
            frequency = kwargs.get("repeat_frequency", "none")
            remaining = kwargs.get("repeat_count")
            until = kwargs.get("repeat_until")
            try:
                # Convert datetime to ISO format string
                reminder_time = datetime.strptime(kwargs["time"], "%Y-%m-%d %H:%M")
                reminder_message = kwargs["message"]
                integration = kwargs["integration"]
                if frequency not in ("none", "daily", "weekly", "monthly"):
                    raise ValueError("Invalid repeat frequency")
                if remaining is not None and (type(remaining) is not int or remaining < 1):
                    raise ValueError("Invalid repeat count")
                if until is not None and datetime.strptime(until, "%Y-%m-%d").date() < reminder_time.date():
                    raise ValueError("End date precedes first reminder")
                if frequency == "none" and (remaining is not None or until is not None):
                    raise ValueError("Repeat limits require a frequency")
                current_time_str = kwargs.get("current_time")
                try:
                    local_now = datetime.strptime(current_time_str, "%Y-%m-%d %H:%M") if current_time_str else None
                except (ValueError, TypeError):
                    local_now = None
                if frequency != "none" and local_now is None:
                    raise ValueError("Invalid current time")
            except (ValueError, TypeError, KeyError):
                return {"error": self.t("reminders_repeat_invalid")}
            frequency = None if frequency == "none" else frequency
            if until is not None:
                until = datetime.strptime(until, "%Y-%m-%d").date().isoformat()

            # Вычислить fire_at_utc из current_time если передан (исправление TZ)
            fire_at_utc = None
            if frequency is None and reminder_time <= (local_now or datetime.now()):
                return {"error": self.t("reminders_time_past")}
            if local_now is not None:
                try:
                    utc_now = datetime.now(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
                    offset = local_now - utc_now
                    fire_at_utc = (reminder_time - offset).isoformat()
                except (ValueError, TypeError):
                    pass  # деградируем к legacy-сравнению по серверному времени

            target_chat_id = str(kwargs.get('chat_id') or owner_id)
            reply_to_message_id = self._get_reply_to_message_id(kwargs)
            created_at = datetime.now().isoformat(timespec="seconds")

            await self.db_handle.execute(
                '''INSERT INTO reminders (
                    id, owner_id, target_chat_id, time, fire_at_utc, message, integration,
                    reply_to_message_id, created_at, repeat_frequency, repeat_remaining, repeat_until, repeat_day
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (
                    reminder_id, owner_id, target_chat_id, reminder_time.isoformat(), fire_at_utc,
                    reminder_message, integration, reply_to_message_id, created_at,
                    frequency, remaining, until, reminder_time.day if frequency else None,
                ),
            )

            return {
                "direct_result": {
                    "kind": "text",
                    "format": "markdown",
                    "value": self.t("reminders_set_at", time=kwargs['time']) + self._repeat_summary({
                        "repeat_frequency": frequency, "repeat_remaining": remaining, "repeat_until": until,
                    })
                }
            }

        elif function_name == "list_reminders":
            rows = await self._list_for_chat(owner_id, raw_chat_id)
            if not rows:
                value = self.t("reminders_none")
            else:
                lines = [self.t("reminders_title")]
                for reminder in rows:
                    reminder_time = datetime.fromisoformat(reminder['time'])
                    formatted_time = reminder_time.strftime('%d.%m.%Y %H:%M')
                    lines.append(f"- {formatted_time} - {reminder['message']} (id: `{reminder['id']}`)" + self._repeat_summary(reminder))
                value = "\n".join(lines)

            return {
                "direct_result": {
                    "kind": "text",
                    "format": "markdown",
                    "value": value
                }
            }

        elif function_name == "delete_reminder":
            reminder_id_to_delete = kwargs.get("reminder_id") or kwargs.get("query")
            if await self._delete_for_chat(owner_id, raw_chat_id or owner_id, reminder_id_to_delete):
                return {
                    "direct_result": {
                        "kind": "text",
                        "format": "markdown",
                        "value": self.t("reminders_deleted", reminder_id=reminder_id_to_delete)
                    }
                }

            return {
                "direct_result": {
                    "kind": "text",
                    "format": "markdown",
                    "value": await self._delete_error(owner_id, raw_chat_id or owner_id, reminder_id_to_delete)
                }
            }

        return {"error": self.t("reminders_unknown_function")}

    async def handle_reminder_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик callback-запросов от кнопок напоминаний"""
        query = update.callback_query
        if query is None:
            return

        try:
            assert query.data is not None
            action, command, reminder_id = query.data.split(":")

            # Обработка закрытия меню
            if action == "reminder" and command == "close_menu":
                await query.answer(self.t("reminders_menu_closed"))
                assert isinstance(query.message, Message)
                await query.message.delete()
                return

            if action == "reminder" and command == "view":
                user_id = str(query.from_user.id)

                # Проверяем существование напоминания
                row = await self.db_handle.fetch_one(
                    "SELECT * FROM reminders WHERE owner_id = ? AND id = ? AND (? NOT LIKE '-%' OR target_chat_id = ?)",
                    (user_id, reminder_id, str(update.effective_chat.id), str(update.effective_chat.id))
                )
                if row is not None:
                    reminder_time = datetime.fromisoformat(row['time'])
                    formatted_time = reminder_time.strftime('%d.%m.%Y %H:%M')

                    # Показываем детали напоминания во всплывающем окне
                    alert_text = self.t(
                        "reminders_popup_details",
                        time=formatted_time,
                        message=row['message']
                    ) + self._repeat_summary(row)
                    if len(alert_text) > 200:
                        alert_text = alert_text[:197] + "..."
                    await query.answer(
                        text=alert_text,
                        show_alert=True,
                        cache_time=0
                    )
                    return
                else:
                    await query.answer(self.t("reminders_not_found"), show_alert=True)
                    return

            if action == "reminder" and command == "delete":
                user_id = str(query.from_user.id)
                if await self._delete_for_chat(user_id, update.effective_chat.id, reminder_id):
                    await query.answer()
                    # Обновляем сообщение со списком напоминаний
                    rows = await self._list_for_chat(user_id, update.effective_chat.id)
                    if rows:
                        await query.edit_message_text(
                            text=self.t("reminders_title"),
                            reply_markup=self._build_reminders_keyboard(rows),
                            parse_mode='markdown'
                        )
                    else:
                        await query.edit_message_text(
                            text=self.t("reminders_none"),
                            parse_mode='markdown'
                        )

                    return
                await query.answer(await self._delete_error(user_id, update.effective_chat.id, reminder_id), show_alert=True)
                return

        except Exception as e:
            logging.error(f"Ошибка при обработке callback запроса: {e}")
            try:
                await query.edit_message_text(
                    text=self.t("reminders_delete_error", error=str(e)),
                    parse_mode='markdown'
                )
            except Exception as edit_err:
                logging.debug(f"Не удалось отредактировать сообщение после ошибки callback: {edit_err}")

    async def contribute_prompt_fragment(self, slot: str, payload: Any) -> Any | None:
        if slot != "tasks_dashboard" or self.db_handle is None:
            return None
        scope = getattr(payload, "scope", "user")
        if scope == "all" and not str(getattr(payload, "chat_id", "")).startswith("-"):
            rows = await self.db_handle.fetch_all(
                "SELECT * FROM reminders WHERE status != 'sent' ORDER BY created_at ASC LIMIT 25",
                (),
            )
        else:
            user_id = str(getattr(payload, "user_id", ""))
            if not user_id:
                return []
            rows = await self._list_for_chat(user_id, getattr(payload, "chat_id", None))
        delete_label = self.t("reminders_delete_button")
        if delete_label == "reminders_delete_button":
            delete_label = "🗑 Delete"
        items: List[DashboardTaskItem] = []
        for row in rows:
            reminder_id = str(row["id"])
            raw_time = str(row.get("time") or "")
            try:
                formatted_time = datetime.fromisoformat(raw_time).strftime("%d.%m.%Y %H:%M")
            except ValueError:
                formatted_time = raw_time
            meta = formatted_time + self._repeat_summary(row)
            items.append(
                DashboardTaskItem(
                    source="reminders",
                    category="reminders",
                    item_id=reminder_id,
                    title=str(row.get("message") or "").strip(),
                    status=str(row.get("status") or "pending"),
                    schedule_or_meta=meta,
                    actions=((delete_label, f"rem_ui:delete:{reminder_id}"),),
                )
            )
        return items

    async def handle_rem_ui_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool | None:
        """Handle lightweight reminder callbacks triggered from the unified /tasks dashboard."""
        query = update.callback_query
        if query is None:
            return
        user = getattr(query, "from_user", None) or update.effective_user
        if user is None:
            return
        data = str(query.data or "")
        if not data.startswith("rem_ui:"):
            return
        rest = data[len("rem_ui:"):]
        action, _, reminder_id = rest.partition(":")
        reminder_id = reminder_id.strip()
        if action != "delete" or not reminder_id or self.db_handle is None:
            try:
                await query.answer(self.t("reminders_not_found"), show_alert=True)
            except TelegramError:
                pass
            return

        owner_id = str(user.id)
        if not await self._delete_for_chat(owner_id, update.effective_chat.id, reminder_id):
            try:
                await query.answer(await self._delete_error(owner_id, update.effective_chat.id, reminder_id), show_alert=True)
            except TelegramError:
                pass
            return

        deleted_text = self.t("reminders_deleted", reminder_id=reminder_id)
        try:
            await query.answer(deleted_text)
        except TelegramError:
            pass
        return True
