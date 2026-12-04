from __future__ import annotations

import inspect
import logging
from typing import Any, Iterable

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from ..i18n import set_current_language
from ..plugins.hooks import DashboardTaskItem, TasksDashboardPayload
from ..utils import get_thread_id, is_admin
from . import require_accessible_message

logger = logging.getLogger(__name__)

_CATEGORY_ORDER: tuple[str, ...] = ("reminders", "cron", "background", "goal_runs")

_CATEGORY_HEADERS: dict[str, str] = {
    "reminders": "⏰ Reminders",
    "cron": "🔁 Cron Schedules",
    "background": "⚙️ Background Jobs",
    "goal_runs": "🎯 Goal Runs",
}

_FILTER_TABS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("reminders", "Reminders"),
    ("cron", "Cron"),
    ("background", "Background"),
    ("goal_runs", "Goals"),
)

_VALID_TABS: frozenset[str] = frozenset(tab_key for tab_key, _ in _FILTER_TABS)
_MAX_ITEMS_ALL_PER_CATEGORY = 5
_MAX_ITEMS_SINGLE_TAB = 10
_MAX_TITLE_CHARS = 64
_TASKS_MAX_TEXT_CHARS = 3900


def _truncate_text_lines(lines: list[str], max_chars: int = _TASKS_MAX_TEXT_CHARS) -> str:
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full
    suffix = "… (truncated)"
    budget = max(0, max_chars - len(suffix) - 1)
    out: list[str] = []
    total = 0
    for line in lines:
        addition = len(line) + (1 if out else 0)
        if total + addition > budget:
            if not out and budget > 0:
                out.append(line[:budget])
            break
        out.append(line)
        total += addition
    out.append(suffix)
    return "\n".join(out)


class TasksDashboardMixin:
    """Unified /tasks autopilot dashboard backed by the `tasks_dashboard` collector hook."""

    config: dict
    openai: Any

    @staticmethod
    def _is_tasks_callback_owner(query: Any, user_id: int) -> bool:
        msg = getattr(query, "message", None)
        reply_to = getattr(msg, "reply_to_message", None)
        origin_user = getattr(reply_to, "from_user", None)
        origin_user_id = getattr(origin_user, "id", None)
        if origin_user_id is not None and int(origin_user_id) != int(user_id):
            return False
        return True

    @staticmethod
    async def _safe_edit_tasks_message(query: Any, text: str, **kwargs: Any) -> None:
        try:
            await query.edit_message_text(text, **kwargs)
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            raise

    async def _resolve_tasks_language(self, update: Update) -> str:
        resolver = getattr(self, "_get_user_language_async", None)
        if callable(resolver):
            try:
                lang = await resolver(update)
                if lang:
                    set_current_language(lang)
                    return str(lang)
            except Exception:
                logger.debug("Failed to resolve user language for /tasks", exc_info=True)
        config = getattr(self, "config", None) or {}
        return str(config.get("bot_language", "en"))

    def _is_tasks_admin(self, user_id: int) -> bool:
        config = getattr(self, "config", None) or {}
        try:
            return bool(is_admin(config, user_id))
        except Exception:
            return False

    async def _collect_dashboard_items(
        self,
        *,
        user_id: int,
        chat_id: int,
        bot_language: str,
        scope: str = "user",
    ) -> list[DashboardTaskItem]:
        plugin_manager = getattr(getattr(self, "openai", None), "plugin_manager", None)
        if plugin_manager is None:
            return []
        payload = TasksDashboardPayload(
            user_id=user_id,
            chat_id=chat_id,
            bot_language=bot_language,
            is_admin=self._is_tasks_admin(user_id),
            scope=scope,
        )
        raw_contributions = await plugin_manager.collect_objects(
            "tasks_dashboard",
            payload,
            user_id=user_id,
        )
        items: list[DashboardTaskItem] = []
        for contribution in raw_contributions:
            if inspect.isawaitable(contribution):
                try:
                    contribution = await contribution
                except Exception:
                    logger.warning("Awaitable tasks_dashboard contribution failed", exc_info=True)
                    continue
            if isinstance(contribution, DashboardTaskItem):
                items.append(contribution)
            elif isinstance(contribution, Iterable) and not isinstance(contribution, (str, bytes, dict)):
                for entry in contribution:
                    if isinstance(entry, DashboardTaskItem):
                        items.append(entry)
        return items

    @staticmethod
    def _truncate_title(text: str) -> str:
        clean = " ".join(str(text or "").split())
        if len(clean) > _MAX_TITLE_CHARS:
            return clean[: _MAX_TITLE_CHARS - 3].rstrip() + "..."
        return clean or "(untitled)"

    @staticmethod
    def _category_header(category: str) -> str:
        if category in _CATEGORY_HEADERS:
            return _CATEGORY_HEADERS[category]
        pretty = category.replace("_", " ").strip().title() or "Other"
        return f"📌 {pretty}"

    def _render_tasks_dashboard(
        self,
        items: list[DashboardTaskItem],
        *,
        active_tab: str = "all",
    ) -> tuple[str, InlineKeyboardMarkup]:
        tab = active_tab if active_tab in _VALID_TABS else "all"

        grouped: dict[str, list[DashboardTaskItem]] = {}
        for item in items:
            grouped.setdefault(item.category, []).append(item)

        if tab == "all":
            ordered_categories = [c for c in _CATEGORY_ORDER if grouped.get(c)]
            extra_categories = [c for c in grouped if c not in _CATEGORY_ORDER and grouped.get(c)]
            categories_to_show = ordered_categories + extra_categories
            per_cat_limit = _MAX_ITEMS_ALL_PER_CATEGORY
        else:
            categories_to_show = [tab] if grouped.get(tab) else []
            per_cat_limit = _MAX_ITEMS_SINGLE_TAB

        lines: list[str] = ["📋 Autopilot Tasks Dashboard"]
        displayed_items: list[tuple[int, DashboardTaskItem]] = []
        item_index = 0

        if not items:
            lines.append("")
            lines.append("No active tasks, reminders, schedules, or goal runs.")
        elif not categories_to_show:
            lines.append("")
            lines.append(f"No items in {self._category_header(tab)}.")
        else:
            for category in categories_to_show:
                cat_items = grouped.get(category) or []
                lines.append("")
                lines.append(f"{self._category_header(category)} ({len(cat_items)})")
                for item in cat_items[:per_cat_limit]:
                    item_index += 1
                    displayed_items.append((item_index, item))
                    title = self._truncate_title(item.title)
                    meta = f" · {item.schedule_or_meta}" if item.schedule_or_meta else ""
                    lines.append(f"{item_index}. [{item.status}] {title}{meta}")
                if len(cat_items) > per_cat_limit:
                    lines.append(f"… and {len(cat_items) - per_cat_limit} more")

        keyboard: list[list[InlineKeyboardButton]] = []

        # Filter tab rows (3 + 2 buttons)
        tab_buttons = [
            InlineKeyboardButton(
                f"✓ {label}" if key == tab else label,
                callback_data=f"tasks_ui:tab:{key}",
            )
            for key, label in _FILTER_TABS
        ]
        keyboard.append(tab_buttons[:3])
        keyboard.append(tab_buttons[3:])

        # Per-item action buttons
        for idx, item in displayed_items:
            if not item.actions:
                continue
            row: list[InlineKeyboardButton] = []
            for action_idx, (label, callback_data) in enumerate(item.actions[:3]):
                btn_text = f"{idx}. {label}" if action_idx == 0 else label
                row.append(InlineKeyboardButton(btn_text, callback_data=callback_data))
            if row:
                keyboard.append(row)

        # Footer controls
        keyboard.append([
            InlineKeyboardButton("🔄 Refresh", callback_data=f"tasks_ui:refresh:{tab}"),
            InlineKeyboardButton("✖ Close", callback_data="tasks_ui:close"),
        ])

        return _truncate_text_lines(lines), InlineKeyboardMarkup(keyboard)

    async def tasks_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        ensure_allowed = getattr(self, "_ensure_allowed", None)
        if callable(ensure_allowed) and not await ensure_allowed(update, context):
            return

        message = update.effective_message
        if message is None:
            return
        chat = update.effective_chat
        user = update.effective_user
        chat_id = int(chat.id if chat is not None else message.chat_id)
        user_id = int(user.id if user is not None else chat_id)

        bot_language = await self._resolve_tasks_language(update)
        items = await self._collect_dashboard_items(
            user_id=user_id,
            chat_id=chat_id,
            bot_language=bot_language,
            scope="user",
        )
        text, reply_markup = self._render_tasks_dashboard(items, active_tab="all")
        await message.reply_text(
            text,
            reply_markup=reply_markup,
            message_thread_id=get_thread_id(update),
        )

    async def handle_tasks_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return

        ensure_allowed = getattr(self, "_ensure_allowed", None)
        if callable(ensure_allowed) and not await ensure_allowed(
            update,
            context,
            deny_mode="callback_alert",
            answer_callback=True,
        ):
            return

        message = getattr(query, "message", None)
        user = update.effective_user or getattr(query, "from_user", None)
        if message is None or user is None:
            return

        chat_id = int(message.chat_id)
        user_id = int(user.id)
        if not self._is_tasks_callback_owner(query, user_id):
            try:
                await query.answer(
                    "You cannot control another user's tasks dashboard.",
                    show_alert=True,
                )
            except TelegramError:
                pass
            return

        data = str(query.data or "")
        if not data.startswith("tasks_ui:"):
            return
        parts = data.split(":")
        action = parts[1] if len(parts) > 1 else ""
        target = parts[2] if len(parts) > 2 else "all"

        if action == "close":
            try:
                await query.answer()
            except TelegramError:
                pass
            accessible = require_accessible_message(query)
            if accessible is not None:
                try:
                    await accessible.delete()
                except TelegramError:
                    pass
            return

        if action in {"tab", "refresh"}:
            active_tab = target if target in _VALID_TABS else "all"
            try:
                await query.answer()
            except TelegramError:
                pass
            bot_language = await self._resolve_tasks_language(update)
            items = await self._collect_dashboard_items(
                user_id=user_id,
                chat_id=chat_id,
                bot_language=bot_language,
                scope="user",
            )
            text, reply_markup = self._render_tasks_dashboard(items, active_tab=active_tab)
            await self._safe_edit_tasks_message(query, text, reply_markup=reply_markup)
            return

        try:
            await query.answer()
        except TelegramError:
            pass
