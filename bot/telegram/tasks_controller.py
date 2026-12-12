from __future__ import annotations

import inspect
import logging
from typing import Any, Iterable

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from ..i18n import localized_text, set_current_language
from ..plugins.hooks import DashboardTaskItem, TasksDashboardPayload
from ..utils import get_thread_id, is_admin
from . import require_accessible_message

logger = logging.getLogger(__name__)

_CATEGORY_ORDER: tuple[str, ...] = ("reminders", "cron", "background", "goal_runs")

_STATE_TABS = ("running", "queued", "scheduled", "needs_input")
_FILTER_TABS = ("all", *_CATEGORY_ORDER, *_STATE_TABS)
_VALID_TABS = frozenset(_FILTER_TABS)
_MAX_ITEMS_SINGLE_TAB = 10
_MAX_TITLE_CHARS = 64
_TASKS_MAX_TEXT_CHARS = 3900


def tasks_dashboard_refresh_callback(query: Any) -> str | None:
    markup = getattr(getattr(query, "message", None), "reply_markup", None)
    for row in getattr(markup, "inline_keyboard", ()) or ():
        for button in row:
            data = getattr(button, "callback_data", None)
            if not isinstance(data, str):
                continue
            parts = data.split(":")
            if len(parts) == 4 and parts[:2] == ["tasks_ui", "refresh"] and parts[2] in _VALID_TABS and parts[3].isdigit():
                return data
    return None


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
        sessions = set()
        for turn_id, entry in (getattr(self, "_active_turn_tasks", None) or {}).items():
            task = entry.get("task")
            if entry.get("chat_id") != chat_id or entry.get("user_id") != user_id or entry.get("cancelled") or (task is not None and task.done()):
                continue
            sessions.add(entry.get("session_id"))
            items.append(DashboardTaskItem(source="chat", category="chat", item_id=turn_id,
                                           title=entry.get("original_prompt") or "", status="running"))
        queued_messages = getattr(self, "_queued_messages", None)
        if callable(queued_messages):
            protected_sessions = getattr(self, "_protected_session_ids", None)
            if callable(protected_sessions):
                sessions.update(protected_sessions(chat_id))
            sessions.add(None)
            for session_id in sessions:
                for index, message in enumerate(queued_messages(chat_id, session_id, user_id)):
                    items.append(DashboardTaskItem(source="chat", category="chat", item_id=f"{session_id}:{index}",
                                                   title=message, status="queued"))
        return items

    @staticmethod
    def _truncate_title(text: str) -> str:
        clean = " ".join(str(text or "").split())
        if len(clean) > _MAX_TITLE_CHARS:
            return clean[: _MAX_TITLE_CHARS - 3].rstrip() + "..."
        return clean

    def _render_tasks_dashboard(
        self,
        items: list[DashboardTaskItem],
        *,
        active_tab: str = "all",
        page: int = 0,
        bot_language: str = "en",
    ) -> tuple[str, InlineKeyboardMarkup]:
        tab = active_tab if active_tab in _VALID_TABS else "all"
        def translate(key: str) -> str:
            return localized_text(key, bot_language)

        grouped = {category: [] for category in _CATEGORY_ORDER}
        for item in items:
            grouped.setdefault(item.category, []).append(item)
        def matches(item: DashboardTaskItem) -> bool:
            if tab == "running":
                return item.status in {"running", "processing", "sending"}
            if tab == "queued":
                return item.status in {"queued", "waiting", "pending"} and item.category not in {"cron", "reminders"}
            if tab == "scheduled":
                return item.category in {"cron", "reminders"}
            if tab == "needs_input":
                return item.status in {"waiting_for_input", "blocked"}
            return tab == "all" or item.category == tab
        ordered = [item for group in grouped.values() for item in group if matches(item)]
        filtered_counts = {category: sum(matches(item) for item in group) for category, group in grouped.items()}
        page_size = _MAX_ITEMS_SINGLE_TAB
        page = min(max(0, page), max(0, (len(ordered) - 1) // page_size))
        selected = ordered[page * page_size:(page + 1) * page_size]
        lines = [translate("tasks_dashboard_title")]
        if not selected:
            lines.extend(["", translate("tasks_dashboard_empty")])
        keyboard: list[list[InlineKeyboardButton]] = []
        running_count = sum(item.status in {"running", "processing", "sending"} for item in items)
        tab_buttons = [InlineKeyboardButton(
            ("✓ " if key == tab else "") + translate('tasks_tab_' + key) + f" ({len(items) if key == 'all' else len(grouped.get(key, []))})"
            + (f" · {translate('tasks_tab_running')} {running_count}" if key == "all" else ""),
            callback_data=f"tasks_ui:tab:{key}",
        ) for key in ("all", *_CATEGORY_ORDER)]
        keyboard.extend([tab_buttons[:1], tab_buttons[1:3], tab_buttons[3:]])
        keyboard.extend([[InlineKeyboardButton(("✓ " if key == tab else "") + translate("tasks_tab_" + key), callback_data=f"tasks_ui:tab:{key}") for key in _STATE_TABS[i:i + 2]] for i in (0, 2)])
        previous_category = None
        statuses = {"queued", "running", "waiting", "waiting_for_input", "completed", "failed",
                    "cancelled", "cancelling", "interrupted", "paused", "active", "delivery_failed",
                    "delivery_partial", "budget_exhausted", "blocked", "pending", "sending", "processing", "skipped_budget"}
        icons = {"running": "🟢", "active": "🟢", "waiting_for_input": "🟡", "completed": "✅",
                 "failed": "❌", "delivery_failed": "📭", "delivery_partial": "⚠️", "budget_exhausted": "⚠️",
                 "blocked": "⚠️", "paused": "⏸️", "cancelled": "⏹️", "interrupted": "⏹️",
                 "queued": "⏳", "waiting": "⏳", "pending": "⏳", "processing": "🟢", "sending": "📤", "cancelling": "⏳", "skipped_budget": "⚠️"}
        for index, item in enumerate(selected, start=page * page_size + 1):
            if item.category != previous_category:
                header = translate("tasks_tab_" + item.category) if item.category in _VALID_TABS or item.category == "chat" else item.category.replace("_", " ").title()
                lines.extend(["", f"{header} ({filtered_counts[item.category]})"])
                previous_category = item.category
            status = translate("tasks_status_" + item.status) if item.status in statuses else item.status
            icon = icons.get(item.status, "")
            meta = f" · {self._truncate_title(item.schedule_or_meta)}" if item.schedule_or_meta else ""
            title = self._truncate_title(item.title) or translate("tasks_untitled")
            lines.append(f"{icon + ' ' if icon else ''}{index}. [{status}] {title}{meta}")
            if item.actions:
                keyboard.append([InlineKeyboardButton(
                    f"{index}. {label}" if action_index == 0 else label,
                    callback_data=callback_data,
                ) for action_index, (label, callback_data) in enumerate(item.actions[:3])])
        navigation = []
        if page:
            navigation.append(InlineKeyboardButton("←", callback_data=f"tasks_ui:page:{tab}:{page - 1}"))
        if (page + 1) * page_size < len(ordered):
            navigation.append(InlineKeyboardButton("→", callback_data=f"tasks_ui:page:{tab}:{page + 1}"))
        if navigation:
            lines.append(translate("tasks_page").format(page=page + 1, total=(len(ordered) - 1) // page_size + 1))
            keyboard.append(navigation)
        keyboard.append([
            InlineKeyboardButton(translate("tasks_refresh"), callback_data=f"tasks_ui:refresh:{tab}:{page}"),
            InlineKeyboardButton(translate("tasks_close"), callback_data="tasks_ui:close"),
        ])
        return _truncate_text_lines(lines), InlineKeyboardMarkup(keyboard)

    async def _refresh_tasks_dashboard_after_action(self, update: Update, callback: str) -> None:
        query = update.callback_query
        user = update.effective_user
        if query is None or user is None or not self._is_tasks_callback_owner(query, int(user.id)):
            return
        _, _, tab, page = callback.split(":")
        language = await self._resolve_tasks_language(update)
        items = await self._collect_dashboard_items(
            user_id=int(user.id), chat_id=int(query.message.chat_id), bot_language=language, scope="user",
        )
        text, markup = self._render_tasks_dashboard(items, active_tab=tab, page=int(page), bot_language=language)
        await self._safe_edit_tasks_message(query, text, reply_markup=markup)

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
        text, reply_markup = self._render_tasks_dashboard(items, active_tab="all", bot_language=bot_language)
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
            bot_language = await self._resolve_tasks_language(update)
            try:
                await query.answer(
                    localized_text("tasks_not_owner", bot_language),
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

        if action in {"tab", "refresh", "page"}:
            active_tab = target if target in _VALID_TABS else "all"
            try:
                await query.answer()
            except TelegramError:
                pass
            try:
                page = max(0, int(parts[3])) if len(parts) > 3 and action != "tab" else 0
            except ValueError:
                page = 0
            await self._refresh_tasks_dashboard_after_action(update, f"tasks_ui:refresh:{active_tab}:{page}")
            return

        try:
            await query.answer()
        except TelegramError:
            pass
