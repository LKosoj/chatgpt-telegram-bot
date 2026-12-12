from __future__ import annotations

import html
import inspect
import logging
from pathlib import Path
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from ..plugins.hooks import DashboardTaskItem, TasksDashboardPayload
from ..usage_tracker import get_global_usage_summary_async
from ..utils import get_thread_id, is_admin
from . import require_accessible_message, require_message, require_query

logger = logging.getLogger(__name__)

ADMIN_UI_PREFIX = "admin_ui"
ADMIN_TABS = ("spend", "tasks", "plugins")
ADMIN_MAX_TEXT_CHARS = 3900


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=False)


def _format_cost(value: float) -> str:
    return f"${float(value):.4f}" if 0 < abs(float(value)) < 0.01 else f"${float(value):.2f}"


def _format_int(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def _truncate_html_lines(lines: list[str], max_chars: int = ADMIN_MAX_TEXT_CHARS) -> str:
    out: list[str] = []
    total = 0
    for line in lines:
        addition = len(line) + (1 if out else 0)
        if total + addition > max_chars:
            out.append("<i>… (обрезано / truncated)</i>")
            break
        out.append(line)
        total += addition
    return "\n".join(out)


def _format_dashboard_item(item: Any) -> list[str]:
    if isinstance(item, DashboardTaskItem):
        parts: list[str] = []
        if item.category:
            parts.append(f"<code>{_escape(item.category)}</code>")
        if item.title:
            parts.append(f"<b>{_escape(item.title)}</b>")
        if item.status:
            parts.append(f"[{_escape(item.status)}]")
        if item.schedule_or_meta:
            parts.append(f"— {_escape(item.schedule_or_meta)}")
        return [f"• {' '.join(parts)}"] if parts else []
    if isinstance(item, str):
        stripped = item.strip()
        return [f"• {_escape(stripped)}"] if stripped else []
    if isinstance(item, dict):
        if "text" in item and isinstance(item["text"], str):
            text = item["text"].strip()
            return [f"• {_escape(text)}"] if text else []
        title = item.get("title") or item.get("section") or item.get("name") or item.get("id")
        sub_items = item.get("items") or item.get("tasks")
        if isinstance(sub_items, (list, tuple)):
            result: list[str] = []
            if title:
                result.append(f"<b>{_escape(title)}</b>")
            for sub in sub_items:
                result.extend(_format_dashboard_item(sub))
            return result
        status = item.get("status") or item.get("state")
        detail = item.get("schedule") or item.get("next_run") or item.get("description")
        parts = []
        if title:
            parts.append(f"<b>{_escape(title)}</b>")
        if status:
            parts.append(f"[{_escape(status)}]")
        if detail:
            parts.append(f"— {_escape(detail)}")
        if parts:
            return [f"• {' '.join(parts)}"]
        return [f"• {_escape(item)}"]
    if isinstance(item, (list, tuple)):
        result = []
        for sub in item:
            result.extend(_format_dashboard_item(sub))
        return result
    return [f"• {_escape(item)}"]


class AdminPanelMixin:
    """Admin Control Panel (`/admin` and `admin_ui:` inline callbacks) for ChatGPTTelegramBot."""

    config: dict[str, Any]
    openai: Any
    db: Any

    def _is_admin_user(self, update: Update) -> bool:
        user = getattr(update, "effective_user", None)
        user_id = getattr(user, "id", None)
        if user_id is None:
            return False
        config = getattr(self, "config", None) or {}
        if "admin_user_ids" not in config:
            return False
        return bool(is_admin(config, user_id))

    def _admin_usage_db_path(self) -> Path:
        config = getattr(self, "config", None) or {}
        explicit = config.get("usage_db_path")
        if explicit:
            return Path(str(explicit))
        logs_dir = config.get("usage_logs_dir") or "usage_logs"
        return Path(str(logs_dir)) / "usage.sqlite3"

    def _admin_plugin_manager(self) -> Any:
        openai = getattr(self, "openai", None)
        if openai is not None and getattr(openai, "plugin_manager", None) is not None:
            return openai.plugin_manager
        return getattr(self, "plugin_manager", None)

    def _build_admin_keyboard(self, active_tab: str) -> InlineKeyboardMarkup:
        def _label(tab: str, text: str) -> str:
            return f"• {text}" if tab == active_tab else text

        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        _label("spend", "💰 Расходы / Spend"),
                        callback_data=f"{ADMIN_UI_PREFIX}:spend",
                    ),
                    InlineKeyboardButton(
                        _label("tasks", "⚙️ Задачи / Tasks"),
                        callback_data=f"{ADMIN_UI_PREFIX}:tasks",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        _label("plugins", "🧩 Плагины / Plugins"),
                        callback_data=f"{ADMIN_UI_PREFIX}:plugins",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "🔄 Обновить",
                        callback_data=f"{ADMIN_UI_PREFIX}:refresh:{active_tab}",
                    ),
                    InlineKeyboardButton(
                        "✖ Закрыть",
                        callback_data=f"{ADMIN_UI_PREFIX}:close",
                    ),
                ],
            ]
        )

    async def _render_admin_spend_tab(self) -> str:
        summary = await get_global_usage_summary_async(self._admin_usage_db_path(), top_n=10)
        lines = [
            "<b>🛠 Панель администратора — 💰 Расходы / Spend</b>",
            "",
            f"📅 <b>Сегодня / Today:</b> {_format_cost(summary['cost_today'])} "
            f"({_format_int(summary['tokens_today'])} tok, "
            f"активных / active: {summary['active_users_today']})",
            f"🗓 <b>Месяц / Month:</b> {_format_cost(summary['cost_month'])} "
            f"({_format_int(summary['tokens_month'])} tok, "
            f"активных / active: {summary['active_users_month']})",
        ]
        top_users = summary.get("top_users_month") or []
        if top_users:
            lines.append("")
            lines.append("<b>🏆 Топ пользователей за месяц / Top Users (Month):</b>")
            for idx, entry in enumerate(top_users, start=1):
                name = _escape(entry.get("user_name") or entry.get("user_id") or "?")
                uid = _escape(entry.get("user_id") or "")
                label = name if name == uid or not uid else f"{name} (<code>{uid}</code>)"
                cost = _format_cost(entry.get("cost_month", 0.0))
                tokens = _format_int(entry.get("tokens_month", 0))
                lines.append(f"{idx}. {label}: <b>{cost}</b> ({tokens} tok)")
        else:
            lines.append("")
            lines.append("<i>Нет данных по расходам за этот месяц / No spend data for this month.</i>")
        return _truncate_html_lines(lines)

    async def _render_admin_tasks_tab(self, user_id: int | None, chat_id: int = 0) -> str:
        plugin_manager = self._admin_plugin_manager()
        lines = [
            "<b>🛠 Панель администратора — ⚙️ Задачи / Tasks</b>",
            "",
        ]
        if plugin_manager is None:
            lines.append("<i>PluginManager недоступен / unavailable.</i>")
            return _truncate_html_lines(lines)

        status_summary: dict[str, Any] = {}
        get_status = getattr(plugin_manager, "get_status_summary", None)
        if callable(get_status):
            status_summary = get_status() or {}

        bg_info = status_summary.get("active_background_tasks") or {}
        if isinstance(bg_info, dict):
            bg_names = list(bg_info.get("names") or [])
            bg_count = int(bg_info.get("count", len(bg_names)))
        elif isinstance(bg_info, (list, tuple)):
            bg_names = [str(item) for item in bg_info]
            bg_count = len(bg_names)
        else:
            bg_names = []
            bg_count = 0

        lines.append(f"<b>Фоновые воркеры / Background workers ({bg_count}):</b>")
        if bg_names:
            for name in bg_names:
                lines.append(f"• <code>{_escape(name)}</code>")
        else:
            lines.append("<i>Нет активных воркеров / No active workers.</i>")

        collect_objects = getattr(plugin_manager, "collect_objects", None)
        if callable(collect_objects):
            try:
                config = getattr(self, "config", None) or {}
                bot_language = str(config.get("bot_language", "en"))
                payload = TasksDashboardPayload(
                    user_id=int(user_id or 0),
                    chat_id=chat_id,
                    bot_language=bot_language,
                    is_admin=True,
                    scope="all",
                )
                collected = collect_objects("tasks_dashboard", payload, user_id=None)
                if inspect.isawaitable(collected):
                    collected = await collected
                collected_lines: list[str] = []
                for entry in collected or []:
                    collected_lines.extend(_format_dashboard_item(entry))
                if collected_lines:
                    lines.append("")
                    lines.append("<b>Глобальные задачи / Global tasks:</b>")
                    lines.extend(collected_lines)
            except Exception as exc:  # noqa: BLE001
                logger.warning("admin tasks_dashboard collection failed: %s", exc)
                lines.append("")
                lines.append(f"<i>Ошибка сбора задач: {_escape(exc)}</i>")

        return _truncate_html_lines(lines)

    async def _render_admin_plugins_tab(self) -> str:
        plugin_manager = self._admin_plugin_manager()
        lines = [
            "<b>🛠 Панель администратора — 🧩 Плагины / Plugins</b>",
            "",
        ]
        if plugin_manager is None:
            lines.append("<i>PluginManager недоступен / unavailable.</i>")
            return _truncate_html_lines(lines)

        get_status = getattr(plugin_manager, "get_status_summary", None)
        summary = get_status() if callable(get_status) else {}
        loaded_count = int(summary.get("loaded_count", 0))
        plugins = summary.get("plugins") or []
        load_errors = summary.get("load_errors") or {}

        lines.append(f"<b>Загружено / Loaded:</b> {loaded_count}")
        if plugins:
            for entry in plugins:
                name = _escape(entry.get("name", "?"))
                source = _escape(entry.get("source_name") or name)
                tools_cnt = int(entry.get("tools_count", 0))
                cmds_cnt = int(entry.get("commands_count", 0))
                bg_cnt = int(entry.get("background_tasks_count", 0))
                title = f"<code>{name}</code>" if source == name else f"<code>{name}</code> ({source})"
                lines.append(f"• {title} — tools: {tools_cnt}, cmds: {cmds_cnt}, bg: {bg_cnt}")
        else:
            lines.append("<i>Плагины не загружены / No plugins loaded.</i>")

        if load_errors:
            lines.append("")
            lines.append(f"<b>⚠️ Ошибки загрузки / Load errors ({len(load_errors)}):</b>")
            for mod_name, err_text in sorted(load_errors.items()):
                lines.append(f"• <code>{_escape(mod_name)}</code>: {_escape(err_text)}")

        return _truncate_html_lines(lines)

    async def _render_admin_tab(self, tab: str, user_id: int | None, chat_id: int = 0) -> tuple[str, InlineKeyboardMarkup]:
        normalized_tab = tab if tab in ADMIN_TABS else "spend"
        if normalized_tab == "tasks":
            text = await self._render_admin_tasks_tab(user_id, chat_id)
        elif normalized_tab == "plugins":
            text = await self._render_admin_plugins_tab()
        else:
            text = await self._render_admin_spend_tab()
        return text, self._build_admin_keyboard(normalized_tab)

    async def admin_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = require_message(update)
        if message is None:
            return

        if not self._is_admin_user(update):
            await message.reply_text(
                message_thread_id=get_thread_id(update),
                text="⛔ Доступ запрещён: эта команда доступна только администраторам / Access denied: admins only.",
            )
            return

        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        text, reply_markup = await self._render_admin_tab("spend", user_id)
        await message.reply_text(
            message_thread_id=get_thread_id(update),
            text=text,
            reply_markup=reply_markup,
            parse_mode=ParseMode.HTML,
        )

    async def handle_admin_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = require_query(update)
        if query is None:
            return

        if not self._is_admin_user(update):
            await query.answer(
                "⛔ Доступ запрещён: только для администраторов / Admins only.",
                show_alert=True,
            )
            return

        parts = str(query.data or "").split(":")
        action = parts[1] if len(parts) > 1 else "spend"

        if action == "close":
            await query.answer()
            accessible_message = require_accessible_message(query)
            if accessible_message is not None:
                try:
                    await accessible_message.delete()
                except BadRequest:
                    try:
                        await query.edit_message_reply_markup(reply_markup=None)
                    except BadRequest:
                        pass
            return

        if action == "refresh":
            tab = parts[2] if len(parts) > 2 and parts[2] in ADMIN_TABS else "spend"
        elif action in ADMIN_TABS:
            tab = action
        else:
            tab = "spend"

        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        chat = getattr(update, "effective_chat", None)
        chat_id = getattr(chat, "id", 0) if getattr(chat, "type", None) in ("group", "supergroup") else 0
        text, reply_markup = await self._render_admin_tab(tab, user_id, chat_id)
        await query.answer()
        try:
            await query.edit_message_text(
                text=text,
                reply_markup=reply_markup,
                parse_mode=ParseMode.HTML,
            )
        except BadRequest as exc:
            if "message is not modified" not in str(exc).lower():
                raise
