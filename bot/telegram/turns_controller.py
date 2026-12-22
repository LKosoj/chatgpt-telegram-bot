from __future__ import annotations

import asyncio
import logging
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest
from telegram.ext import ContextTypes
from typing import Any
from uuid import uuid4

from ..i18n import localized_text
from ..session_activity import session_activity_lock
from ..utils import (
    BusyStatusMessage,
    get_thread_id,
    is_admin,
    is_busy_status_send_suppressed,
    log_exception_shape,
)

logger = logging.getLogger(__name__)

_OUTGOING_MESSAGE_ENDPOINTS = frozenset({
    "sendMessage",
    "sendPhoto",
    "sendAudio",
    "sendDocument",
    "sendVideo",
    "sendAnimation",
    "sendVoice",
    "sendVideoNote",
    "sendMediaGroup",
    "sendLocation",
    "sendVenue",
    "sendContact",
    "sendPoll",
    "sendDice",
    "sendSticker",
    "sendInvoice",
    "forwardMessage",
    "forwardMessages",
    "copyMessage",
    "copyMessages",
})


class TurnsMixin:
    """Статус занятости, реестр активных ходов и кнопки «стоп»/очередь."""

    # Предоставляют ChatGPTTelegramBot и другие его части:
    config: dict[str, Any]
    _drain_steering_messages: Any
    _enqueue_steering_message: Any

    def _build_plan_status_provider(self, chat_id, user_id, session_id=None):
        """
        Return (plan_provider, interval) for BusyStatusMessage. The provider yields
        the agent's current plan_tasks for this scope so the live status message
        can render step progress; falls back to (None, default_interval) when the
        agent_tools plugin is unavailable.
        """
        agent_tools_plugin = None
        plugin_manager = getattr(self.openai, "plugin_manager", None)
        get_plugin = getattr(plugin_manager, "get_plugin", None) if plugin_manager else None
        if callable(get_plugin):
            try:
                agent_tools_plugin = get_plugin("agent_tools")
            except Exception as exc:
                logger.debug("Failed to get agent_tools plugin error=%s", log_exception_shape(exc))
                agent_tools_plugin = None
        get_plan_tasks = getattr(agent_tools_plugin, "get_plan_tasks", None) if agent_tools_plugin else None
        if not callable(get_plan_tasks):
            return None, 30.0

        def _provider():
            try:
                return get_plan_tasks(chat_id=chat_id, user_id=user_id, session_id=session_id)
            except Exception:
                return []

        return _provider, 5.0

    @staticmethod
    def _busy_status_key(chat_id: Any, thread_id: Any = None) -> tuple[int, int | None] | None:
        if chat_id is None:
            return None
        try:
            norm_chat_id = int(chat_id)
        except (TypeError, ValueError):
            return None
        norm_thread_id: int | None = None
        if thread_id is not None:
            try:
                norm_thread_id = int(thread_id)
            except (TypeError, ValueError):
                norm_thread_id = None
        return (norm_chat_id, norm_thread_id)

    def _register_busy_status(self, chat_id: Any, thread_id: Any, status: BusyStatusMessage) -> None:
        key = self._busy_status_key(chat_id, thread_id)
        if key is None:
            return
        registry = getattr(self, "_active_busy_statuses", None)
        if registry is None:
            registry = {}
            self._active_busy_statuses = registry
        bucket = registry.setdefault(key, [])
        if status not in bucket:
            bucket.append(status)

    def _unregister_busy_status(self, chat_id: Any, thread_id: Any, status: BusyStatusMessage) -> None:
        key = self._busy_status_key(chat_id, thread_id)
        if key is None:
            return
        registry = getattr(self, "_active_busy_statuses", None)
        if not registry:
            return
        bucket = registry.get(key)
        if not bucket:
            return
        try:
            bucket.remove(status)
        except ValueError:
            pass
        if not bucket:
            registry.pop(key, None)

    def _notify_busy_status_chat_activity(self, chat_id: Any, thread_id: Any = None) -> None:
        key = self._busy_status_key(chat_id, thread_id)
        if key is None:
            return
        registry = getattr(self, "_active_busy_statuses", None)
        if not registry:
            return
        for status in list(registry.get(key, ())):
            reposition = getattr(status, "request_reposition", None)
            if callable(reposition):
                reposition()

    def _install_busy_status_outgoing_hook(self, bot: Any) -> None:
        if bot is None or getattr(bot, "_busy_status_hook_installed", False):
            return
        original_post = getattr(bot, "_post", None)
        if not callable(original_post):
            return

        async def _post_with_busy_status_hook(endpoint: str, data=None, *args, **kwargs):
            result = await original_post(endpoint, data, *args, **kwargs)
            if endpoint in _OUTGOING_MESSAGE_ENDPOINTS and not is_busy_status_send_suppressed():
                payload = data if isinstance(data, dict) else {}
                self._notify_busy_status_chat_activity(
                    payload.get("chat_id"),
                    thread_id=payload.get("message_thread_id"),
                )
            return result

        bot._post = _post_with_busy_status_hook
        bot._busy_status_hook_installed = True

    def _build_busy_status(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id,
        user_id,
        session_id=None,
        *,
        stop_callback_data: str | None = None,
    ) -> BusyStatusMessage:
        plan_provider, plan_interval = self._build_plan_status_provider(chat_id, user_id, session_id)

        def queue_provider():
            count_queue = getattr(self.openai, "count_steering_messages", None)
            queue = getattr(self, "_fallback_steering_queue", None)
            count = count_queue(chat_id) if callable(count_queue) else (queue.count(chat_id) if queue else 0)
            buffer_data = getattr(self, "message_buffer", {}).get(chat_id, {})
            return count + len(buffer_data.get("messages", [])) + buffer_data.get("pending_count", 0)

        thread_id = get_thread_id(update)
        return BusyStatusMessage(
            update,
            context,
            localized_text("busy_status_preparing", self.config['bot_language']),
            config=self.config,
            plan_provider=plan_provider,
            queue_provider=queue_provider,
            tool_active_provider=lambda: self._is_active_turn_in_tool_step(chat_id),
            interval=min(plan_interval, 5.0),
            stop_callback_data=stop_callback_data,
            stop_button_text=localized_text("stop_button", self.config["bot_language"]),
            on_start=lambda status: self._register_busy_status(chat_id, thread_id, status),
            on_stop=lambda status: self._unregister_busy_status(chat_id, thread_id, status),
        )

    def _register_active_turn(
        self,
        *,
        chat_id: int,
        user_id: int | None,
        conversation_key: Any,
        task: asyncio.Task | None = None,
        original_prompt: str = "",
        side_task: bool = False,
        session_id: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        registry = getattr(self, "_active_turn_tasks", None)
        if registry is None:
            registry = {}
            self._active_turn_tasks = registry
        if len(registry) >= 256:
            stale_ids = [
                tid
                for tid, entry in list(registry.items())
                if entry.get("cancelled") or (entry.get("task") is not None and entry["task"].done())
            ]
            for tid in stale_ids:
                registry.pop(tid, None)
            while len(registry) >= 256:
                registry.pop(next(iter(registry)), None)
        turn_id = uuid4().hex[:12]
        entry: dict[str, Any] = {
            "task": task if task is not None else asyncio.current_task(),
            "chat_id": chat_id,
            "user_id": user_id,
            "conversation_key": conversation_key,
            "cancelled": False,
            "busy_status": None,
            "original_prompt": original_prompt,
            "side_task": side_task,
            "session_id": session_id,
        }
        registry[turn_id] = entry
        return turn_id, entry

    def _unregister_active_turn(self, turn_id: str | None) -> None:
        if not turn_id:
            return
        registry = getattr(self, "_active_turn_tasks", None)
        if registry is not None:
            registry.pop(turn_id, None)

    def _find_active_turn_for_chat(self, chat_id: int) -> tuple[str, dict[str, Any]] | None:
        registry = getattr(self, "_active_turn_tasks", None)
        if not registry:
            return None
        for turn_id, entry in reversed(list(registry.items())):
            if entry.get("chat_id") != chat_id:
                continue
            if entry.get("cancelled") or entry.get("side_task"):
                continue
            task = entry.get("task")
            if task is not None and task.done():
                continue
            return turn_id, entry
        return None

    def _cancel_side_tasks_for_session(self, chat_id: int, session_id: str | None) -> int:
        """Останавливает дополнительные задачи той же сессии."""
        registry = getattr(self, "_active_turn_tasks", None) or {}
        cancelled = 0
        for entry in list(registry.values()):
            if not entry.get("side_task") or entry.get("cancelled") or entry.get("chat_id") != chat_id:
                continue
            if entry.get("session_id") != session_id:
                continue
            self._cancel_turn_entry(entry, clear_steering=False)
            cancelled += 1
        return cancelled

    def _is_active_turn_in_tool_step(self, chat_id: int) -> bool:
        is_active = getattr(getattr(self, "openai", None), "is_tool_batch_active", None)
        if callable(is_active):
            return bool(is_active(chat_id))
        return False

    def _cancel_turn_entry(
        self,
        entry: dict[str, Any],
        *,
        clear_steering: bool = True,
        detach_busy_status: bool = False,
    ) -> dict[str, Any]:
        entry["cancelled"] = True
        if clear_steering:
            self._clear_pending_steering_for_chat(entry["chat_id"], entry.get("session_id"), entry.get("user_id"))

        if detach_busy_status:
            busy_status = entry.get("busy_status")
            if busy_status is not None:
                detach = getattr(busy_status, "detach_message", None)
                if callable(detach):
                    detach()

        task = entry.get("task")
        if task is not None and not task.done():
            task.cancel()
        return entry

    def _cancel_active_turn_for_chat(
        self,
        chat_id: int,
        *,
        clear_steering: bool = True,
    ) -> dict[str, Any] | None:
        found = self._find_active_turn_for_chat(chat_id)
        if found is None:
            return None
        _, entry = found
        task = entry.get("task")
        if task is None or task.done():
            return None
        return self._cancel_turn_entry(entry, clear_steering=clear_steering)

    def _clear_pending_steering_for_chat(self, chat_id: int, session_id: str | None, user_id: int | None) -> None:
        with session_activity_lock:
            items = self._drain_steering_messages(chat_id)
            for item in items:
                if item.session_id == session_id and (item.mode == "steer" or item.user_id in (None, user_id)):
                    continue
                self._enqueue_steering_message(
                    chat_id=chat_id, text=item.text, raw_text=item.raw_text, user_id=item.user_id,
                    session_id=item.session_id, update=item.update, context=item.context,
                    message_id=item.message_id, message_timestamp=item.message_timestamp, mode=item.mode,
                )

    def _queued_items(self, chat_id, session_id, user_id):
        snapshot = getattr(self.openai, "snapshot_steering_messages", None)
        queue = getattr(self, "_fallback_steering_queue", None)
        queued = snapshot(chat_id, session_id=session_id, user_id=user_id) if callable(snapshot) else (
            queue.snapshot(chat_id, session_id=session_id, user_id=user_id) if queue else [])
        items = [(item.message_timestamp, item.raw_text, item.message_id, item) for item in queued]
        buffer_data = self.message_buffer.get(chat_id, {})
        for item in [*buffer_data.get("pending_messages", []), *buffer_data.get("messages", [])]:
            author = getattr(getattr(item.get("update"), "effective_user", None), "id", None)
            if (item.get("session_id") == session_id and author == user_id
                    and item.get("mode", "queue") == "queue" and not item.get("_cancelled")):
                message_id = item.get("message_id") or getattr(getattr(item.get("update"), "effective_message", None), "message_id", None)
                items.append((item["message_timestamp"], item["text"], message_id, item))
        return sorted(items, key=lambda item: item[0])

    def _queued_messages(self, chat_id, session_id, user_id):
        return [item[1] for item in self._queued_items(chat_id, session_id, user_id)]

    async def handle_queue_callback(self, update, context):
        query = update.callback_query
        session_id = query.data.split(":", 1)[1] or None
        chat_id = update.effective_chat.id
        user_id = update.effective_user.id
        async with self.buffer_lock:
            items = self._queued_items(chat_id, session_id, user_id)
        language = self.config['bot_language']
        active = self._find_active_turn_for_chat(chat_id)
        current = active[1] if active else None
        prefix = ""
        if current and current.get("user_id") == user_id and current.get("session_id") == session_id:
            prefix = localized_text('steering_queue_current', language).format(prompt=" ".join(current.get("original_prompt", "").split())[:150]) + "\n"
        if items:
            lines = [f"{index}. {' '.join(item[1].split())[:110]}" for index, item in enumerate(items[-15:], max(1, len(items) - 14))]
            text = prefix + localized_text('steering_queue_list', language).format(count=len(items)) + "\n" + "\n".join(lines)
        else:
            text = prefix + localized_text('steering_queue_empty', language)
        markup = None
        if items and items[-1][2] is not None:
            markup = InlineKeyboardMarkup([[InlineKeyboardButton(
                localized_text('steering_queue_cancel_last', language),
                callback_data=f"queue_cancel:{session_id or ''}:{items[-1][2]}",
            )]])
        await query.answer()
        await query.message.reply_text(text=text, **({"reply_markup": markup} if markup else {}))

    async def handle_queue_cancel(self, update, context):
        query = update.callback_query
        _, session_id, message_id = query.data.split(":", 2)
        session_id = session_id or None
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        cancelled = False
        async with self.buffer_lock:
            items = self._queued_items(chat_id, session_id, user_id)
            if items and str(items[-1][2]) == message_id:
                item = items[-1][3]
                if isinstance(item, dict):
                    item["_cancelled"] = True
                    buffer_data = self.message_buffer[chat_id]
                    for name in ("pending_messages", "messages"):
                        if item in buffer_data.get(name, []):
                            buffer_data[name].remove(item)
                            if name == "pending_messages":
                                buffer_data["pending_count"] -= 1
                            break
                    self._release_buffered_session(item)
                    cancelled = True
                else:
                    remove = getattr(self.openai, "remove_queued_steering_message", None)
                    queue = getattr(self, "_fallback_steering_queue", None)
                    if not callable(remove) and queue is not None:
                        remove = queue.remove_queued
                    if callable(remove):
                        cancelled = remove(chat_id, session_id=session_id, user_id=user_id, message_id=item.message_id)
        if not cancelled:
            await query.answer(localized_text('steering_queue_changed', self.config['bot_language']), show_alert=True)
            return
        await query.answer(localized_text('steering_queue_cancelled', self.config['bot_language']))
        await query.edit_message_reply_markup(reply_markup=None)

    async def handle_stop_turn_callback(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        query = getattr(update, "callback_query", None)
        if query is None:
            return
        data = str(getattr(query, "data", "") or "")
        if not data.startswith("stop_turn:"):
            return
        turn_id = data.split(":", 1)[1].strip()
        registry = getattr(self, "_active_turn_tasks", None) or {}
        entry = registry.get(turn_id)

        if entry is None or entry.get("cancelled"):
            try:
                await query.answer(localized_text("stop_already_finished", self.config["bot_language"]))
            except Exception:
                pass
            try:
                await query.edit_message_reply_markup(reply_markup=None)
            except Exception:
                pass
            return

        tapping_user = getattr(update, "effective_user", None) or getattr(query, "from_user", None)
        tapping_user_id = getattr(tapping_user, "id", None)
        tapping_chat = getattr(update, "effective_chat", None) or getattr(getattr(query, "message", None), "chat", None)
        tapping_chat_id = getattr(tapping_chat, "id", None)

        chat_matches = tapping_chat_id == entry.get("chat_id")
        user_matches = (
            tapping_user_id is not None
            and (
                tapping_user_id == entry.get("user_id")
                or is_admin(self.config, tapping_user_id)
            )
        )
        if not (chat_matches and user_matches):
            try:
                await query.answer(
                    localized_text("steering_stop_forbidden", self.config["bot_language"]),
                    show_alert=True,
                )
            except Exception:
                pass
            return

        self._cancel_turn_entry(entry, clear_steering=not entry.get("side_task"), detach_busy_status=True)
        if not entry.get("side_task"):
            self._cancel_side_tasks_for_session(entry["chat_id"], entry.get("session_id"))

        try:
            await query.answer(localized_text("stop_stopping", self.config["bot_language"]))
        except Exception:
            pass
        try:
            await query.edit_message_text(
                text=localized_text("steering_stopped", self.config["bot_language"]),
                reply_markup=None,
            )
        except BadRequest as exc:
            if not str(exc).startswith("Message is not modified"):
                logger.warning(
                    "Failed to edit stopped status message error=%s",
                    log_exception_shape(exc),
                )
        except Exception as exc:
            logger.warning(
                "Failed to edit stopped status message error=%s",
                log_exception_shape(exc),
            )
