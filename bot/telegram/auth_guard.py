from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any, Protocol, cast
from uuid import uuid4

from telegram import Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from ..i18n import localized_text
from ..utils import (
    _budget_user_and_name,
    get_thread_id,
    is_allowed,
    is_within_budget_async,
    log_exception_shape,
)
from . import require_accessible_message

logger = logging.getLogger(__name__)


def _resolve_telegram_bot_attr(name: str, default: Any) -> Any:
    tb_mod = sys.modules.get("bot.telegram_bot")
    if tb_mod is not None:
        return getattr(tb_mod, name, default)
    return default


class _AuthWrappedCallback(Protocol):
    """Колбэк-обработчик, помеченный после оборачивания в _wrap_authorized_callback /
    _wrap_plugin_handler_with_authorization, чтобы не оборачивать его повторно."""

    _chatgpt_auth_wrapped: bool

    def __call__(self, update: Any, context: Any, *args: Any, **kwargs: Any) -> Any: ...


class TelegramAuthMixin:
    """Allow-list, budget, and handler-authorization mixin for ChatGPTTelegramBot."""

    config: dict
    usage: Any
    openai: Any
    _plugin_message_handlers_registered: bool

    async def check_allowed_and_within_budget(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        is_inline=False,
    ) -> bool:
        """
        Checks if the user is allowed to use the bot and if they are within their budget
        :param update: Telegram update object
        :param context: Telegram context object
        :param is_inline: Boolean flag for inline queries
        :return: Boolean indicating if the user is allowed to use the bot
        """
        user_id, name = _budget_user_and_name(update, is_inline)

        is_allowed_fn = _resolve_telegram_bot_attr("is_allowed", is_allowed)
        is_within_budget_fn = _resolve_telegram_bot_attr("is_within_budget_async", is_within_budget_async)

        if not await is_allowed_fn(self.config, update, context, is_inline=is_inline):
            logger.warning(f"User {name} (id: {user_id}) is not allowed to use the bot")
            await self.send_disallowed_message(update, context, is_inline)
            return False
        if not await is_within_budget_fn(self.config, self.usage, update, is_inline=is_inline):
            logger.warning(f"User {name} (id: {user_id}) reached their usage limit")
            await self.send_budget_reached_message(update, context, is_inline)
            return False

        return True

    async def _ensure_allowed(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        *,
        is_inline: bool = False,
        deny_mode: str = "reply",
        answer_callback: bool = False,
    ) -> bool:
        """
        Central allow-list guard for user-facing Telegram surfaces that do not
        consume budget. Budgeted LLM/media paths should keep using
        check_allowed_and_within_budget().
        """
        is_allowed_fn = _resolve_telegram_bot_attr("is_allowed", is_allowed)
        if await is_allowed_fn(self.config, update, context, is_inline=is_inline):
            return True

        query = getattr(update, "callback_query", None)
        if deny_mode == "callback_alert" and query:
            await query.answer(
                localized_text("disallowed", self.config["bot_language"]),
                show_alert=True,
            )
            return False

        if answer_callback and query:
            await query.answer()

        if deny_mode == "callback_edit" and query:
            await query.edit_message_text(
                text=localized_text("access_denied_command", self.config["bot_language"])
            )
            return False

        await self.send_disallowed_message(update, context, is_inline)
        return False

    async def _ensure_plugin_handler_allowed(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        plugin_name: str | None,
        *,
        silent_when_disabled: bool = False,
    ) -> bool:
        if not await self._ensure_allowed(update, context):
            return False
        if not plugin_name:
            return True
        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        if not self.openai.plugin_manager.is_plugin_disabled_for_user(plugin_name, user_id):
            return True

        if silent_when_disabled:
            return False

        message = update.effective_message or (
            require_accessible_message(update.callback_query) if update.callback_query else None
        )
        if message:
            await message.reply_text(
                localized_text("settings_plugin_disabled", self.config["bot_language"]).format(
                    plugin=plugin_name
                )
            )
        return False

    def _wrap_authorized_callback(
        self,
        callback,
        *,
        deny_mode: str = "reply",
        answer_callback: bool = False,
    ):
        if getattr(callback, "_chatgpt_auth_wrapped", False) is True:
            return callback

        async def authorized_callback(update, context, *args, _callback=callback, **kwargs):
            if not await self._ensure_allowed(
                update,
                context,
                deny_mode=deny_mode,
                answer_callback=answer_callback,
            ):
                return None
            result = _callback(update, context, *args, **kwargs)
            if asyncio.iscoroutine(result):
                return await result
            return result

        authorized_callback.__name__ = getattr(callback, "__name__", "authorized_callback")
        cast(_AuthWrappedCallback, authorized_callback)._chatgpt_auth_wrapped = True
        return authorized_callback

    def _authorized_command_handler(self, command, callback, **kwargs):
        return CommandHandler(
            command,
            self._wrap_authorized_callback(callback),
            **kwargs,
        )

    def _authorized_callback_query_handler(self, callback, **kwargs):
        return CallbackQueryHandler(
            self._wrap_authorized_callback(
                callback,
                deny_mode="callback_edit",
                answer_callback=True,
            ),
            **kwargs,
        )

    async def send_disallowed_message(
        self,
        update: Update,
        _: ContextTypes.DEFAULT_TYPE,
        is_inline=False,
    ):
        """
        Sends the disallowed message to the user.
        """
        disallowed_message = localized_text("disallowed", self.config["bot_language"])
        if not is_inline:
            message = update.effective_message or (
                require_accessible_message(update.callback_query) if update.callback_query else None
            )
            if message:
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=disallowed_message,
                    disable_web_page_preview=True,
                )
        else:
            result_id = str(uuid4())
            await self.send_inline_query_result(update, result_id, message_content=disallowed_message)

    async def send_budget_reached_message(
        self,
        update: Update,
        _: ContextTypes.DEFAULT_TYPE,
        is_inline=False,
    ):
        """
        Sends the budget reached message to the user.
        """
        budget_limit_message = localized_text("budget_limit", self.config["bot_language"])
        if not is_inline:
            message = update.effective_message or (
                require_accessible_message(update.callback_query) if update.callback_query else None
            )
            if message:
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=budget_limit_message,
                )
        else:
            result_id = str(uuid4())
            await self.send_inline_query_result(update, result_id, message_content=budget_limit_message)

    def _register_plugin_message_handlers(
        self,
        application: Application,
        source: str,
    ):
        if getattr(self, "_plugin_message_handlers_registered", False):
            logger.info(
                "Plugin message handlers already registered; skipping %s",
                source,
            )
            return

        message_handlers = self.openai.plugin_manager.get_message_handlers()
        for handler_config in message_handlers:
            group = int(handler_config.get("group", 0))
            silent_when_disabled = group != 0
            if "handler" in handler_config and "filters" not in handler_config:
                handler = self._wrap_plugin_handler_with_authorization(
                    handler_config["handler"],
                    handler_config.get("plugin_name"),
                    silent_when_disabled=silent_when_disabled,
                )
                try:
                    application.add_handler(handler, group=group)
                    logger.info(
                        "Successfully added handler in %s: %s",
                        source,
                        type(handler).__name__,
                    )
                except TypeError as e:
                    logger.error(
                        "Invalid handler type %s in %s error=%s",
                        type(handler).__name__,
                        source,
                        log_exception_shape(e),
                    )
                    continue
            elif "filters" in handler_config:
                filter_obj = handler_config["filters"]
                if isinstance(filter_obj, str):
                    key = filter_obj.replace("filters.", "").strip()
                    filter_obj = getattr(filters, key, None)
                if filter_obj is None:
                    logger.error(
                        "Invalid filter in plugin handler config: %s",
                        handler_config.get("filters"),
                    )
                    continue

                def plugin_message_handler(update, context, h=handler_config, silent=silent_when_disabled):
                    handler_kwargs = h.get("handler_kwargs") or {}
                    cmd = {
                        "handler": h["handler"],
                        "plugin_name": h.get("plugin_name"),
                        "handler_kwargs": handler_kwargs,
                        **handler_kwargs,
                    }
                    if silent:
                        cmd["silent_when_disabled"] = True
                    return self.handle_plugin_command(
                        update,
                        context,
                        cmd,
                    )

                handler = MessageHandler(
                    filter_obj,
                    plugin_message_handler,
                )
                application.add_handler(handler, group=group)

        self._plugin_message_handlers_registered = True

    def _wrap_plugin_handler_with_authorization(
        self,
        handler,
        plugin_name: str | None,
        *,
        silent_when_disabled: bool = False,
    ):
        if isinstance(handler, ConversationHandler):
            for child in handler.entry_points:
                self._wrap_plugin_handler_with_authorization(
                    child, plugin_name, silent_when_disabled=silent_when_disabled
                )
            for state_handlers in handler.states.values():
                for child in state_handlers:
                    self._wrap_plugin_handler_with_authorization(
                        child, plugin_name, silent_when_disabled=silent_when_disabled
                    )
            for child in handler.fallbacks:
                self._wrap_plugin_handler_with_authorization(
                    child, plugin_name, silent_when_disabled=silent_when_disabled
                )
            return handler

        callback = getattr(handler, "callback", None)
        if not callable(callback) or getattr(callback, "_chatgpt_auth_wrapped", False) is True:
            return handler

        async def plugin_authorized_callback(update, context, *args, _callback=callback, **kwargs):
            if not await self._ensure_plugin_handler_allowed(
                update,
                context,
                plugin_name,
                silent_when_disabled=silent_when_disabled,
            ):
                return None
            result = _callback(update, context, *args, **kwargs)
            if asyncio.iscoroutine(result):
                return await result
            return result

        plugin_authorized_callback.__name__ = getattr(callback, "__name__", "plugin_authorized_callback")
        cast(_AuthWrappedCallback, plugin_authorized_callback)._chatgpt_auth_wrapped = True
        handler.callback = plugin_authorized_callback
        return handler
