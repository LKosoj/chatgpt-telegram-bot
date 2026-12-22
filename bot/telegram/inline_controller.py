from __future__ import annotations

from typing import Any
import logging
from contextlib import nullcontext
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.ext import CallbackContext, ContextTypes
from uuid import uuid4

from ..i18n import localized_text
from . import require_query
from ..telegram_stream import stream_to_telegram
from ..utils import (
    edit_message_with_retry,
    get_stream_cutoff_values,
    log_exception_shape,
    record_chat_tokens_async,
)

logger = logging.getLogger(__name__)


class InlineMixin:
    """Inline-режим: запрос, кнопка и ответ модели."""

    # Предоставляют ChatGPTTelegramBot и другие его части:
    check_allowed_and_within_budget: Any
    cleanup_inline_cache: Any
    config: dict[str, Any]
    inline_queries_cache: Any
    openai: Any
    usage: Any
    _ensure_usage_tracker: Any

    async def inline_query(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """
        Handle the inline query. This is run when you type: @botusername <query>
        """
        # Очищаем кеш от устаревших записей
        self.cleanup_inline_cache()

        assert update.inline_query is not None
        query = update.inline_query.query
        if len(query) < 3:
            return
        if not await self.check_allowed_and_within_budget(update, context, is_inline=True):
            return

        callback_data_suffix = "gpt:"
        result_id = str(uuid4())
        self.inline_queries_cache[result_id] = query
        callback_data = f'{callback_data_suffix}{result_id}'

        await self.send_inline_query_result(update, result_id, message_content=query, callback_data=callback_data)

    async def send_inline_query_result(self, update: Update, result_id, message_content, callback_data=""):
        """
        Send inline query result
        """
        try:
            assert update.inline_query is not None
            reply_markup = None
            bot_language = self.config['bot_language']
            if callback_data:
                reply_markup = InlineKeyboardMarkup([[
                    InlineKeyboardButton(text=f'🤖 {localized_text("answer_with_chatgpt", bot_language)}',
                                         callback_data=callback_data)
                ]])

            inline_query_result = InlineQueryResultArticle(
                id=result_id,
                title=localized_text("ask_chatgpt", bot_language),
                input_message_content=InputTextMessageContent(message_content),
                description=message_content,
                reply_markup=reply_markup
            )

            await update.inline_query.answer([inline_query_result], cache_time=0)
        except Exception as e:
            logger.error(
                "An error occurred while generating the result card for inline query error=%s",
                log_exception_shape(e),
            )

    async def handle_callback_inline_query(self, update: Update, context: CallbackContext):
        """Answer an inline question without accessing the user's conversation."""
        callback_query = require_query(update)
        assert callback_query is not None
        callback_data = callback_query.data
        assert callback_data is not None
        user_id = callback_query.from_user.id
        inline_message_id = callback_query.inline_message_id
        assert inline_message_id is not None
        bot_language = self.config['bot_language']

        if not await self.check_allowed_and_within_budget(update, context):
            await callback_query.answer(
                localized_text('access_denied_command', bot_language), show_alert=True,
            )
            return

        query = self.inline_queries_cache.pop(callback_data.partition(':')[2], None)
        if not query:
            await callback_query.answer(
                localized_text('inline_query_expired', bot_language), show_alert=True,
            )
            return

        await callback_query.answer()
        await self._ensure_usage_tracker(user_id, callback_query.from_user.name)
        answer_label = localized_text('answer', bot_language)
        truncated = localized_text('inline_answer_truncated', bot_language)

        def render(answer):
            prefix = f'{query}\n\n{answer_label}:\n'
            full = prefix + answer
            if len(full.encode('utf-16-le')) // 2 <= 4096:
                return full
            suffix = f'\n{truncated}'
            budget = max(0, 4096 - len((prefix + suffix).encode('utf-16-le')) // 2)
            shortened = answer.encode('utf-16-le')[:budget * 2].decode('utf-16-le', errors='ignore')
            return prefix + shortened + suffix

        try:
            await edit_message_with_retry(
                context, chat_id=None, message_id=inline_message_id,
                text=render(localized_text('loading', bot_language)), markdown=False, is_inline=True,
            )
            model = self.openai.config['model']
            messages = [{'role': 'user', 'content': query}]
            usage = None
            with getattr(self.openai, 'suppress_auto_usage_recording', nullcontext)():
                if self.config.get('stream'):
                    response_stream = await self.openai.chat_completion(
                        model=model, messages=messages, stream=True,
                        usage_user_id=user_id, kind='inline_query',
                    )

                    async def chunks():
                        nonlocal usage
                        content = ''
                        async for chunk in response_stream:
                            if getattr(chunk, 'usage', None) is not None:
                                usage = chunk.usage
                            if chunk.choices:
                                content += chunk.choices[0].delta.content or ''
                                yield content, 'not_finished'
                        tokens = (usage.total_tokens if usage is not None and usage.total_tokens
                                  else self.openai.count_tokens(messages + [
                                      {'role': 'assistant', 'content': content}], model))
                        yield content if content.strip() else localized_text('chat_fail', bot_language), str(tokens)

                    async def edit(_message_id, text, markdown):
                        await edit_message_with_retry(
                            context, chat_id=None, message_id=inline_message_id,
                            text=render(text), markdown=markdown, is_inline=True,
                        )

                    outcome = await stream_to_telegram(
                        chunks(), edit=edit, send=None,
                        cutoff_for=lambda content: get_stream_cutoff_values(update, content),
                    )
                    total_tokens = outcome.total_tokens
                else:
                    completion = await self.openai.chat_completion(
                        model=model, messages=messages, usage_user_id=user_id, kind='inline_query',
                    )
                    # Match non-streaming chat billing: only charge provider-reported usage.
                    usage = getattr(completion, 'usage', None)
                    total_tokens = getattr(usage, 'total_tokens', 0)
            if total_tokens:
                await record_chat_tokens_async(
                    self.usage, self.config, user_id, total_tokens, model=model,
                    prompt_tokens=getattr(usage, 'prompt_tokens', None),
                    completion_tokens=getattr(usage, 'completion_tokens', None),
                )
            if self.config.get('stream') and outcome.final_text and not outcome.delivered:
                logger.warning("Inline stream response could not be delivered")
                await edit_message_with_retry(
                    context, chat_id=None, message_id=inline_message_id,
                    text=render(localized_text('stream_delivery_failed', bot_language)), markdown=False, is_inline=True,
                )
            if not self.config.get('stream'):
                answer = completion.choices[0].message.content or ''
                if not answer.strip():
                    answer = localized_text('chat_fail', bot_language)
                await edit_message_with_retry(
                    context, chat_id=None, message_id=inline_message_id,
                    text=render(answer), is_inline=True,
                )
        except Exception as e:
            logger.error(
                "Failed to respond to an inline query via button callback error=%s",
                type(e).__name__,
            )
            await edit_message_with_retry(
                context, chat_id=None, message_id=inline_message_id,
                text=render(localized_text('chat_fail', bot_language)), markdown=False, is_inline=True,
            )
