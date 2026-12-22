from __future__ import annotations

import asyncio
import logging
import os
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes
from typing import Any

from ..agent_delivery import send_agent_response
from ..i18n import localized_text
from ..openai_helper import OpenAIHelper
from ..plugins.hooks import SideTaskPayload
from ..tool_result import direct_result_payload
from ..utils import (
    get_reply_to_message_id,
    get_thread_id,
    is_direct_result,
    log_exception_shape,
    render_markdown_message_entities,
    split_into_chunks,
)

logger = logging.getLogger(__name__)


class SideTasksMixin:
    """Сообщения, пришедшие во время ответа: побочные вопросы и задачи."""

    # Предоставляют ChatGPTTelegramBot и другие его части:
    buffer_lock: Any
    config: dict[str, Any]
    openai: Any
    _enqueue_steering_message: Any
    _flush_steering_to_buffer: Any
    _forget_inflight_session: Any
    _get_conversation_lock: Any
    _is_message_processing_locked: Any
    _register_active_turn: Any
    _remember_inflight_session: Any
    _storage_root: Any
    _unregister_active_turn: Any

    def _should_use_steering_router(self) -> bool:
        if "steering_router_enabled" in self.config:
            enabled = bool(self.config.get("steering_router_enabled", False))
        else:
            openai_config = getattr(getattr(self, "openai", None), "config", None) or {}
            enabled = bool(openai_config.get("steering_router_enabled", False))
        if not enabled:
            return False
        classify_fn = getattr(self.openai, "classify_mid_run_message", None)
        if not callable(classify_fn):
            return False
        if getattr(classify_fn, "__func__", None) is OpenAIHelper.classify_mid_run_message:
            if getattr(self.openai, "client", None) is None:
                return False
        return True

    async def _flush_side_exchanges(self, chat_id: int, *, session_id: str | None = None) -> int:
        flush_fn = getattr(getattr(self, "openai", None), "flush_side_exchanges", None)
        if not callable(flush_fn):
            return 0
        try:
            flushed = await flush_fn(chat_id, session_id=session_id)
        except Exception as exc:
            logger.warning(
                "Failed to flush side exchanges for chat_id=%s: %s",
                chat_id,
                log_exception_shape(exc),
            )
            return 0
        if isinstance(flushed, int):
            return flushed
        if flushed is None:
            return 0
        try:
            return len(flushed)
        except TypeError:
            return 0

    async def _handle_side_question(
        self,
        *,
        chat_id: int,
        conversation_key: Any,
        user_id: int | None,
        session_id: str | None,
        question: str,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        message_id: int | None,
    ) -> None:
        answer_fn = getattr(getattr(self, "openai", None), "answer_side_question", None)
        answer = ""
        if callable(answer_fn):
            try:
                raw_answer = await answer_fn(
                    chat_id=chat_id,
                    question=question,
                    user_id=user_id,
                    session_id=session_id,
                )
                if isinstance(raw_answer, str):
                    answer = raw_answer.strip()
            except Exception as exc:
                logger.warning(
                    "Side question handler failed for chat_id=%s: %s",
                    chat_id,
                    log_exception_shape(exc),
                )

        await self._deliver_side_answer(
            chat_id=chat_id,
            conversation_key=conversation_key,
            session_id=session_id,
            question=question,
            answer=answer,
            update=update,
            message_id=message_id,
            fail_text_key="chat_fail",
        )

    async def _deliver_side_answer(
        self,
        *,
        chat_id: int,
        conversation_key: Any,
        session_id: str | None,
        question: str,
        answer: str,
        update: Update,
        message_id: int | None,
        fail_text_key: str,
    ) -> None:
        """Отправляет ответ побочной ветки и откладывает его запись в историю до освобождения сессии."""
        target_message = getattr(update, "effective_message", None) or getattr(update, "message", None)
        thread_id = get_thread_id(update)
        if not answer:
            if target_message is not None:
                try:
                    await target_message.reply_text(
                        message_thread_id=thread_id,
                        reply_to_message_id=message_id,
                        text=localized_text(fail_text_key, self.config.get("bot_language", "en")),
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to send side question fallback reply for chat_id=%s: %s",
                        chat_id,
                        log_exception_shape(exc),
                    )
            return

        if target_message is not None:
            try:
                parts = render_markdown_message_entities(answer)
            except Exception:
                parts = [(chunk, None) for chunk in split_into_chunks(answer)]
            for index, (part_text, entities) in enumerate(parts):
                reply_id = message_id if index == 0 else None
                try:
                    if entities:
                        await target_message.reply_text(
                            message_thread_id=thread_id,
                            reply_to_message_id=reply_id,
                            text=part_text,
                            parse_mode=None,
                            entities=entities,
                        )
                    else:
                        await target_message.reply_text(
                            message_thread_id=thread_id,
                            reply_to_message_id=reply_id,
                            text=part_text,
                        )
                except Exception:
                    try:
                        await target_message.reply_text(
                            message_thread_id=thread_id,
                            reply_to_message_id=reply_id,
                            text=part_text,
                        )
                    except Exception as fallback_exc:
                        logger.warning(
                            "Failed to send side question reply for chat_id=%s: %s",
                            chat_id,
                            log_exception_shape(fallback_exc),
                        )

        await self._record_side_exchange(
            chat_id=chat_id,
            conversation_key=conversation_key,
            session_id=session_id,
            question=question,
            answer=answer,
            update=update,
        )

    async def _record_side_exchange(
        self,
        *,
        chat_id: int,
        conversation_key: Any,
        session_id: str | None,
        question: str,
        answer: str,
        update: Update,
    ) -> None:
        """Запись побочного обмена в историю — сразу, если сессия свободна, иначе после основной задачи."""
        append_fn = getattr(getattr(self, "openai", None), "append_side_exchange", None)
        if callable(append_fn):
            try:
                append_fn(chat_id, question, answer, session_id=session_id)
            except Exception as exc:
                logger.warning(
                    "Failed to append side exchange for chat_id=%s: %s",
                    chat_id,
                    log_exception_shape(exc),
                )

        try:
            conversation_lock = await self._get_conversation_lock(conversation_key)
            async with conversation_lock:
                await self._flush_side_exchanges(chat_id, session_id=session_id)
        except Exception as exc:
            logger.warning(
                "Failed to flush side exchanges after side question for chat_id=%s: %s",
                chat_id,
                log_exception_shape(exc),
            )
        finally:
            try:
                if not self._is_message_processing_locked(chat_id, update):
                    await self._flush_steering_to_buffer(chat_id)
            except Exception as exc:
                logger.warning(
                    "Failed to flush steering after side question for chat_id=%s: %s",
                    chat_id,
                    log_exception_shape(exc),
                )

    async def _handle_side_task(
        self,
        *,
        chat_id: int,
        conversation_key: Any,
        user_id: int | None,
        session_id: str | None,
        task: str,
        raw_text: str,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        message_id: int | None,
        message_timestamp: float | None,
    ) -> None:
        """Отдельная задача во время работы агента: исполнителя даёт плагин через слот `side_task`."""
        plugin_manager = getattr(getattr(self, "openai", None), "plugin_manager", None)
        runner = None
        collect_objects = getattr(plugin_manager, "collect_objects", None)
        if callable(collect_objects):
            payload = SideTaskPayload(
                chat_id=chat_id,
                user_id=user_id,
                session_id=session_id,
                message_id=message_id,
                task=task,
            )
            try:
                runners = await collect_objects("side_task", payload, user_id=user_id)
            except Exception as exc:
                logger.warning(
                    "Side task runner lookup failed for chat_id=%s: %s",
                    chat_id,
                    log_exception_shape(exc),
                )
                runners = []
            runner = next((item for item in runners if callable(item)), None)

        target_message = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if runner is None:
            # Исполнителя нет (плагин выключен или не разрешён в режиме) — обрабатываем как уточнение.
            async with self.buffer_lock:
                self._enqueue_steering_message(
                    chat_id=chat_id,
                    text=task,
                    raw_text=raw_text,
                    user_id=user_id,
                    session_id=session_id,
                    update=update,
                    context=context,
                    message_id=message_id,
                    message_timestamp=message_timestamp,
                    mode="steer",
                )
                still_running = self._is_message_processing_locked(chat_id, update)
            if not still_running:
                await self._flush_steering_to_buffer(chat_id)
            elif target_message is not None:
                await target_message.reply_text(
                    message_thread_id=get_thread_id(update),
                    reply_to_message_id=get_reply_to_message_id(self.config, update),
                    text=localized_text('steering_message_accepted', self.config['bot_language']),
                )
            return

        turn_id, _entry = self._register_active_turn(
            chat_id=chat_id,
            user_id=user_id,
            conversation_key=conversation_key,
            original_prompt=task,
            session_id=session_id,
            side_task=True,
        )
        # Пока отдельная задача работает, её сессию нельзя удалять — как и при основном запросе.
        self._remember_inflight_session(conversation_key, session_id)
        ack_message = None
        answer = ""
        files_response: dict[str, Any] | None = None
        try:
            if target_message is not None:
                try:
                    ack_message = await target_message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=message_id,
                        text=localized_text('side_task_started', self.config['bot_language']),
                        reply_markup=InlineKeyboardMarkup(
                            [[InlineKeyboardButton(text=localized_text("stop_button", self.config["bot_language"]), callback_data=f"stop_turn:{turn_id}")]]
                        ),
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to acknowledge side task for chat_id=%s: %s",
                        chat_id,
                        log_exception_shape(exc),
                    )
            user_settings_scope_async = getattr(plugin_manager, "user_settings_scope_async", None)
            if callable(user_settings_scope_async):
                async with user_settings_scope_async(user_id):
                    raw_answer = await runner()
            else:
                raw_answer = await runner()
            if isinstance(raw_answer, str):
                answer = raw_answer.strip()
            elif isinstance(raw_answer, dict) and is_direct_result(raw_answer):
                files_response = raw_answer
                answer = str(direct_result_payload(raw_answer).get("text") or "").strip()
        except asyncio.CancelledError:
            self._forget_inflight_session(conversation_key, session_id)
            await self._finish_side_task_ack(ack_message, stopped=True)
            raise
        except Exception as exc:
            logger.warning(
                "Side task failed for chat_id=%s: %s",
                chat_id,
                log_exception_shape(exc),
            )
        finally:
            self._unregister_active_turn(turn_id)

        try:
            await self._finish_side_task_ack(ack_message, stopped=False)
            if files_response is not None and await self._send_side_task_files(
                files_response,
                chat_id=chat_id,
                conversation_key=conversation_key,
                user_id=user_id,
                session_id=session_id,
                task=task,
                answer=answer,
                update=update,
                context=context,
                message_id=message_id,
            ):
                return
            await self._deliver_side_answer(
                chat_id=chat_id,
                conversation_key=conversation_key,
                session_id=session_id,
                question=task,
                answer=answer,
                update=update,
                message_id=message_id,
                fail_text_key="side_task_failed",
            )
        finally:
            self._forget_inflight_session(conversation_key, session_id)

    async def _send_side_task_files(
        self,
        response: dict[str, Any],
        *,
        chat_id: int,
        conversation_key: Any,
        user_id: int | None,
        session_id: str | None,
        task: str,
        answer: str,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        message_id: int | None,
    ) -> bool:
        """Отправляет файлы отдельной задачи как фоновый результат: с регистрацией в сессии (F#).

        False — отправить не удалось, вызывающий отправит хотя бы текст.
        """
        try:
            await send_agent_response(
                context.bot,
                chat_id=chat_id,
                response=response,
                reply_to_message_id=message_id,
                message_thread_id=get_thread_id(update),
                config=self.config,
                db=getattr(self, "db", None),
                session_id=session_id,
                user_id=user_id,
                storage_root=self._storage_root(),
            )
        except Exception as exc:
            logger.warning(
                "Failed to deliver side task files for chat_id=%s: %s",
                chat_id,
                log_exception_shape(exc),
            )
            return False
        # В историю — текст и ссылки на файлы сессии, как для изображений в ответе: «[имя: F1]».
        references = []
        for artifact in direct_result_payload(response).get("artifacts") or []:
            if not isinstance(artifact, dict):
                continue
            name = os.path.basename(str(artifact.get("value") or "")) or "file"
            short_id = artifact.get("session_file_short_id")
            references.append(f"[{name}: {short_id}]" if short_id else f"[{name}]")
        history_answer = "\n\n".join(part for part in (answer, "\n".join(references)) if part)
        await self._record_side_exchange(
            chat_id=chat_id,
            conversation_key=conversation_key,
            session_id=session_id,
            question=task,
            answer=history_answer,
            update=update,
        )
        return True

    async def _finish_side_task_ack(self, ack_message: Any, *, stopped: bool) -> None:
        """Убирает кнопку «Стоп» с подтверждения отдельной задачи; при остановке меняет текст."""
        if ack_message is None:
            return
        try:
            if stopped:
                await ack_message.edit_text(
                    text=localized_text('side_task_stopped', self.config['bot_language']),
                    reply_markup=None,
                )
            else:
                await ack_message.edit_reply_markup(reply_markup=None)
        except Exception as exc:
            if not str(exc).startswith("Message is not modified"):
                logger.warning("Failed to update side task status message error=%s", log_exception_shape(exc))
