from __future__ import annotations

import asyncio
from contextvars import ContextVar
import itertools
import json
import logging
import os
import io
import base64
import re
import sys
import time
from pathlib import Path
from PIL import Image, ImageOps
from typing import Any, cast
import uuid

import telegram
import telegramify_markdown
from telegram import (
    ChatMember,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    Update,
    User,
    constants,
)
from telegram.ext import CallbackContext, ContextTypes
from .i18n import localized_text

from .artifact_paths import is_deliverable, is_protected_path, is_session_file_path
from .chat_response_utils import strip_pua_citation_markers
from .usage_tracker import UsageTracker
from .pricing import resolve_chat_cost
from .html_utils import HTMLVisualizer
from .tool_result import direct_result_payload
from .telegram_rich import (
    MAX_RICH_MARKDOWN_BYTES,
    rich_markdown_fits,
    rich_messages_enabled,
    rich_messages_required,
    send_rich_markdown,
)

_GROUP_MEMBERSHIP_CACHE: dict[tuple[int, str], tuple[float, bool]] = {}
_GROUP_MEMBERSHIP_CACHE_TTL_SECONDS = 60.0


def log_value_shape(value, *, key=None, max_depth: int = 3):
    return value


def log_json_shape(value, *, max_depth: int = 3) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def log_exception_shape(exc: BaseException) -> str:
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def message_text(message: Message) -> str:
    """
    Returns the text of a message without its initial bot command.
    """
    message_txt = message.text
    if message_txt is None:
        return ''

    for entity, text in message.parse_entities([MessageEntity.BOT_COMMAND]).items():
        if entity.offset == 0:
            return message_txt[len(text):].strip()
    return message_txt

async def is_user_in_group(update: Update, context: CallbackContext, user_id: int) -> bool:
    """
    Checks if user_id is a member of the group
    """
    try:
        chat = update.effective_chat
        if chat is None and update.callback_query and update.callback_query.message:
            chat = getattr(update.callback_query.message, "chat", None)
        if chat is None and update.message:
            chat = getattr(update.message, "chat", None)
        if chat is None:
            return False
        now = time.monotonic()
        cache_key = (chat.id, str(user_id))
        cached = _GROUP_MEMBERSHIP_CACHE.get(cache_key)
        if cached is not None:
            expires_at, allowed = cached
            if expires_at > now:
                return allowed
        chat_member = await context.bot.get_chat_member(chat.id, user_id)
        allowed = chat_member.status in [ChatMember.OWNER, ChatMember.ADMINISTRATOR, ChatMember.MEMBER]
        _GROUP_MEMBERSHIP_CACHE[cache_key] = (
            now + _GROUP_MEMBERSHIP_CACHE_TTL_SECONDS,
            allowed,
        )
        return allowed
    except telegram.error.BadRequest as e:
        if str(e) == "User not found":
            if 'cache_key' in locals():
                _GROUP_MEMBERSHIP_CACHE[cache_key] = (
                    time.monotonic() + _GROUP_MEMBERSHIP_CACHE_TTL_SECONDS,
                    False,
                )
            return False
        else:
            raise e
    except Exception as e:
        raise e

def get_thread_id(update: Update) -> int | None:
    """
    Gets the message thread id for the update, if any
    """
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if getattr(message, "is_topic_message", False):
        return message.message_thread_id
    return None


def _read_file_bytes(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()

_PLAN_STATUS_ICONS = {
    "pending": "⏳",
    "in_progress": "🔄",
    "completed": "✅",
    "cancelled": "⛔",
}


_SUPPRESS_BUSY_STATUS_REPOSITION: ContextVar[bool] = ContextVar(
    "suppress_busy_status_reposition",
    default=False,
)


def is_busy_status_send_suppressed() -> bool:
    """Return True while BusyStatusMessage is sending its own status message."""
    return bool(_SUPPRESS_BUSY_STATUS_REPOSITION.get())


class BusyStatusMessage:
    """
    Maintains a temporary progress message for long-running chat responses.
    If a plan_provider is supplied, the message also lists current plan steps
    with their statuses so the user can see real-time agent progress.
    """

    def __init__(
        self,
        update: Update,
        context: CallbackContext,
        description: str,
        *,
        config: dict | None = None,
        interval: float = 30.0,
        plan_provider=None,
        queue_provider=None,
        tool_active_provider=None,
        reply_markup: InlineKeyboardMarkup | None = None,
        stop_callback_data: str | None = None,
        stop_button_text: str | None = None,
        repost_debounce: float = 0.4,
        on_start=None,
        on_stop=None,
    ):
        self.update = update
        self.context = context
        self.description = description
        self.config = config
        self.interval = interval
        self.plan_provider = plan_provider
        self.queue_provider = queue_provider
        self.tool_active_provider = tool_active_provider
        if reply_markup is not None:
            self._reply_markup: InlineKeyboardMarkup | None = reply_markup
        elif stop_callback_data:
            self._reply_markup = InlineKeyboardMarkup(
                [[InlineKeyboardButton(text=stop_button_text or localized_text("stop_button", (config or {}).get("bot_language", "en")), callback_data=stop_callback_data)]]
            )
        else:
            self._reply_markup = None
        self.repost_debounce = max(0.0, float(repost_debounce))
        self._on_start = on_start
        self._on_stop = on_stop
        self.message: Message | None = None
        self._started_at = time.monotonic()
        self._task = None
        self._stopped = False
        self._last_text: str | None = None
        self._bump_event = asyncio.Event()
        self._bump_requested_at: float | None = None
        self._repositioning = False
        self._registered = False

    def _notify_stopped(self) -> None:
        if self._registered:
            self._registered = False
            if callable(self._on_stop):
                try:
                    self._on_stop(self)
                except Exception:
                    pass

    def request_reposition(self) -> None:
        """Schedule deleting and re-sending the status message at the bottom of the chat."""
        if self._stopped:
            return
        if self.message is None and not self._repositioning:
            return
        self._bump_requested_at = time.monotonic()
        self._bump_event.set()

    async def start(self):
        if self._task is not None:
            return self

        if not self._registered and callable(self._on_start):
            self._registered = True
            try:
                self._on_start(self)
            except Exception:
                self._registered = False

        application = getattr(self.context, "application", None)
        create_task = getattr(application, "create_task", None)
        if create_task is not None:
            self._task = create_task(self._run(), update=self.update)
        else:
            self._task = asyncio.create_task(self._run())
        return self

    def detach_message(self) -> None:
        """Stop managing the Telegram message (e.g. after external edit on user stop)."""
        self._stopped = True
        self._bump_requested_at = None
        self.message = None
        self._notify_stopped()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def _delete_message(self, message: Message) -> None:
        try:
            await message.delete()
        except Exception as e:
            logging.warning("Failed to delete busy status message error=%s", log_exception_shape(e))
            if self._reply_markup is not None:
                try:
                    await message.edit_reply_markup(reply_markup=None)
                except Exception:
                    pass

    async def stop(self, *, final_text: str | None = None):
        self._stopped = True
        self._bump_requested_at = None
        self._notify_stopped()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self.message is not None:
            message = self.message
            self.message = None
            if final_text is not None:
                try:
                    await message.edit_text(text=final_text, reply_markup=None)
                except telegram.error.BadRequest as e:
                    if not str(e).startswith("Message is not modified"):
                        logging.warning(
                            "Failed to edit busy status message on stop error=%s",
                            log_exception_shape(e),
                        )
                except Exception as e:
                    logging.warning(
                        "Failed to edit busy status message on stop error=%s",
                        log_exception_shape(e),
                    )
                return
            await self._delete_message(message)

    async def finish(self, *, final_text: str | None = None):
        await self.stop(final_text=final_text)

    async def _run(self):
        try:
            while not self._stopped:
                if self.message is None:
                    if not await self._send():
                        return
                elif self._bump_requested_at is not None:
                    while not self._stopped and self._bump_requested_at is not None:
                        remaining = (self._bump_requested_at + self.repost_debounce) - time.monotonic()
                        if remaining <= 0:
                            break
                        self._bump_event.clear()
                        try:
                            await asyncio.wait_for(self._bump_event.wait(), timeout=remaining)
                        except asyncio.TimeoutError:
                            pass
                    if self._stopped:
                        return
                    self._bump_requested_at = None
                    self._bump_event.clear()
                    if not await self._reposition():
                        return
                else:
                    await self._edit()

                if self._stopped:
                    return
                self._bump_event.clear()
                if self._bump_requested_at is not None:
                    continue
                try:
                    await asyncio.wait_for(self._bump_event.wait(), timeout=self.interval)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            self._notify_stopped()

    async def _reposition(self) -> bool:
        old_message = self.message
        if old_message is None:
            return await self._send()
        self._repositioning = True
        try:
            await self._delete_message(old_message)
            if self.message is old_message:
                self.message = None
            self._last_text = None
            if self._stopped:
                return False
            return await self._send()
        finally:
            self._repositioning = False

    async def _send(self) -> bool:
        if not self.update.effective_message:
            return False
        try:
            text = await self._text()
            kwargs: dict[str, Any] = {
                "message_thread_id": get_thread_id(self.update),
                "reply_to_message_id": (
                    get_reply_to_message_id(self.config, self.update)
                    if self.config is not None else None
                ),
                "text": text,
            }
            if self._reply_markup is not None:
                kwargs["reply_markup"] = self._reply_markup
            token = _SUPPRESS_BUSY_STATUS_REPOSITION.set(True)
            try:
                self.message = await self.update.effective_message.reply_text(**kwargs)
            finally:
                _SUPPRESS_BUSY_STATUS_REPOSITION.reset(token)
            self._last_text = text
            return True
        except Exception as e:
            logging.warning("Failed to send busy status message error=%s", log_exception_shape(e))
            return False

    async def _edit(self):
        if self.message is None:
            return
        text = await self._text()
        if text == self._last_text:
            return
        try:
            kwargs: dict[str, Any] = {"text": text}
            if self._reply_markup is not None:
                kwargs["reply_markup"] = self._reply_markup
            await self.message.edit_text(**kwargs)
            self._last_text = text
        except telegram.error.BadRequest as e:
            if str(e).startswith("Message is not modified"):
                self._last_text = text
                return
            logging.warning("Failed to edit busy status message error=%s", log_exception_shape(e))
        except Exception as e:
            logging.warning("Failed to edit busy status message error=%s", log_exception_shape(e))

    async def _text(self) -> str:
        elapsed_seconds = max(0, int(time.monotonic() - self._started_at))
        minutes, seconds = divmod(elapsed_seconds, 60)
        bot_language = (self.config or {}).get("bot_language", "en")
        elapsed_label = localized_text("busy_status_elapsed", bot_language)
        tasks = await self._fetch_plan_tasks()
        compact_step, plan_lines = self._format_plan_progress(tasks)
        if compact_step:
            header = f"{compact_step}\n{elapsed_label}: {minutes:02d}:{seconds:02d}"
        else:
            description = (localized_text("busy_status_tool", bot_language)
                           if self.tool_active_provider and self.tool_active_provider() else self.description)
            header = f"{description}\n{elapsed_label}: {minutes:02d}:{seconds:02d}"
        count = self.queue_provider() if self.queue_provider else 0
        if count:
            header += "\n" + localized_text("busy_queue_count", bot_language).format(count=count)
        if not plan_lines:
            return header
        return header + f"\n\n📋 {localized_text('busy_status_plan', bot_language)}:\n" + "\n".join(plan_lines)

    async def _fetch_plan_tasks(self) -> list[dict]:
        provider = self.plan_provider
        if not callable(provider):
            return []
        try:
            # Провайдер плана читает SQLite синхронно — не блокируем event loop
            raw_tasks = await asyncio.to_thread(provider) or []
        except Exception as exc:
            logging.debug("plan_provider raised error=%s", log_exception_shape(exc))
            return []
        return [
            task for task in raw_tasks
            if isinstance(task, dict) and str(task.get("content") or "").strip()
        ]

    @staticmethod
    def _format_plan_progress(tasks: list[dict]) -> tuple[str | None, list[str]]:
        if not tasks:
            return None, []
        lines: list[str] = []
        completed_count = 0
        active_content: str | None = None
        first_pending_content: str | None = None
        for task in tasks:
            status = str(task.get("status") or "pending")
            icon = _PLAN_STATUS_ICONS.get(status, "•")
            content = str(task.get("content") or "").strip()
            if status == "completed":
                completed_count += 1
            elif status == "in_progress" and active_content is None:
                active_content = content
            elif status == "pending" and first_pending_content is None:
                first_pending_content = content
            task_id = str(task.get("id") or "").strip()
            prefix = f"{icon} {task_id}. " if task_id else f"{icon} "
            lines.append(prefix + content)

        total = len(tasks)
        title = active_content or first_pending_content
        if title:
            short_title = title if len(title) <= 80 else title[:79].rstrip()
            suffix = "" if short_title.endswith(("…", "...")) else "…"
            step_num = min(completed_count + 1, total)
            compact_step = f"⏳ Шаг {step_num}/{total}: {short_title}{suffix}"
        else:
            compact_step = f"✅ Шаг {completed_count}/{total}"
        return compact_step, lines

    async def _plan_lines(self) -> list[str]:
        tasks = await self._fetch_plan_tasks()
        _, lines = self._format_plan_progress(tasks)
        return lines

def get_stream_cutoff_values(update: Update, content: str) -> int:
    """
    Gets the stream cutoff values for the message length
    """
    if is_group_chat(update):
        # group chats have stricter flood limits
        return 180 if len(content) > 1000 else 120 if len(content) > 200 \
            else 90 if len(content) > 50 else 50
    return 90 if len(content) > 1000 else 45 if len(content) > 200 \
        else 25 if len(content) > 50 else 15

def is_group_chat(update: Update) -> bool:
    """
    Checks if the message was sent from a group chat
    """
    if not update.effective_chat:
        return False
    return update.effective_chat.type in [
        constants.ChatType.GROUP,
        constants.ChatType.SUPERGROUP
    ]

def _utf16_len(s: str) -> int:
    """Returns the number of UTF-16 code units in s (Telegram's character counting unit)."""
    return len(s.encode('utf-16-le')) // 2


def split_into_chunks(text: str, chunk_size: int = 4096) -> list[str]:
    """Split text by UTF-16 length, reopening Markdown across boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if _utf16_len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    current = ""
    current_len = 0
    prefix_only = False
    stack: list[str] = []
    index = 0

    def opening(markers: list[str]) -> str:
        return "".join("```\n" if marker == "```" else marker for marker in markers)

    def closing(markers: list[str], content: str) -> str:
        suffix = ""
        for marker in reversed(markers):
            if marker == "```":
                suffix += ("" if (content + suffix).endswith("\n") else "\n") + marker
            else:
                suffix += marker
        return suffix

    while index < len(text):
        if current and not stack and index > 0 and text[index - 1] == "\n":
            line_end = text.find("\n", index)
            line = text[index:line_end if line_end >= 0 else len(text)]
            line_len = _utf16_len(line)
            if current_len + line_len > chunk_size:
                chunks.append(current)
                current = ""
                current_len = 0
                prefix_only = False
        marker = None
        next_stack = stack.copy()
        fence = text.startswith("```", index) and (index == 0 or text[index - 1] == "\n")
        if fence and chunk_size >= 8:
            if stack and stack[-1] == "```":
                marker = "```"
                next_stack.pop()
            elif "```" not in stack:
                marker = "```"
                next_stack.append(marker)
        elif chunk_size >= 8 and "```" not in stack and text[index] in "*_`":
            ch = text[index]
            intraword = ch == "_" and index > 0 and index + 1 < len(text) and text[index - 1].isalnum() and text[index + 1].isalnum()
            if not intraword and not text.startswith("```", index):
                candidate = ch * (2 if text.startswith(ch * 2, index) else 1)
                if stack and stack[-1] == candidate:
                    marker = candidate
                    next_stack.pop()
                elif text.find(candidate, index + len(candidate)) >= 0:
                    if _utf16_len(opening(stack) + candidate + closing(stack + [candidate], candidate)) < chunk_size:
                        marker = candidate
                        next_stack.append(marker)
        token = marker or text[index]
        token_len = _utf16_len(token)
        if token_len > chunk_size:
            raise ValueError("chunk_size is too small for a character")
        trial = current + token
        if current_len + token_len + _utf16_len(closing(next_stack, trial)) > chunk_size:
            if current and current != opening(stack):
                chunks.append(current + closing(stack, current))
                current = opening(stack)
                current_len = _utf16_len(current)
                prefix_only = bool(current)
                continue
            # A very small limit cannot accommodate formatting wrappers.
            if current and not prefix_only:
                chunks.append(current)
            stack.clear()
            current = ""
            current_len = 0
            prefix_only = False
            continue
        current = trial
        current_len += token_len
        prefix_only = False
        stack = next_stack
        index += len(token)
    if current:
        chunks.append(current + closing(stack, current))
    return chunks

def render_markdown_message_entities(markdown_text: str, max_utf16_len: int = 4096) -> list[tuple[str, list[MessageEntity]]]:
    """
    Converts Markdown to Telegram text/entities chunks without parse_mode.
    """
    text, raw_entities = telegramify_markdown.convert(markdown_text)
    chunks = telegramify_markdown.split_entities(text, raw_entities, max_utf16_len)
    return [
        (chunk_text, [MessageEntity(**entity.to_dict()) for entity in chunk_entities])
        for chunk_text, chunk_entities in chunks
    ]


def looks_like_markdown_table(text: str) -> bool:
    lines = [line.strip() for line in str(text or "").splitlines()]
    for index in range(len(lines) - 1):
        header = lines[index]
        separator = lines[index + 1]
        if "|" not in header or "|" not in separator:
            continue
        cells = [cell.strip() for cell in separator.strip("|").split("|")]
        if len(cells) < 2:
            continue
        if all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells):
            return True
    return False


def should_send_text_as_file(text: str, chunks: list[str] | None = None, *, force_html_file: bool = False) -> bool:
    chunks = chunks if chunks is not None else split_into_chunks(text)
    return (
        len(chunks) > 3
        or (len(chunks) > 1 and '```' in str(text or ""))
        or (force_html_file and len(chunks) > 1)
        or (looks_like_markdown_table(text) and (len(chunks) > 1 or len(str(text or "")) > 1500))
    )


def _message_bot(message):
    get_bot = getattr(message, "get_bot", None)
    if callable(get_bot):
        try:
            return get_bot()
        except Exception as exc:
            logging.debug("Could not resolve message bot for rich delivery error=%s", log_exception_shape(exc))
    return getattr(message, "bot", None)


async def try_send_rich_markdown_response(
    config: dict | None,
    *,
    bot=None,
    message=None,
    chat_id: int | str | None = None,
    text: str,
    reply_to_message_id: int | None = None,
    message_thread_id: int | None = None,
    fallback_label: str = "telegram response",
):
    if not rich_messages_enabled(config):
        return []

    text = str(text or "")
    required = rich_messages_required(config)
    if not rich_markdown_fits(text):
        error: Exception = ValueError(
            "Telegram rich markdown exceeds "
            f"{MAX_RICH_MARKDOWN_BYTES} bytes"
        )
        if required:
            raise error
        logging.warning(
            "Telegram rich delivery skipped; falling back to legacy delivery "
            "label=%s text_bytes=%s limit=%s",
            fallback_label,
            len(text.encode("utf-8")),
            MAX_RICH_MARKDOWN_BYTES,
        )
        return []

    if bot is None and message is not None:
        bot = _message_bot(message)
    if chat_id is None and message is not None:
        chat_id = getattr(message, "chat_id", None)
    if bot is None or chat_id is None:
        error = RuntimeError("Telegram rich delivery requires bot and chat_id")
        if required:
            raise error
        logging.warning(
            "Telegram rich delivery unavailable; falling back to legacy delivery "
            "label=%s bot_available=%s chat_id_available=%s",
            fallback_label,
            bot is not None,
            chat_id is not None,
        )
        return []

    try:
        sent_message = await send_rich_markdown(
            bot,
            chat_id=chat_id,
            markdown=text,
            message_thread_id=message_thread_id,
            reply_to_message_id=reply_to_message_id,
        )
        return [sent_message]
    except Exception as exc:
        if required:
            raise
        logging.warning(
            "Telegram rich delivery failed; falling back to legacy delivery "
            "label=%s error=%s text_chars=%s",
            fallback_label,
            log_exception_shape(exc),
            len(text),
        )
        return []


async def wrap_with_indicator(update: Update, context: CallbackContext, coroutine,
                            chat_action: constants.ChatAction | str = "", is_inline=False):
    """
    Wraps a coroutine while repeatedly sending a chat action to the user.
    """
    task = context.application.create_task(coroutine(), update=update)
    try:
        # Keep long-running model/tool requests alive while still bounding stuck tasks.
        async with asyncio.timeout(4000):
            while not task.done():
                if not is_inline:
                    try:
                        assert update.effective_chat is not None
                        await update.effective_chat.send_action(
                            chat_action,
                            message_thread_id=get_thread_id(update)
                        )
                    except Exception as e:
                        logging.warning("Error sending chat action error=%s", log_exception_shape(e))
                try:
                    await asyncio.wait_for(asyncio.shield(task), 4.5)
                except asyncio.TimeoutError:
                    pass
                except Exception as e:
                    logging.error("Error in wrap_with_indicator error=%s", type(e).__name__)
                    break
            
            return await task
    except asyncio.CancelledError:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        raise
    except asyncio.TimeoutError as exc:
        task.cancel()
        raise telegram.error.TimedOut("Operation timed out") from exc
    except Exception as e:
        task.cancel()
        raise e
    
async def edit_message_with_retry(context: ContextTypes.DEFAULT_TYPE, chat_id: int | None,
                                  message_id: str, text: str, markdown: bool = True, is_inline: bool = False):
    """
    Edit a message with retry logic in case of failure (e.g. broken markdown)
    :param context: The context to use
    :param chat_id: The chat id to edit the message in
    :param message_id: The message id to edit
    :param text: The text to edit the message with
    :param markdown: Whether to render Markdown formatting
    :param is_inline: Whether the message to edit is an inline message
    :return: None
    """
    try:
        entities = None
        text_to_send = text
        if markdown:
            safe_text = text
            if _utf16_len(text) > 4096:
                logging.warning(
                    'edit_message_with_retry: text exceeds 4096 UTF-16 units (%d), truncating',
                    _utf16_len(text),
                )
                # Truncate by accumulating characters until we reach the limit
                buf = ""
                buf_len = 0
                for ch in text:
                    ch_len = _utf16_len(ch)
                    if buf_len + ch_len > 4096:
                        break
                    buf += ch
                    buf_len += ch_len
                safe_text = buf
            parts = render_markdown_message_entities(safe_text)
            if parts:
                text_to_send, entities = parts[0]

        await context.bot.edit_message_text(
            chat_id=chat_id,
            message_id=int(message_id) if not is_inline else None,
            inline_message_id=message_id if is_inline else None,
            text=text_to_send,
            parse_mode=None,
            entities=entities,
        )
    except telegram.error.BadRequest as e:
        if str(e).startswith("Message is not modified"):
            return
        try:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=int(message_id) if not is_inline else None,
                inline_message_id=message_id if is_inline else None,
                text=text,
            )
        except Exception as e:
            logging.warning("Failed to edit message error=%s", log_exception_shape(e))
            raise e

    except Exception as e:
        logging.warning("Failed to edit message error=%s", log_exception_shape(e))
        raise e

async def error_handler(_: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handles errors in the telegram-python-bot library.
    """
    logging.error("Exception while handling an update error=%s", type(context.error).__name__)

async def is_allowed(config, update: Update, context: CallbackContext, is_inline=False) -> bool:
    """
    Checks if the user is allowed to use the bot.
    """
    if config['allowed_user_ids'] == '*':
        return True

    if is_inline and update.inline_query:
        user: User | None = update.inline_query.from_user
    elif update.callback_query:
        user = update.callback_query.from_user
    elif update.message:
        user = update.message.from_user
    else:
        user = update.effective_user
    user_id = user.id if user else None
    if user_id is None:
        return False
    if is_admin(config, user_id):
        return True
    name = user.name if user else "unknown"
    allowed_user_ids = [x.strip() for x in config['allowed_user_ids'].split(',') if x.strip()]
    # Check if user is allowed
    if str(user_id) in allowed_user_ids:
        return True
    # Check if it's a group a chat with at least one authorized member
    if (not is_inline and is_group_chat(update)
            and config.get('allow_group_members_via_authorized_user', True)):
        admin_user_ids = [x.strip() for x in config['admin_user_ids'].split(',') if x.strip()]
        for candidate_id in itertools.chain(allowed_user_ids, admin_user_ids):
            if await is_user_in_group(update, context, candidate_id):
                logging.info(f'{candidate_id} is a member. Allowing group chat message...')
                return True
        logging.info(f'Group chat messages from user {name} '
                     f'(id: {user_id}) are not allowed')
    return False

def is_admin(config, user_id: int, log_no_admin=False) -> bool:
    """
    Checks if the user is the admin of the bot.
    The first user in the user list is the admin.
    """
    if config['admin_user_ids'] == '-':
        if log_no_admin:
            logging.info('No admin user defined.')
        return False

    admin_user_ids = [x.strip() for x in config['admin_user_ids'].split(',') if x.strip()]

    # Check if user is in the admin user list
    if str(user_id) in admin_user_ids:
        return True

    return False

def _is_guest(config, user_id):
    allowed = config['allowed_user_ids']
    return (allowed != '*' and str(user_id) not in [x.strip() for x in allowed.split(',') if x.strip()]
            and not is_admin({'admin_user_ids': config.get('admin_user_ids', '-')}, user_id))

def get_user_budget(config, user_id) -> float | None:
    """
    Get the user's budget based on their user ID and the bot configuration.
    :param config: The bot configuration object
    :param user_id: User id
    :return: The user's budget as a float, or None if the user is not found in the allowed user list
    """

    if _is_guest(config, user_id):
        return None

    # no budget restrictions for admins and '*'-budget lists
    if is_admin(config, user_id) or config['user_budgets'] == '*':
        return float('inf')

    user_budgets = [x.strip() for x in config['user_budgets'].split(',') if x.strip()]
    if config['allowed_user_ids'] == '*':
        # same budget for all users, use value in first position of budget list
        if len(user_budgets) > 1:
            logging.warning('multiple values for budgets set with unrestricted user list '
                            'only the first value is used as budget for everyone.')
        return float(user_budgets[0]) if user_budgets else 0.0

    allowed_user_ids = [x.strip() for x in config['allowed_user_ids'].split(',') if x.strip()]
    if str(user_id) in allowed_user_ids:
        user_index = allowed_user_ids.index(str(user_id))
        if len(user_budgets) <= user_index:
            logging.warning(f'No budget set for user id: {user_id}. Budget list shorter than user list.')
            return 0.0
        return float(user_budgets[user_index])
    return None

def get_remaining_budget(config, usage, update: Update, is_inline=False) -> float:
    """
    Calculate the remaining budget for a user based on their current usage.
    :param config: The bot configuration object
    :param usage: The usage tracker object
    :param update: Telegram update object
    :param is_inline: Boolean flag for inline queries
    :return: The remaining budget for the user as a float
    """
    # Mapping of budget period to cost period
    budget_cost_map = {
        "monthly": "cost_month",
        "weekly": "cost_week",
        "daily": "cost_today",
        "all-time": "cost_all_time",
        "total": "cost_all_time",
    }

    if is_inline and update.inline_query:
        user: User | None = update.inline_query.from_user
    elif update.callback_query:
        user = update.callback_query.from_user
    elif update.message:
        user = update.message.from_user
    else:
        user = update.effective_user
    user_id = user.id if user else None
    name = user.name if user else "unknown"
    if user_id is None:
        return 0.0
    if user_id not in usage:
        usage[user_id] = make_usage_tracker(config, user_id, name)

    # Get budget for users
    user_budget = get_user_budget(config, user_id)
    budget_period = config['budget_period']
    if user_budget is not None:
        cost = usage[user_id].get_current_cost()[budget_cost_map.get(budget_period, "cost_month")]
        return user_budget - cost

    # Get budget for guests
    if 'guests' not in usage:
        usage['guests'] = make_usage_tracker(config, 'guests', 'all guest users in group chats')
    cost = usage['guests'].get_current_cost()[budget_cost_map.get(budget_period, "cost_month")]
    return config['guest_budget'] - cost

def is_within_budget(config, usage, update: Update, is_inline=False) -> bool:
    """
    Checks if the user reached their usage limit.
    Initializes UsageTracker for user and guest when needed.
    :param config: The bot configuration object
    :param usage: The usage tracker object
    :param update: Telegram update object
    :param is_inline: Boolean flag for inline queries
    :return: Boolean indicating if the user has a positive budget
    """
    # Инициализация UsageTracker и расчет остатка бюджета выполняются внутри get_remaining_budget
    remaining_budget = get_remaining_budget(config, usage, update, is_inline=is_inline)
    return remaining_budget > 0

# Mapping of budget period to cost period, shared by get_remaining_budget_async
# (kept alongside the sync version's identical inline dict, see T14 plan).
_BUDGET_COST_MAP = {
    "monthly": "cost_month",
    "weekly": "cost_week",
    "daily": "cost_today",
    "all-time": "cost_all_time",
    "total": "cost_all_time",
}

def _budget_user_and_name(update: Update, is_inline: bool):
    if is_inline and update.inline_query:
        user: User | None = update.inline_query.from_user
    elif update.callback_query:
        user = update.callback_query.from_user
    elif update.message:
        user = update.message.from_user
    else:
        user = update.effective_user
    return (user.id if user else None), (user.name if user else "unknown")

async def get_remaining_budget_async(config, usage, update: Update, is_inline=False, current_cost=None) -> float:
    user_id, name = _budget_user_and_name(update, is_inline)
    return await get_remaining_budget_for_user_async(config, usage, user_id, name, current_cost=current_cost)

async def get_remaining_budget_for_user_async(config, usage, user_id, name="unknown", current_cost=None) -> float:
    if user_id is None:
        return 0.0
    user_tracker = usage.get(user_id)
    if user_tracker is None:
        created = await asyncio.to_thread(make_usage_tracker, config, user_id, name)
        user_tracker = usage.get(user_id)
        if user_tracker is None:
            usage[user_id] = created
            user_tracker = created

    user_budget = get_user_budget(config, user_id)
    budget_period = config['budget_period']
    if user_budget is not None:
        if current_cost is None:
            current_cost = await user_tracker.get_current_cost_async()
        return user_budget - current_cost[_BUDGET_COST_MAP.get(budget_period, "cost_month")]

    guest_tracker = usage.get('guests')
    if guest_tracker is None:
        created_guest = await asyncio.to_thread(
            make_usage_tracker, config, 'guests', 'all guest users in group chats'
        )
        guest_tracker = usage.get('guests')
        if guest_tracker is None:
            usage['guests'] = created_guest
            guest_tracker = created_guest
    current_cost = await guest_tracker.get_current_cost_async()
    return config['guest_budget'] - current_cost[_BUDGET_COST_MAP.get(budget_period, "cost_month")]

async def is_within_budget_async(config, usage, update: Update, is_inline=False) -> bool:
    remaining_budget = await get_remaining_budget_async(config, usage, update, is_inline=is_inline)
    return remaining_budget > 0

def make_usage_tracker(config, user_id, user_name, logs_dir="usage_logs"):
    """
    Construct a UsageTracker pre-loaded with the prices from `config`, so that
    subsequent add_* calls do not need to re-pass them.
    """
    return UsageTracker(
        user_id, user_name, logs_dir,
        token_price=config.get('token_price'),
        image_prices=config.get('image_prices'),
        vision_token_price=config.get('vision_token_price'),
        tts_prices=config.get('tts_prices'),
        transcription_price=config.get('transcription_price'),
        history_days=config.get('usage_retention_days'),
    )

def _charge_user_and_guest(usage, config, user_id, charge_fn):
    if user_id not in usage:
        logging.warning(f'No UsageTracker for user_id={user_id}; skipping charge.')
        return False
    try:
        charge_fn(usage[user_id])
        if _is_guest(config, user_id) and 'guests' in usage:
            charge_fn(usage['guests'])
        return True
    except Exception as e:
        logging.warning("Failed to record usage error=%s", log_exception_shape(e))
        return False

async def _charge_user_and_guest_async(usage, config, user_id, charge_fn_async):
    if user_id not in usage:
        logging.warning(f'No UsageTracker for user_id={user_id}; skipping charge.')
        return False
    try:
        await charge_fn_async(usage[user_id])
        if _is_guest(config, user_id) and 'guests' in usage:
            await charge_fn_async(usage['guests'])
        return True
    except Exception as e:
        logging.warning("Failed to record usage error=%s", log_exception_shape(e))
        return False

def _positive_int_usage(value, label):
    if isinstance(value, bool):
        logging.warning(f'Invalid {label}; not adding request to usage tracker.')
        return None
    try:
        value = int(value)
    except (TypeError, ValueError):
        logging.warning(f'Invalid {label}; not adding request to usage tracker.')
        return None
    if value <= 0:
        logging.warning(f'No {label} used. Not adding request to usage tracker.')
        return None
    return value

# Legacy per-model-price fallback is expected and logged, but must not spam
# the log on every message -- one warning per model per process.
_LEGACY_TOKEN_PRICE_FALLBACK_WARNED_MODELS: set = set()

def _resolve_chat_token_charge(config, model, used_tokens, prompt_tokens, completion_tokens, *, source: str | None = None):
    """Ценовая логика record_chat_tokens без обращения к трекеру -- общая
    для sync- и async-версии, чтобы не дублировать (в т.ч. мутацию
    _LEGACY_TOKEN_PRICE_FALLBACK_WARNED_MODELS)."""
    cost, price_source = resolve_chat_cost(
        model=model,
        total_tokens=used_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        fallback_price_per_1k=config.get('token_price'),
        table=config.get('model_token_prices') or {},
    )
    if price_source == 'legacy_fallback' and model not in _LEGACY_TOKEN_PRICE_FALLBACK_WARNED_MODELS:
        _LEGACY_TOKEN_PRICE_FALLBACK_WARNED_MODELS.add(model)
        logging.warning(
            'No per-model price configured for model=%s; falling back to legacy '
            'TOKEN_PRICE=%s for chat token cost',
            model, config.get('token_price'),
        )
    metadata = {
        'model': model,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'price_source': price_source,
    }
    if source:
        metadata['source'] = source
    return cost, metadata

def record_chat_tokens(usage, config, user_id, used_tokens, *, model=None,
                        prompt_tokens=None, completion_tokens=None, source: str | None = None):
    used_tokens = _positive_int_usage(used_tokens, 'chat tokens')
    if used_tokens is None:
        return False
    cost, metadata = _resolve_chat_token_charge(
        config, model, used_tokens, prompt_tokens, completion_tokens, source=source,
    )
    return _charge_user_and_guest(
        usage, config, user_id,
        lambda t: t.add_chat_tokens(used_tokens, cost=cost, metadata=metadata),
    )

async def record_chat_tokens_async(usage, config, user_id, used_tokens, *, model=None,
                                    prompt_tokens=None, completion_tokens=None, source: str | None = None):
    used_tokens = _positive_int_usage(used_tokens, 'chat tokens')
    if used_tokens is None:
        return False
    cost, metadata = _resolve_chat_token_charge(
        config, model, used_tokens, prompt_tokens, completion_tokens, source=source,
    )
    return await _charge_user_and_guest_async(
        usage, config, user_id,
        lambda t: t.add_chat_tokens_async(used_tokens, cost=cost, metadata=metadata),
    )

def record_image_request(usage, config, user_id, image_size):
    return _charge_user_and_guest(
        usage, config, user_id,
        lambda t: t.add_image_request(image_size),
    )

async def record_image_request_async(usage, config, user_id, image_size):
    return await _charge_user_and_guest_async(
        usage, config, user_id,
        lambda t: t.add_image_request_async(image_size),
    )

def record_vision_tokens(usage, config, user_id, used_tokens):
    used_tokens = _positive_int_usage(used_tokens, 'vision tokens')
    if used_tokens is None:
        return False
    return _charge_user_and_guest(
        usage, config, user_id,
        lambda t: t.add_vision_tokens(used_tokens),
    )

async def record_vision_tokens_async(usage, config, user_id, used_tokens):
    used_tokens = _positive_int_usage(used_tokens, 'vision tokens')
    if used_tokens is None:
        return False
    return await _charge_user_and_guest_async(
        usage, config, user_id,
        lambda t: t.add_vision_tokens_async(used_tokens),
    )

def record_tts_request(usage, config, user_id, text_length, tts_model):
    text_length = _positive_int_usage(text_length, 'TTS characters')
    if text_length is None:
        return False
    return _charge_user_and_guest(
        usage, config, user_id,
        lambda t: t.add_tts_request(text_length, tts_model),
    )

async def record_tts_request_async(usage, config, user_id, text_length, tts_model):
    text_length = _positive_int_usage(text_length, 'TTS characters')
    if text_length is None:
        return False
    return await _charge_user_and_guest_async(
        usage, config, user_id,
        lambda t: t.add_tts_request_async(text_length, tts_model),
    )

def record_transcription_seconds(usage, config, user_id, seconds):
    seconds = _positive_int_usage(seconds, 'transcription seconds')
    if seconds is None:
        return False
    return _charge_user_and_guest(
        usage, config, user_id,
        lambda t: t.add_transcription_seconds(seconds),
    )

async def record_transcription_seconds_async(usage, config, user_id, seconds):
    seconds = _positive_int_usage(seconds, 'transcription seconds')
    if seconds is None:
        return False
    return await _charge_user_and_guest_async(
        usage, config, user_id,
        lambda t: t.add_transcription_seconds_async(seconds),
    )

def get_reply_to_message_id(config, update: Update):
    """
    Returns the message id of the message to reply to
    :param config: Bot configuration object
    :param update: Telegram update object
    :return: Message id of the message to reply to, or None if quoting is disabled
    """
    if config['enable_quoting'] or is_group_chat(update):
        message = update.message or (update.callback_query.message if update.callback_query else None) or update.effective_message
        if message:
            return message.message_id
    return None

def compute_scope_key(chat_id=None, user_id=None) -> str:
    """
    Build the canonical plugin-state scope key used by skills, agent_tools, and
    routing helpers. Prefers chat scope, falls back to user scope, then global.
    Both ids are coerced to int when possible so that "42" and 42 yield the same key.
    """
    def _to_int(value):
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return value

    chat_id = _to_int(chat_id)
    if chat_id is not None:
        return f"chat:{chat_id}"
    user_id = _to_int(user_id)
    if user_id is not None:
        return f"user:{user_id}"
    return "global"


def compute_session_scope_key(chat_id=None, user_id=None, session_id=None) -> str:
    """Scope agent progress to a pinned session; retain legacy keys without one."""
    scope = compute_scope_key(chat_id, user_id)
    return f"{scope}:session:{session_id}" if session_id else scope


def _artifact_scope_for_update(update: Update) -> str:
    chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
    user_id = getattr(getattr(update, "effective_user", None), "id", None)
    return compute_scope_key(chat_id, user_id)


def is_direct_result(response: Any) -> bool:
    """
    Checks if the dict contains a structurally valid direct_result payload that can be
    sent directly to the user. Requires a dict with a non-empty `kind` field.
    """
    return direct_result_payload(response) is not None


def direct_result_inline_fallback_text(response: Any, unavailable_message: str, *, max_chars: int = 3500) -> str:
    if type(response) is not dict:
        try:
            response = json.loads(response)
        except Exception:
            return str(response)[:max_chars]
    result = response.get('direct_result') if isinstance(response, dict) else None
    if not isinstance(result, dict):
        return str(response)[:max_chars]

    def _clip(value: str) -> str:
        value = str(value or "").strip()
        if len(value) <= max_chars:
            return value
        return value[:max_chars - 20].rstrip() + "\n... [truncated]"

    def _artifact_line(item: dict) -> str | None:
        kind = str(item.get("kind") or "artifact")
        value = str(
            item.get("value")
            or item.get("file_path")
            or item.get("path")
            or item.get("output_path")
            or item.get("artifact_path")
            or item.get("url")
            or ""
        ).strip()
        if not value:
            return None
        if item.get("format") == "path" or os.path.isabs(value):
            value = os.path.basename(value)
        return f"- {kind}: {value}"

    kind = result.get("kind")
    if kind == "already_delivered":
        return _clip(result.get("question") or result.get("text") or "")
    if kind == "final":
        text = str(result.get("text") or "").strip()
        artifact_lines = [
            line for line in (_artifact_line(item) for item in result.get("artifacts") or [])
            if line
        ]
        parts = []
        if text:
            parts.append(text)
        if artifact_lines:
            parts.append("Artifacts produced, but inline mode cannot attach files:\n" + "\n".join(artifact_lines))
        return _clip("\n\n".join(parts) or unavailable_message)

    if kind == "text":
        return _clip(result.get("add_value") or result.get("value") or unavailable_message)

    artifact_line = _artifact_line(result)
    if artifact_line:
        return _clip(f"{artifact_line}\n\n{unavailable_message}")
    return _clip(unavailable_message)

def escape_markdown(text: str, exclude_code_blocks: bool = True) -> str:
    """
    Экранирует специальные символы Markdown.
    :param text: Исходный текст
    :param exclude_code_blocks: Исключать ли блоки кода из экранирования
    :return: Экранированный текст
    """
    _non_code_escape = frozenset(['_', '*', '[', ']', '(', ')', '~', '>', '#', '+', '-', '=', '|', '{', '}', '.', '!'])

    if not exclude_code_blocks:
        escape_chars = _non_code_escape | {'`'}
        return ''.join('\\' + char if char in escape_chars else char for char in text)

    # Segment-based approach: split on backtick-delimited paired runs.
    # Find paired backtick spans; unpaired remainder is treated as plain text.
    segments = []  # list of (text, is_code)
    remaining = text
    while remaining:
        tick_pos = remaining.find('`')
        if tick_pos == -1:
            # No more backticks — rest is plain text
            segments.append((remaining, False))
            break
        # Text before the backtick
        if tick_pos > 0:
            segments.append((remaining[:tick_pos], False))
        remaining = remaining[tick_pos:]
        # Find the closing backtick
        close_pos = remaining.find('`', 1)
        if close_pos == -1:
            # Unpaired backtick — treat the rest as plain text
            segments.append((remaining, False))
            break
        # Code span including both backticks
        segments.append((remaining[:close_pos + 1], True))
        remaining = remaining[close_pos + 1:]

    result = []
    for seg_text, is_code in segments:
        if is_code:
            result.append(seg_text)
        else:
            result.append(''.join('\\' + c if c in _non_code_escape else c for c in seg_text))
    return ''.join(result)

def get_image_size(image_path: str) -> tuple[int, int]:
    """
    Получает размеры изображения
    """
    with Image.open(image_path) as img:
        return img.size

def resize_image_if_needed(image_path: str, max_dimension: int = 10000) -> tuple[io.BytesIO, str]:
    """
    Проверяет размеры изображения и изменяет их при необходимости.
    
    Args:
        image_path: Путь к изображению
        max_dimension: Максимальный размер стороны изображения
        
    Returns:
        Tuple[BytesIO, str]: (объект BytesIO с изображением, формат изображения)
    """
    with Image.open(image_path) as img:
        # Получаем формат изображения
        assert img.format is not None
        format = img.format.lower()

        # Проверяем размеры
        width, height = img.size
        resized_img: Image.Image = img
        if width > max_dimension or height > max_dimension:
            # Вычисляем новые размеры с сохранением пропорций
            ratio = min(max_dimension / width, max_dimension / height)
            new_width = int(width * ratio)
            new_height = int(height * ratio)

            # Изменяем размер
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Сохраняем в BytesIO
        output = io.BytesIO()
        resized_img.save(output, format=format)
        output.seek(0)
        
        return output, format

async def handle_direct_result(config, update: Update, response: Any, *, bot=None, session_id: str | None = None):
    """
    Handles a direct result from a plugin
    """
    storage_root = config.get("plugin_storage_root") if isinstance(config, dict) else None
    if type(response) is not dict:
        response = json.loads(response)

    result = response.get('direct_result') if isinstance(response, dict) else None
    if not isinstance(result, dict):
        logging.warning(
            "handle_direct_result called without a direct_result payload response=%s",
            log_json_shape(response),
        )
        return []
    kind = result.get('kind')
    if not kind:
        logging.warning(
            "handle_direct_result payload missing 'kind' payload=%s",
            log_json_shape(result),
        )
        return []
    if kind == 'already_delivered':
        return []
    result_format = result.get('format')
    value = (
        result.get('value')
        or result.get('file_path')
        or result.get('path')
        or result.get('output_path')
        or result.get('artifact_path')
        or result.get('url')
    )
    add_value = result.get('add_value', None)
    logging.info(
        "Handling direct result - kind=%s format=%s value_shape=%s add_value_shape=%s",
        kind,
        result_format,
        log_value_shape(value, key="value"),
        log_value_shape(add_value, key="add_value"),
    )

    message = update.effective_message or (update.callback_query.message if update.callback_query else None)
    if not message:
        logging.error("No message available to send direct result")
        return
    # PTB only yields MaybeInaccessibleMessage for query.message when the
    # Application is built with Defaults(block=False) and an out-of-TTL
    # update; this project's builder (bot/telegram_bot.py) does not set
    # Defaults(block=False), so message is always a full Message here.
    # cast (not isinstance/assert): callers in tests pass duck-typed message
    # doubles that are not actual telegram.Message instances, and this must
    # stay a type-only annotation with no runtime check to avoid breaking them.
    message = cast(Message, message)

    common_args = {
        'message_thread_id': get_thread_id(update),
        'reply_to_message_id': get_reply_to_message_id(config, update),
    }
    sent_messages = []

    if kind == 'final':
        for artifact in result.get("artifacts") or []:
            if not isinstance(artifact, dict):
                raise ValueError(
                    "final artifact must be an object "
                    f"artifact_shape={log_value_shape(artifact, key='value')}"
                )
            artifact_payload = dict(artifact)
            artifact_payload["preserve_after_delivery"] = True
            try:
                artifact_messages = await handle_direct_result(
                    config, update, {"direct_result": artifact_payload}, bot=bot, session_id=session_id
                )
            except telegram.error.BadRequest as exc:
                if (
                    artifact.get("optional")
                    and artifact.get("kind") == "photo"
                    and artifact.get("format") == "url"
                    and str(exc).lower() == "failed to get http url content"
                ):
                    logging.warning("Telegram could not fetch optional photo, skipping it")
                    continue
                raise
            if not artifact_messages:
                raise RuntimeError(
                    "final artifact was not delivered "
                    f"artifact_shape={log_json_shape({'artifact': artifact_payload})}"
                )
            sent_messages.extend(artifact_messages)

        text = strip_pua_citation_markers(str(result.get('text') or "")).strip()
        if text:
            text_result = {
                "direct_result": {
                    "kind": "text",
                    "format": result.get("text_format", "markdown"),
                    "value": text,
                    "force_html_file": True,
                }
            }
            text_messages = await handle_direct_result(
                config, update, text_result, bot=bot, session_id=session_id
            )
            if text_messages:
                sent_messages.extend(text_messages)
        return sent_messages

    caption = result.get('caption')
    caption_text = strip_pua_citation_markers(str(caption)).strip() if caption else ""
    caption_kwargs: dict[str, Any] = {'caption': caption_text} if caption_text else {}

    if kind == 'photo':
        if result_format == 'url':
            assert value is not None, "direct_result photo/url requires 'value'"
            sent_messages.append(await message.reply_photo(**common_args, **caption_kwargs, photo=value))
        elif result_format == 'path':
            allowed, reason = is_deliverable(
                str(value),
                scope=_artifact_scope_for_update(update),
                storage_root=storage_root,
                session_id=session_id,
            )
            if not allowed:
                logging.warning("Rejected direct_result photo path=%s reason=%s", value, reason)
                sent_messages.append(await message.reply_text(
                    **common_args,
                    text=f"Artifact path is unavailable: {os.path.basename(str(value))}",
                    parse_mode=None,
                ))
            else:
                assert value is not None, "is_deliverable only allows a real 'value' path"
                try:
                    if get_image_size(value)[0] > 10000 or get_image_size(value)[1] > 10000:
                        # Пробуем отправить как документ
                        with open(value, 'rb') as fh:
                            sent_messages.append(await message.reply_document(**common_args, **caption_kwargs, document=fh))
                    else:
                        # Пробуем отправить как фото
                        sent_messages.append(await message.reply_photo(**common_args, **caption_kwargs, photo=value))
                except Exception as e:
                    logging.error(
                        "Error handling photo direct result error=%s value_shape=%s",
                        log_exception_shape(e),
                        log_value_shape(value, key="value"),
                    )
                    # Проверяем и изменяем размеры изображения при необходимости
                    photo_file, photo_format = resize_image_if_needed(value)
                    sent_messages.append(await message.reply_photo(**common_args, **caption_kwargs, photo=photo_file))
    elif kind == 'gif':
        if result_format == 'url':
            assert value is not None, "direct_result gif/url requires 'value'"
            sent_messages.append(await message.reply_animation(**common_args, **caption_kwargs, animation=value))
        elif result_format == 'path':
            allowed, reason = is_deliverable(
                str(value),
                scope=_artifact_scope_for_update(update),
                storage_root=storage_root,
                session_id=session_id,
            )
            if not allowed:
                logging.warning("Rejected direct_result gif path=%s reason=%s", value, reason)
                sent_messages.append(await message.reply_text(
                    **common_args,
                    text=f"Artifact path is unavailable: {os.path.basename(str(value))}",
                    parse_mode=None,
                ))
            else:
                assert value is not None, "is_deliverable only allows a real 'value' path"
                with open(value, 'rb') as fh:
                    sent_messages.append(await message.reply_animation(**common_args, **caption_kwargs, animation=fh))
    elif kind == 'file':
        if result_format == 'url':
            assert value is not None, "direct_result file/url requires 'value'"
            sent_messages.append(await message.reply_document(**common_args, **caption_kwargs, document=value))
        elif result_format == 'path':
            allowed, reason = is_deliverable(
                str(value),
                scope=_artifact_scope_for_update(update),
                storage_root=storage_root,
                session_id=session_id,
            )
            if not allowed:
                logging.warning("Rejected direct_result file path=%s reason=%s", value, reason)
                sent_messages.append(await message.reply_text(
                    **common_args,
                    text=f"Artifact path is unavailable: {os.path.basename(str(value))}",
                    parse_mode=None,
                ))
            else:
                assert value is not None, "is_deliverable only allows a real 'value' path"
                with open(value, 'rb') as fh:
                    sent_messages.append(await message.reply_document(**common_args, **caption_kwargs, document=fh))
    elif kind == 'reaction':
        target_message = getattr(message, 'reply_to_message', None)
        set_reaction = getattr(target_message, 'set_reaction', None) if target_message else None
        if set_reaction:
            try:
                if await set_reaction(reaction=value):
                    return sent_messages
            except Exception as e:
                logging.warning(
                    "Could not set reaction direct result error=%s",
                    log_exception_shape(e),
                )
        sent_messages.append(await message.reply_text(
            message_thread_id=get_thread_id(update),
            reply_to_message_id=get_reply_to_message_id(config, update),
            text=localized_text(
                "direct_result_reaction",
                config.get("bot_language", "en")
            ).format(value=value),
            parse_mode=None
        ))
        return sent_messages

    if add_value or kind == 'text':
        # Split long messages into chunks
        text = strip_pua_citation_markers(str((add_value if add_value else value) or "")).strip()
        chunks = split_into_chunks(text)
        rich_messages = []
        if result_format == 'markdown':
            rich_messages = await try_send_rich_markdown_response(
                config,
                bot=bot,
                message=message,
                chat_id=getattr(getattr(update, "effective_chat", None), "id", None),
                text=text,
                message_thread_id=get_thread_id(update),
                reply_to_message_id=get_reply_to_message_id(config, update),
                fallback_label="direct_result markdown",
            )
            message_parts = [] if rich_messages else render_markdown_message_entities(text)
            sent_messages.extend(rich_messages)
        else:
            message_parts = [(chunk, []) for chunk in chunks]

        # Отправляем как файл если: 
        # - ответ больше 3х частей ИЛИ 
        # - (ответ больше одной части И содержит вставки кода)
        if rich_messages:
            pass
        elif should_send_text_as_file(
            text,
            chunks,
            force_html_file=bool(result.get("force_html_file")),
        ):
            # Получаем имя текущей сессии
            session_name = text[:10]
            
            sent_message = await send_long_response_as_file(config, update, text, session_name)
            if sent_message:
                sent_messages.append(sent_message)
        else:
            for i, (chunk, entities) in enumerate(message_parts):
                # Only reply to original message for first chunk
                reply_to = get_reply_to_message_id(config, update) if i == 0 else None
                try:
                    sent_messages.append(await message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=reply_to,
                        text=chunk,
                        parse_mode=None,
                        entities=entities,
                    ))
                except telegram.error.BadRequest as e:
                    if "can't parse entities" in str(e).lower():
                        logging.warning(
                            "Telegram entities error in handle_direct_result; retrying without formatting "
                            "error=%s chunk_shape=%s",
                            log_exception_shape(e),
                            log_value_shape(chunk, key="value"),
                        )
                        sent_messages.append(await message.reply_text(
                            message_thread_id=get_thread_id(update),
                            reply_to_message_id=reply_to,
                            text=chunk,
                            parse_mode=None
                        ))
                    else:
                        # Для других BadRequest ошибок просто убираем форматирование
                        sent_messages.append(await message.reply_text(
                            message_thread_id=get_thread_id(update),
                            reply_to_message_id=reply_to,
                            text=chunk,
                            parse_mode=None
                        ))
                except Exception as e:
                    logging.error(
                        "Unexpected error in handle_direct_result error=%s chunk_shape=%s",
                        log_exception_shape(e),
                        log_value_shape(chunk, key="value"),
                    )
                    # В случае любой другой ошибки отправляем без форматирования
                    sent_messages.append(await message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=reply_to,
                        text=chunk,
                        parse_mode=None
                    ))

    if result_format == 'path':
        cleanup_intermediate_files(response, storage_root=storage_root)
    return sent_messages

def cleanup_intermediate_files(response: Any, *, storage_root: str | Path | None = None):
    """
    Deletes intermediate files created by plugins
    """
    if type(response) is not dict:
        response = json.loads(response)

    result = response.get('direct_result') if isinstance(response, dict) else None
    if not isinstance(result, dict):
        return
    if result.get("kind") == "final":
        for artifact in result.get("artifacts") or []:
            if isinstance(artifact, dict):
                cleanup_intermediate_files({"direct_result": artifact}, storage_root=storage_root)
        return
    format = result.get('format')
    value = (
        result.get('value')
        or result.get('file_path')
        or result.get('path')
        or result.get('output_path')
        or result.get('artifact_path')
    )

    if format == 'path' and value and not result.get("preserve_after_delivery"):
        storage_root_str = str(storage_root) if storage_root is not None else None
        if (
            os.path.exists(value)
            and not is_protected_path(value, storage_root=storage_root_str)
            and not is_session_file_path(value, storage_root=storage_root)
        ):
            os.remove(value)

VISION_IMAGE_MAX_SIDE = 2048
VISION_IMAGE_MAX_BYTES = 1_572_864  # 1.5 MiB
VISION_IMAGE_JPEG_QUALITY = 90


def prepare_vision_image_bytes(
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    max_side: int = VISION_IMAGE_MAX_SIDE,
    max_bytes: int = VISION_IMAGE_MAX_BYTES,
    jpeg_quality: int = VISION_IMAGE_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Gently resize oversized images and compress heavy payloads to JPEG for vision requests."""
    if not image_bytes:
        return image_bytes, mime_type
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if max(img.size) <= max_side and len(image_bytes) <= max_bytes:
                return image_bytes, mime_type

            img = ImageOps.exif_transpose(img)

            if img.mode.startswith("I;16"):
                if img.mode == "I;16N":
                    endian_mode = "I;16L" if sys.byteorder == "little" else "I;16B"
                    img = Image.frombytes(endian_mode, img.size, img.tobytes())
                img = img.convert("I").point(lambda p: p * (1.0 / 256.0)).convert("L").convert("RGB")
            elif img.mode == "I":
                lo, hi = img.getextrema()
                if lo >= 0 and hi <= 255:
                    img = img.convert("L").convert("RGB")
                elif lo >= 0 and hi <= 65535:
                    img = img.point(lambda p: p * (1.0 / 256.0)).convert("L").convert("RGB")
                elif hi > lo:
                    scale = 255.0 / (hi - lo)
                    img = img.point(lambda p: (p - lo) * scale).convert("L").convert("RGB")
                else:
                    clamped = max(0, min(255, int(lo)))
                    img = Image.new("RGB", img.size, (clamped, clamped, clamped))
            elif img.mode in ("RGBA", "LA", "PA", "RGBa") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.getchannel("A"))
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            resized = False
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                resized = True

            out = io.BytesIO()
            img.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
            out_bytes = out.getvalue()

            if not resized and len(out_bytes) >= len(image_bytes):
                return image_bytes, mime_type
            return out_bytes, "image/jpeg"
    except Exception as exc:
        logging.debug(
            "prepare_vision_image_bytes fallback: %s",
            log_exception_shape(exc),
        )
        return image_bytes, mime_type


# Function to encode the image
def encode_image(fileobj):
    prepared, out_mime = prepare_vision_image_bytes(
        fileobj.getvalue(), mime_type="image/jpeg"
    )
    image = base64.b64encode(prepared).decode("utf-8")
    return f"data:{out_mime};base64,{image}"


def decode_image(imgbase64):
    if isinstance(imgbase64, str) and imgbase64.startswith("data:") and ";base64," in imgbase64:
        image = imgbase64.split(";base64,", 1)[1]
    else:
        image = imgbase64[len("data:image/jpeg;base64,"):]
    return base64.b64decode(image)

async def send_long_response_as_file(config, update: Update, response: str, session_name: str = 'response'):
    """
    Отправляет длинный ответ в виде HTML-файла с сохранением форматирования
    
    :param config: Конфигурация бота
    :param update: Объект обновления Telegram
    :param response: Текст ответа для отправки
    :param session_name: Базовое имя файла (по умолчанию 'response')
    """
    # Генерируем уникальный идентификатор сессии
    session_id = str(uuid.uuid4())[:8]
    
    # Используем HTMLVisualizer для создания HTML-файла
    visualizer = HTMLVisualizer(
        output_dir=config.get("output_dir") or None,
        data_dir=config.get("data_dir") or None,
        plots_dir=config.get("plots_dir") or None,
    )
    output_path = await asyncio.to_thread(visualizer.advanced_visualization, response, session_id)
    if not output_path:
        logging.error("HTML visualization did not produce an output path")
        return None
    
    # Получаем содержимое созданного файла
    try:
        file_content = await asyncio.to_thread(_read_file_bytes, output_path)
    except OSError as e:
        logging.error(
            "Failed to read generated HTML file output_shape=%s error=%s",
            log_value_shape(output_path, key="path"),
            log_exception_shape(e),
        )
        return None
    
    # Создаем файл с ответом для отправки
    response_file = io.BytesIO(file_content)
    
    # Формируем имя файла
    import re
    from datetime import datetime
    
    safe_session_name = re.sub(r'[^\w\-_\.]', '_', session_name)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{safe_session_name}_{timestamp}.html"
    
    # Отправляем файл пользователю
    assert update.effective_message is not None
    sent_message = await update.effective_message.reply_document(
        message_thread_id=get_thread_id(update),
        reply_to_message_id=get_reply_to_message_id(config, update),
        document=response_file,
        filename=filename,
        caption=localized_text("full_response_caption", config.get("bot_language", "en")),
        parse_mode=constants.ParseMode.HTML
    )
    
    # Удаляем созданный файл после отправки
    try:
        os.remove(output_path)
    except Exception as e:
        logging.warning(
            "Failed to delete generated HTML file output_shape=%s error=%s",
            log_value_shape(output_path, key="path"),
            log_exception_shape(e),
        )

    return sent_message


def parse_model_choices(raw: str | list[str] | None, default_model: str) -> list[str]:
    """Parse a model-choices value into a list with the default first.

    Common shape of ``OpenAIHelper.get_model_choices()``,
    ``ChatGPTTelegramBot._configured_openai_models()``'s fallback block, and
    ``bot.plugins.agent_tools._model_choices_for_helper()``'s fallback
    block: ``raw`` as a comma-separated string is split and stripped; as a
    list, each element is stripped; empty entries are dropped either way.
    Entries are not deduplicated. ``default_model`` is inserted at the front
    only if not already present among the parsed entries (its existing
    position, if any, is left untouched).
    """
    if isinstance(raw, str):
        models = [model.strip() for model in raw.split(",") if model.strip()]
    else:
        models = [str(model).strip() for model in (raw or []) if str(model).strip()]

    default_model = str(default_model or "").strip()
    if default_model and default_model not in models:
        models.insert(0, default_model)
    return models
