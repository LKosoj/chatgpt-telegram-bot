from __future__ import annotations

import asyncio
import logging
import time
from typing import Any


from ..conversation_key import get_conversation_key
from ..messengers import Context, Update
from ..session_activity import forget_session, protected_session_ids, remember_session, session_activity_lock
from ..steering import SteeringMessage, SteeringMode, SteeringQueue
from ..utils import get_thread_id, is_group_chat, log_exception_shape

logger = logging.getLogger(__name__)


class MessageBufferMixin:
    """Message buffering, media-group buffering, steering queue, and event-driven buffer scheduling."""

    config: dict
    openai: Any
    message_buffer: dict[int, dict[str, Any]]
    buffer_lock: asyncio.Lock
    buffer_timeout: float
    _buffer_wakeup_event: asyncio.Event | None
    media_group_buffer: dict[tuple, dict[str, Any]]
    media_group_lock: asyncio.Lock
    media_group_timeout: float
    _prompt_with_replied_text: Any
    _image_attachment_from_message: Any
    _is_forwarded_message: Any
    _process_vision_media_group: Any
    _track_task: Any
    process_message: Any

    async def _queue_vision_media_group(self, update: Update, context: Context, session_id: str | None = None) -> None:
        message = update.message
        image = self._image_attachment_from_message(message)
        if image is None:
            logger.warning("Vision media group item has no supported image attachment")
            return
        # _image_attachment_from_message returns None whenever message is falsy, so
        # reaching here guarantees message is set.
        assert message is not None

        media_group_id = getattr(message, "media_group_id", None)
        if not media_group_id:
            return

        if not hasattr(self, "media_group_buffer"):
            self.media_group_buffer = {}
        if not hasattr(self, "media_group_lock"):
            self.media_group_lock = asyncio.Lock()
        if not hasattr(self, "media_group_timeout"):
            self.media_group_timeout = float(self.config.get("media_group_timeout", self.buffer_timeout))

        assert update.effective_chat is not None
        assert message.from_user is not None
        key = (update.effective_chat.id, media_group_id)
        item = {
            "update": update,
            "context": context,
            "chat_id": update.effective_chat.id,
            "user_id": message.from_user.id,
            "message_id": message.message_id,
            "message_timestamp": self._message_timestamp(update),
            "caption": message.caption,
            "is_forwarded": self._is_forwarded_message(message),
            "file_id": image.file_id,
            "file_name": getattr(image, "file_name", None),
            "mime_type": getattr(image, "mime_type", None),
            "file_size": getattr(image, "file_size", None),
        }

        async with self.media_group_lock:
            buffer_data = self.media_group_buffer.get(key)
            if buffer_data is None:
                self._remember_inflight_session(get_conversation_key(update), session_id)
                buffer_data = {"items": [], "timer": None, "session_id": session_id, "update": update}
                self.media_group_buffer[key] = buffer_data
            item["session_id"] = buffer_data["session_id"]
            buffer_data["items"].append(item)
            if buffer_data["timer"] is None or buffer_data["timer"].done():
                buffer_data["timer"] = self._track_task(
                    self._delayed_process_vision_media_group(key),
                    name=f"vision_media_group_{key[0]}_{key[1]}",
                )
                def release_album(_task):
                    if self.media_group_buffer.get(key) is buffer_data:
                        self.media_group_buffer.pop(key)
                    album_update = buffer_data.pop("update", None)
                    if album_update is not None:
                        self._forget_inflight_session(get_conversation_key(album_update), buffer_data["session_id"])
                buffer_data["timer"].add_done_callback(release_album)

    async def _delayed_process_vision_media_group(self, key) -> None:
        buffer_data = None
        try:
            await asyncio.sleep(getattr(self, "media_group_timeout", getattr(self, "buffer_timeout", 1.0)))
            async with self.media_group_lock:
                buffer_data = self.media_group_buffer.pop(key, None)
            if not buffer_data:
                return
            await self._process_vision_media_group(buffer_data["items"])
        except Exception as exc:
            logger.error(
                "Failed to process Telegram vision media group error=%s",
                log_exception_shape(exc),
            )

    def _prune_idle_message_buffers(self) -> None:
        """Удаляет записи буфера, которые не активны: нет сообщений, не обрабатываются, таймер завершён.
        Вызывается оппортунистически при создании новой записи буфера."""
        idle_keys = [
            key
            for key, data in list(self.message_buffer.items())
            if not data.get("messages")
            and not data.get("processing")
            and (data.get("timer") is None or data["timer"].done())
        ]
        for key in idle_keys:
            del self.message_buffer[key]

    @staticmethod
    def _buffer_timer_idle(timer) -> bool:
        # Why: finally в process_buffer выполняется внутри самой задачи-таймера — она ещё не done(),
        # но уже никого не обработает, поэтому считаем её свободной.
        return timer is None or timer.done() or timer is asyncio.current_task()

    def _ensure_message_buffer(self, chat_id: int) -> dict:
        if chat_id not in self.message_buffer:
            # Оппортунистически очищаем неактивные записи перед добавлением новой
            self._prune_idle_message_buffers()
            self.message_buffer[chat_id] = {
                "messages": [],
                "processing": False,
                "timer": None,
            }
        return self.message_buffer[chat_id]

    def _buffer_message_payload(
        self,
        *,
        prompt: str,
        update: Update,
        context: Context,
        message_id: int,
        session_id: str | None = None,
    ) -> dict:
        self._remember_inflight_session(get_conversation_key(update), session_id)
        return {
            "_session_protected": True,
            "text": prompt,
            "update": update,
            "context": context,
            "message_id": message_id,
            "session_id": session_id,
            "message_timestamp": self._message_timestamp(update),
        }

    def _release_buffered_session(self, message: dict) -> None:
        if message.pop("_session_protected", False):
            self._forget_inflight_session(get_conversation_key(message["update"]), message.get("session_id"))

    def _steering_buffer_payload(self, item) -> dict:
        payload = self._buffer_message_payload(
            prompt=item.raw_text, update=item.update, context=item.context,
            message_id=item.message_id, session_id=item.session_id,
        )
        payload["message_timestamp"] = item.message_timestamp
        payload["mode"] = item.mode
        if is_group_chat(item.update):
            # The group trigger was checked before this request entered the queue.
            payload["text"] = item.text
            payload["skip_group_trigger_check"] = True
        return payload

    def _ensure_buffer_wakeup_event(self) -> asyncio.Event:
        event = getattr(self, "_buffer_wakeup_event", None)
        if event is None:
            event = asyncio.Event()
            self._buffer_wakeup_event = event
        return event

    def _signal_buffer_wakeup(self) -> None:
        event = getattr(self, "_buffer_wakeup_event", None)
        if event is not None:
            event.set()

    def _is_message_processing_locked(self, chat_id: int, update: Update) -> bool:
        buffer_data = self.message_buffer.get(chat_id)
        if buffer_data and buffer_data.get("processing"):
            return True
        conversation_key = get_conversation_key(update)
        return self._conversation_has_locked_work(conversation_key)

    def _conversation_lock_matches(self, lock_key, conversation_key) -> bool:
        if lock_key == conversation_key:
            return True
        return isinstance(lock_key, tuple) and bool(lock_key) and lock_key[0] == conversation_key

    def _conversation_has_locked_work(self, conversation_key) -> bool:
        return any(
            self._conversation_lock_matches(lock_key, conversation_key) and lock.locked()
            for lock_key, lock in getattr(self, "_conversation_locks", {}).items()
        )

    async def _wait_until_conversation_idle(self, update: Update) -> None:
        conversation_key = get_conversation_key(update)
        while True:
            locked = [
                lock
                for lock_key, lock in list(getattr(self, "_conversation_locks", {}).items())
                if self._conversation_lock_matches(lock_key, conversation_key) and lock.locked()
            ]
            if not locked:
                return
            for lock in locked:
                async with lock:
                    pass

    def _ensure_fallback_steering_queue(self) -> SteeringQueue:
        queue = getattr(self, "_fallback_steering_queue", None)
        if queue is None:
            queue = SteeringQueue()
            self._fallback_steering_queue = queue
        return queue

    def _enqueue_steering_message(
        self,
        *,
        chat_id: int,
        text: str,
        raw_text: str,
        user_id: int | None,
        session_id: str | None,
        update: Update,
        context: Context,
        message_id: int | None,
        message_timestamp: float | None = None,
        mode: SteeringMode = "steer",
    ) -> int:
        ts = time.time() if message_timestamp is None else message_timestamp
        if mode == "steer" and not is_group_chat(update):
            # Уточнение попадает к модели сразу, минуя _process_message_locked.
            # В группе ответ боту — способ обратиться к нему, а не ссылка на текст
            text = self._prompt_with_replied_text(text, getattr(update, "message", None))
        enqueue = getattr(getattr(self, "openai", None), "enqueue_steering_message", None)
        if callable(enqueue):
            try:
                return enqueue(
                    chat_id,
                    text,
                    raw_text=raw_text,
                    user_id=user_id,
                    session_id=session_id,
                    update=update,
                    context=context,
                    message_id=message_id,
                    message_timestamp=ts,
                    mode=mode,
                )
            except TypeError as exc:
                if "unexpected keyword argument 'mode'" not in str(exc):
                    raise
                return enqueue(
                    chat_id,
                    text,
                    raw_text=raw_text,
                    user_id=user_id,
                    session_id=session_id,
                    update=update,
                    context=context,
                    message_id=message_id,
                    message_timestamp=ts,
                )
        item = SteeringMessage(
            text=text,
            raw_text=raw_text,
            chat_id=chat_id,
            user_id=user_id,
            session_id=session_id,
            update=update,
            context=context,
            message_id=message_id,
            message_timestamp=ts,
            mode=mode,
        )
        return self._ensure_fallback_steering_queue().enqueue(chat_id, item)

    def _drain_steering_messages(
        self,
        chat_id: int,
        *,
        session_id: str | None = None,
        mode: SteeringMode | None = None,
        exact_session: bool = False,
    ) -> list[SteeringMessage]:
        drain = getattr(getattr(self, "openai", None), "drain_steering_messages", None)
        if callable(drain):
            if mode is None:
                return drain(chat_id, session_id=session_id, exact_session=exact_session)
            try:
                return drain(chat_id, session_id=session_id, mode=mode, exact_session=exact_session)
            except TypeError as exc:
                if "unexpected keyword argument 'mode'" not in str(exc):
                    raise
                return drain(chat_id, session_id=session_id)
        queue = getattr(self, "_fallback_steering_queue", None)
        if queue is not None:
            return queue.drain(chat_id, session_id=session_id, mode=mode, exact_session=exact_session)
        return []

    async def _flush_steering_to_buffer(
        self, chat_id: int, *, earlier: list[SteeringMessage] | None = None,
    ) -> None:
        openai = getattr(self, "openai", None)
        drain = getattr(openai, "drain_steering_messages", None)
        count = getattr(openai, "count_steering_messages", None)
        fallback = getattr(self, "_fallback_steering_queue", None)
        if not earlier and fallback is None and (not callable(drain) or (callable(count) and count(chat_id) == 0)):
            return
        async with self.buffer_lock:
            with session_activity_lock:
                items = self._drain_steering_messages(chat_id)
                if not items and not earlier:
                    return
                buffer_data = self._ensure_message_buffer(chat_id)
                if earlier:
                    buffer_data["messages"][:0] = [self._steering_buffer_payload(item) for item in earlier]
                for item in items:
                    buffer_data["messages"].append(self._steering_buffer_payload(item))
            if not buffer_data["processing"] and self._buffer_timer_idle(buffer_data["timer"]):
                buffer_data["timer"] = self._track_task(
                    self._delayed_process_buffer(chat_id),
                    name=f"message_buffer_{chat_id}",
                )
                self._signal_buffer_wakeup()

    def _should_accept_group_steering(
        self,
        update: Update,
        context: Context,
        prompt: str,
    ) -> tuple[bool, str]:
        if not is_group_chat(update):
            cleaned = (prompt or "").strip()
            if not cleaned:
                return False, ""
            return True, cleaned
        message = update.message
        if message is None:
            return False, ""
        trigger_keyword = self.config.get("group_trigger_keyword", "")
        raw_msg_text = getattr(message, "text", None) or ""
        bot_id = getattr(getattr(context, "bot", None), "id", None)
        if prompt.lower().startswith(trigger_keyword.lower()) or raw_msg_text.lower().startswith("/chat"):
            cleaned = (
                prompt[len(trigger_keyword) :].strip()
                if prompt.lower().startswith(trigger_keyword.lower())
                else prompt.strip()
            )
            reply_to = getattr(message, "reply_to_message", None)
            if reply_to and getattr(reply_to, "text", None):
                reply_from_id = getattr(getattr(reply_to, "from_user", None), "id", None)
                if bot_id is None or reply_from_id != bot_id:
                    cleaned = f'"{reply_to.text}" {cleaned}'.strip()
            if not cleaned:
                return False, ""
            return True, cleaned
        reply_to = getattr(message, "reply_to_message", None)
        if (
            reply_to
            and bot_id is not None
            and getattr(getattr(reply_to, "from_user", None), "id", None) == bot_id
        ):
            cleaned = (prompt or "").strip()
            if not cleaned:
                return False, ""
            return True, cleaned
        return False, ""

    def _protected_session_ids(self, conversation_key) -> set:
        return protected_session_ids(conversation_key)

    def _remember_inflight_session(self, conversation_key, session_id: str | None) -> None:
        remember_session(conversation_key, session_id)

    def _forget_inflight_session(self, conversation_key, session_id: str | None) -> None:
        forget_session(conversation_key, session_id)

    async def _delayed_process_buffer(self, chat_id: int):
        """
        Задержка перед обработкой буфера для сбора всех сообщений
        """
        await asyncio.sleep(self.buffer_timeout)
        await self.process_buffer(chat_id)

    async def process_buffer(self, chat_id: int):
        """
        Process all messages in the buffer sequentially, combining messages from the same user
        within the buffer timeout period
        """
        started_processing = False
        try:
            async with self.buffer_lock:
                if chat_id not in self.message_buffer:
                    return

                buffer_data = self.message_buffer[chat_id]
                if buffer_data["processing"]:
                    return

                buffer_data["processing"] = True
                started_processing = True
                messages = buffer_data["messages"]
                buffer_data["messages"] = []
                buffer_data["pending_count"] = len(messages)
                buffer_data["pending_messages"] = list(messages)

            if not messages:
                return

            # Only adjacent messages from the same author and session can be combined.
            combined_messages: list[Any] = []
            for msg in messages:
                if combined_messages:
                    previous = combined_messages[-1][-1]
                    same_author = msg["update"].message.from_user.id == previous["update"].message.from_user.id
                    time_diff = msg["message_timestamp"] - previous["message_timestamp"]
                    reply_id = getattr(getattr(msg["update"].message, "reply_to_message", None), "message_id", None)
                    previous_reply_id = getattr(getattr(previous["update"].message, "reply_to_message", None), "message_id", None)
                    if (same_author and get_thread_id(msg["update"]) == get_thread_id(previous["update"])
                            and reply_id == previous_reply_id
                            and 0 <= time_diff <= self.buffer_timeout
                            and msg.get("session_id") == previous.get("session_id")
                            and msg.get("skip_group_trigger_check") == previous.get("skip_group_trigger_check")):
                        combined_messages[-1].append(msg)
                        continue
                combined_messages.append([msg])

            for msg_group in combined_messages:
                msg_group = [msg for msg in msg_group if not msg.get("_cancelled")]
                if not msg_group:
                    continue
                try:
                    await self._wait_until_conversation_idle(msg_group[0]["update"])
                    msg_group = [msg for msg in msg_group if not msg.get("_cancelled")]
                    if not msg_group:
                        continue
                    combined_text = " ".join(msg["text"] for msg in msg_group)
                    first_msg = msg_group[0]
                    buffer_data["pending_count"] -= len(msg_group)
                    for msg in msg_group:
                        buffer_data["pending_messages"].remove(msg)
                    await self.process_message(
                        combined_text,
                        first_msg["update"],
                        first_msg["context"],
                        request_started_at=first_msg["message_timestamp"],
                        session_id=first_msg.get("session_id"),
                        skip_group_trigger_check=first_msg.get("skip_group_trigger_check", False),
                        deferred=True,
                    )
                except Exception as e:
                    logger.error("Error processing buffered message error=%s", log_exception_shape(e))
                    continue
                finally:
                    for msg in msg_group:
                        self._release_buffered_session(msg)

                await asyncio.sleep(0.1)  # Prevent flooding

        except Exception as e:
            logger.error("Error in process_buffer error=%s", log_exception_shape(e))
        finally:
            # Reset processing flag
            if started_processing:
                for msg in messages:
                    self._release_buffered_session(msg)
                async with self.buffer_lock:
                    if chat_id in self.message_buffer:
                        buffer_data = self.message_buffer[chat_id]
                        with session_activity_lock:
                            leftover_steering = self._drain_steering_messages(chat_id)
                            for item in leftover_steering:
                                buffer_data["messages"].append(self._steering_buffer_payload(item))
                        buffer_data["processing"] = False
                        buffer_data["pending_count"] = 0
                        buffer_data["pending_messages"] = []
                        if buffer_data["messages"] and self._buffer_timer_idle(buffer_data["timer"]):
                            buffer_data["timer"] = self._track_task(
                                self._delayed_process_buffer(chat_id),
                                name=f"message_buffer_{chat_id}",
                            )
                            self._signal_buffer_wakeup()

    @staticmethod
    def _message_timestamp(update: Update) -> float:
        message_date = getattr(getattr(update, "message", None), "date", None)
        timestamp = getattr(message_date, "timestamp", None)
        if callable(timestamp):
            return float(timestamp())
        return time.time()

    async def _sweep_pending_message_buffers(self) -> None:
        async with self.buffer_lock:
            for chat_id, buffer_data in list(self.message_buffer.items()):
                if not buffer_data["processing"] and buffer_data["messages"]:
                    existing = buffer_data.get("timer")
                    # Why: не пересоздаём активный timer — это убьёт идущую обработку.
                    if existing is not None and not existing.done():
                        continue
                    buffer_data["timer"] = self._track_task(
                        self.process_buffer(chat_id),
                        name=f"buffer_checker_{chat_id}",
                    )

    async def buffer_data_checker(self):
        """Event-driven watcher for buffered messages (replaces 1-second busy-polling).

        Sweeps any pre-populated unscheduled buffers once on start, then sleeps on an
        ``asyncio.Event`` until signaled by buffer activity or cancelled on shutdown.
        """
        event = self._ensure_buffer_wakeup_event()
        while True:
            try:
                event.clear()
                await self._sweep_pending_message_buffers()
                try:
                    await asyncio.wait_for(event.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in buffer data checker error=%s", log_exception_shape(e))
                await asyncio.sleep(1.0)
