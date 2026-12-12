from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Literal

from .conversation_key import get_conversation_key
from .session_activity import forget_session, remember_session, session_activity_lock

SteeringMode = Literal["steer", "queue"]


@dataclass(frozen=True)
class SteeringMessage:
    text: str
    raw_text: str
    chat_id: int
    user_id: int | None = None
    session_id: str | None = None
    update: Any = None
    context: Any = None
    message_id: int | None = None
    message_timestamp: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)
    mode: SteeringMode = "steer"


class SteeringQueue:
    """Thread-safe per-chat FIFO queue for mid-run steering messages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[Any, deque[SteeringMessage]] = {}

    @staticmethod
    def _matches(
        item: SteeringMessage,
        session_id: str | None,
        mode: SteeringMode | None,
        exact_session: bool = False,
    ) -> bool:
        if exact_session and item.session_id != session_id:
            return False
        if item.session_id is not None and session_id is not None and item.session_id != session_id:
            return False
        if mode is not None and item.mode != mode:
            return False
        return True

    def enqueue(self, chat_id: Any, item: SteeringMessage) -> int:
        with session_activity_lock, self._lock:
            if item.update is not None:
                remember_session(get_conversation_key(item.update), item.session_id)
            queue = self._queues.setdefault(chat_id, deque())
            queue.append(item)
            return len(queue)

    def drain(
        self,
        chat_id: Any,
        *,
        session_id: str | None = None,
        mode: SteeringMode | None = None,
        exact_session: bool = False,
    ) -> list[SteeringMessage]:
        with session_activity_lock, self._lock:
            queue = self._queues.get(chat_id)
            if not queue:
                return []
            matched: list[SteeringMessage] = []
            remaining: deque[SteeringMessage] = deque()
            for item in queue:
                if self._matches(item, session_id, mode, exact_session):
                    matched.append(item)
                    if item.update is not None:
                        forget_session(get_conversation_key(item.update), item.session_id)
                else:
                    remaining.append(item)
            if remaining:
                self._queues[chat_id] = remaining
            else:
                self._queues.pop(chat_id, None)
            return matched

    def has_pending(
        self,
        chat_id: Any,
        *,
        session_id: str | None = None,
        mode: SteeringMode | None = None,
    ) -> bool:
        with self._lock:
            queue = self._queues.get(chat_id)
            if not queue:
                return False
            return any(self._matches(item, session_id, mode) for item in queue)

    def snapshot(self, chat_id: Any, *, session_id: str | None, user_id: int) -> list[SteeringMessage]:
        with self._lock:
            return [item for item in self._queues.get(chat_id, ())
                    if item.mode == "queue" and item.session_id == session_id and item.user_id == user_id]

    def remove_queued(self, chat_id: Any, *, session_id: str | None, user_id: int, message_id: int) -> bool:
        with session_activity_lock, self._lock:
            queue = self._queues.get(chat_id)
            if not queue:
                return False
            for item in queue:
                if (item.mode == "queue" and item.session_id == session_id
                        and item.user_id == user_id and item.message_id == message_id):
                    queue.remove(item)
                    if item.update is not None:
                        forget_session(get_conversation_key(item.update), item.session_id)
                    if not queue:
                        self._queues.pop(chat_id, None)
                    return True
            return False

    def count(self, chat_id: Any) -> int:
        with self._lock:
            return len(self._queues.get(chat_id, ()))

    def clear(self, chat_id: Any) -> None:
        self.drain(chat_id)


@dataclass(frozen=True)
class SideExchange:
    user_text: str
    assistant_text: str
    session_id: str | None = None
    created_at: float = field(default_factory=time.time)


class SideExchangeBuffer:
    """Thread-safe per-chat buffer for out-of-band side Q&A exchanges."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buffers: dict[Any, list[SideExchange]] = {}

    def append(self, chat_id: Any, item: SideExchange) -> int:
        with self._lock:
            buf = self._buffers.setdefault(chat_id, [])
            buf.append(item)
            return len(buf)

    def drain(self, chat_id: Any, *, session_id: str | None = None) -> list[SideExchange]:
        with self._lock:
            buf = self._buffers.get(chat_id)
            if not buf:
                return []
            matched: list[SideExchange] = []
            remaining: list[SideExchange] = []
            for item in buf:
                if item.session_id is None or session_id is None or item.session_id == session_id:
                    matched.append(item)
                else:
                    remaining.append(item)
            if remaining:
                self._buffers[chat_id] = remaining
            else:
                self._buffers.pop(chat_id, None)
            return matched

    def clear(self, chat_id: Any) -> None:
        with self._lock:
            self._buffers.pop(chat_id, None)
