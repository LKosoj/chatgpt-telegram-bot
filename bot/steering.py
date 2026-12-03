from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any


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


class SteeringQueue:
    """Thread-safe per-chat FIFO queue for mid-run steering messages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[Any, deque[SteeringMessage]] = {}

    def enqueue(self, chat_id: Any, item: SteeringMessage) -> int:
        with self._lock:
            queue = self._queues.setdefault(chat_id, deque())
            queue.append(item)
            return len(queue)

    def drain(self, chat_id: Any, *, session_id: str | None = None) -> list[SteeringMessage]:
        with self._lock:
            queue = self._queues.get(chat_id)
            if not queue:
                return []
            matched: list[SteeringMessage] = []
            remaining: deque[SteeringMessage] = deque()
            for item in queue:
                if item.session_id is None or session_id is None or item.session_id == session_id:
                    matched.append(item)
                else:
                    remaining.append(item)
            if remaining:
                self._queues[chat_id] = remaining
            else:
                self._queues.pop(chat_id, None)
            return matched

    def has_pending(self, chat_id: Any, *, session_id: str | None = None) -> bool:
        with self._lock:
            queue = self._queues.get(chat_id)
            if not queue:
                return False
            return any(
                item.session_id is None or session_id is None or item.session_id == session_id
                for item in queue
            )

    def clear(self, chat_id: Any) -> None:
        with self._lock:
            self._queues.pop(chat_id, None)
