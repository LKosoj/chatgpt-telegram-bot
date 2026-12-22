"""Переменные контекста (ContextVar — значение, своё у каждой асинхронной задачи), общие для OpenAIHelper и его частей."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Optional


_CHAT_STATE_KEY = ContextVar("openai_helper_chat_state_key", default=None)
_CHAT_STATE_SCOPE_KEY = ContextVar("openai_helper_chat_state_scope_key", default=None)
_TURN_STATS: ContextVar[Optional[dict]] = ContextVar("openai_turn_stats", default=None)
_SUPPRESS_AUTO_USAGE_RECORDING: ContextVar[bool] = ContextVar("openai_helper_suppress_auto_usage", default=False)
_USAGE_CONTEXT: ContextVar[Optional[tuple[Any, Optional[str]]]] = ContextVar("openai_helper_usage_context", default=None)
_STREAM_USAGE_ACCUMULATOR: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "openai_helper_stream_usage_accumulator", default=None
)
