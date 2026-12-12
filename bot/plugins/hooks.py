"""Hook event names and payload dataclasses for the plugin hooks framework.

This module is dependency-free (stdlib only) and is consumed by both
``PluginManager`` (dispatcher) and individual plugins (subscribers).

Payloads are immutable (``frozen=True``) to make them safe to share across
concurrently running observer hooks.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum


if sys.version_info >= (3, 11):
    from enum import StrEnum

    class HookEvent(StrEnum):
        ON_USER_MESSAGE = "on_user_message"
        ON_ASSISTANT_RESPONSE = "on_assistant_response"
        ON_SESSION_RESET = "on_session_reset"
        ON_SESSION_BEFORE_DELETE = "on_session_before_delete"
        ON_BEFORE_CHAT_REQUEST = "on_before_chat_request"
else:  # pragma: no cover - safety fallback for older interpreters
    class HookEvent(str, Enum):
        ON_USER_MESSAGE = "on_user_message"
        ON_ASSISTANT_RESPONSE = "on_assistant_response"
        ON_SESSION_RESET = "on_session_reset"
        ON_SESSION_BEFORE_DELETE = "on_session_before_delete"
        ON_BEFORE_CHAT_REQUEST = "on_before_chat_request"


@dataclass(frozen=True, slots=True)
class UserMessagePayload:
    chat_id: int
    user_id: int | None
    request_id: str | None
    text: str
    has_image: bool
    has_voice: bool
    is_command: bool
    ts: float
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class AssistantResponsePayload:
    chat_id: int
    user_id: int | None
    request_id: str | None
    text: str
    tokens: int
    model: str
    ts: float
    # True only for turns dispatched from an autonomous trigger (e.g. agent_cron),
    # never auto-detected. Mirrors RequestContext.autonomous (bot/request_context.py).
    autonomous: bool = False
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class SessionResetPayload:
    chat_id: int
    user_id: int | None
    reason: str
    terminal_only: bool
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class SessionBeforeDeletePayload:
    user_id: int
    session_id: str
    messages: tuple[dict, ...]
    chat_id: int | None = None
    is_deletion: bool = True
    was_active: bool | None = None
    session_created_at: str | None = None


@dataclass(frozen=True, slots=True)
class BeforeChatRequestPayload:
    chat_id: int
    user_id: int | None
    request_id: str | None
    allow_dynamic_recall: bool = True
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class PromptFragmentPayload:
    slot: str
    chat_id: int
    user_id: int | None
    query: str


@dataclass(frozen=True, slots=True)
class StatsBlockPayload:
    user_id: int | None
    chat_id: int | None
    bot_language: str


@dataclass(frozen=True, slots=True)
class SettingsMenuPayload:
    user_id: int | None
    bot_language: str


@dataclass(frozen=True, slots=True)
class SideTaskPayload:
    """Слот `side_task`: отдельная задача, присланная во время работы агента.

    Плагин возвращает async-функцию без аргументов, которая выполняет задачу и отдаёт
    текст результата (пустая строка — неудача) или direct_result вида `final` с файлами,
    либо None, если не берётся за задачу.
    """

    chat_id: int
    user_id: int | None
    session_id: str | None
    message_id: int | None
    task: str


@dataclass(frozen=True, slots=True)
class TasksDashboardPayload:
    user_id: int
    chat_id: int
    bot_language: str = "en"
    is_admin: bool = False
    scope: str = "user"


@dataclass(frozen=True, slots=True)
class DashboardTaskItem:
    source: str
    category: str
    item_id: str
    title: str
    status: str
    schedule_or_meta: str = ""
    actions: tuple[tuple[str, str], ...] = ()
