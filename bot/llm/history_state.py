from __future__ import annotations

import asyncio
import datetime
import json
import logging
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any

from ..conversation_state import ChatStateRegistry, _FieldView, _UNSET
from ..steering import SideExchange, SideExchangeBuffer, SteeringMessage, SteeringMode, SteeringQueue
from ..steering_router import (
    DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS,
    SteeringDecision,
    classify_mid_run_message as _classify_mid_run_message,
)
from ..utils import log_exception_shape
from .runtime_context import _CHAT_STATE_KEY, _CHAT_STATE_SCOPE_KEY, _TURN_STATS

logger = logging.getLogger(__name__)

INTERRUPTED_TOOL_RESULT_NOTICE = (
    "Tool result missing: the platform restarted while this tool call was running and its "
    "outcome was never recorded. Do not assume it succeeded or failed — verify what actually "
    "happened before repeating this action, especially if it has side effects."
)
SIDE_QUESTION_SYSTEM_PROMPT = (
    "The user asked a side question while your main task is still running. "
    "Answer briefly and directly based on the current conversation context. "
    "Do not call tools and do not try to continue or finish the main task."
)
_CHAT_LOCK_BYPASS_CHAT_ID = ContextVar("openai_helper_chat_lock_bypass_chat_id", default=None)


class HistoryStateMixin:
    """Состояние чата в памяти: история, блокировки, очередь сообщений во время ответа."""

    # Предоставляют OpenAIHelper и другие его части:
    chat_completion: Any
    config: dict[str, Any]
    get_current_model_async: Any
    _messages_without_image_payloads: Any
    _save_conversation_context: Any
    _tool_arguments_for_history: Any
    _tool_result_content: Any

    @staticmethod
    def _tool_call_ids(message: dict[str, Any]) -> list[str]:
        tool_calls = message.get("tool_calls") or []
        ids = []
        for call in tool_calls:
            if isinstance(call, dict) and call.get("id"):
                ids.append(str(call["id"]))
        return ids

    def _repair_tool_call_history(self, chat_id: int) -> None:
        messages = self.conversations.get(chat_id)
        if not isinstance(messages, list):
            return

        repaired = []
        changed = False
        index = 0
        while index < len(messages):
            message = messages[index]
            if not isinstance(message, dict):
                repaired.append(message)
                index += 1
                continue

            sanitized_tool_call_ids = []
            tool_calls = message.get("tool_calls") or []
            if message.get("role") == "assistant" and tool_calls:
                sanitized_tool_calls = []
                for call in tool_calls:
                    if not isinstance(call, dict):
                        sanitized_tool_calls.append(call)
                        continue
                    function = call.get("function")
                    if not isinstance(function, dict):
                        sanitized_tool_calls.append(call)
                        continue
                    arguments = self._tool_arguments_for_history(function.get("arguments"))
                    if function.get("arguments") != arguments:
                        call = dict(call)
                        function = dict(function)
                        function["arguments"] = arguments
                        call["function"] = function
                        sanitized_tool_call_ids.append(str(call.get("id") or ""))
                    sanitized_tool_calls.append(call)
                if sanitized_tool_call_ids:
                    message = dict(message)
                    message["tool_calls"] = sanitized_tool_calls
                    changed = True
                    logger.warning(
                        "Sanitized invalid tool-call arguments for chat_id=%s tool_call_ids=%s",
                        chat_id,
                        sanitized_tool_call_ids,
                    )

            expected_ids = self._tool_call_ids(message)
            if message.get("role") == "assistant" and expected_ids:
                repaired.append(message)
                seen_ids = set()
                index += 1

                while index < len(messages):
                    next_message = messages[index]
                    if not isinstance(next_message, dict) or next_message.get("role") != "tool":
                        break
                    raw_tool_call_id = next_message.get("tool_call_id")
                    tool_call_id = str(raw_tool_call_id) if raw_tool_call_id is not None else None
                    if tool_call_id in expected_ids and tool_call_id not in seen_ids:
                        repaired.append(next_message)
                        seen_ids.add(tool_call_id)
                    else:
                        changed = True
                    index += 1

                missing_ids = [tool_call_id for tool_call_id in expected_ids if tool_call_id not in seen_ids]
                tool_names_by_id: dict[str, Any] = {}
                for call in message.get("tool_calls") or []:
                    if not isinstance(call, dict) or call.get("id") is None:
                        continue
                    function = call.get("function")
                    name = function.get("name") if isinstance(function, dict) else None
                    tool_names_by_id[str(call["id"])] = name
                for tool_call_id in missing_ids:
                    repaired.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": json.dumps({
                            "error": INTERRUPTED_TOOL_RESULT_NOTICE,
                            "tool_name": tool_names_by_id.get(tool_call_id),
                        }, ensure_ascii=False),
                    })
                    changed = True
                if missing_ids:
                    logger.warning(
                        "Repaired incomplete tool-call history for chat_id=%s missing_tool_call_ids=%s",
                        chat_id,
                        missing_ids,
                    )
                continue

            if message.get("role") == "tool":
                changed = True
                logger.warning(
                    "Dropping orphan tool result from history for chat_id=%s tool_call_id=%s",
                    chat_id,
                    message.get("tool_call_id"),
                )
                index += 1
                continue

            if message.get("role") == "function":
                changed = True
                fn_name = str(message.get("name") or "unknown")
                fn_content = self._tool_result_content(message.get("content"))
                logger.warning(
                    "Migrating legacy function-role message to user role for chat_id=%s function=%s",
                    chat_id,
                    fn_name,
                )
                repaired.append({
                    "role": "user",
                    "content": f"Function {fn_name} returned: {fn_content}",
                })
                index += 1
                continue

            repaired.append(message)
            index += 1

        if changed:
            self.conversations[chat_id] = repaired

    def _get_chat_states(self) -> ChatStateRegistry:
        """Lazily creates and returns this instance's ChatStateRegistry, so
        tests that build OpenAIHelper via object.__new__ (bypassing __init__)
        still get a working registry on first attribute access.

        Also runs a throttled, cheap-unless-due sweep of idle/over-capacity
        chat states (ChatStateRegistry.maybe_sweep): this accessor is the one
        chokepoint every property below, plus _chat_lock/_mutable_history, go
        through, so it is the natural place for the lazy-sweep-at-access
        design chosen for periodic cleanup (see docs/improvement_2026-09-25/
        T11-plan.md §4) instead of a new core background-task loop.
        """
        registry = self.__dict__.get('_chat_states')
        if registry is None:
            registry = ChatStateRegistry()
            self.__dict__['_chat_states'] = registry
        config = getattr(self, 'config', None)
        max_age_minutes = config.get('max_conversation_age_minutes') if isinstance(config, dict) else None
        if max_age_minutes is not None:
            registry.maybe_sweep(datetime.datetime.now(), max_age_minutes=max_age_minutes)
        return registry

    # tests/test_compat_state_views_guard.py pins the current count of self.<name>
    # accesses to these 10 compat properties in this file (and helper.<name> in
    # bot/chat_run.py / bot/openai_tool_handler.py) so it cannot grow silently.
    @property
    def conversations(self):
        return _FieldView(self._get_chat_states(), 'history', None)

    @conversations.setter
    def conversations(self, value):
        _FieldView(self._get_chat_states(), 'history', None).replace(value)

    @property
    def loaded_conversation_sessions(self):
        return _FieldView(self._get_chat_states(), 'session_id', _UNSET)

    @loaded_conversation_sessions.setter
    def loaded_conversation_sessions(self, value):
        _FieldView(self._get_chat_states(), 'session_id', _UNSET).replace(value)

    @property
    def last_updated(self):
        return _FieldView(self._get_chat_states(), 'last_updated', None)

    @last_updated.setter
    def last_updated(self, value):
        _FieldView(self._get_chat_states(), 'last_updated', None).replace(value)

    @property
    def _chat_request_models(self):
        return _FieldView(self._get_chat_states(), 'request_model', None)

    @_chat_request_models.setter
    def _chat_request_models(self, value):
        _FieldView(self._get_chat_states(), 'request_model', None).replace(value)

    @property
    def _chat_request_usage_split(self):
        # Sentinel is _UNSET, not None: None is itself a legitimate stored
        # value here (reset at the top of every turn, see
        # _common_get_chat_response next to the _chat_request_models write) --
        # see ConversationState.usage_split's comment in conversation_state.py.
        return _FieldView(self._get_chat_states(), 'usage_split', _UNSET)

    @_chat_request_usage_split.setter
    def _chat_request_usage_split(self, value):
        _FieldView(self._get_chat_states(), 'usage_split', _UNSET).replace(value)

    @property
    def _chat_request_extra_tokens(self):
        return _FieldView(self._get_chat_states(), 'extra_tokens', 0)

    @_chat_request_extra_tokens.setter
    def _chat_request_extra_tokens(self, value):
        _FieldView(self._get_chat_states(), 'extra_tokens', 0).replace(value)

    @property
    def _gate_fired(self):
        return _FieldView(self._get_chat_states(), 'gate_fired', False)

    @_gate_fired.setter
    def _gate_fired(self, value):
        _FieldView(self._get_chat_states(), 'gate_fired', False).replace(value)

    @property
    def _last_summary_at(self):
        return _FieldView(self._get_chat_states(), 'last_summary_at', None)

    @_last_summary_at.setter
    def _last_summary_at(self, value):
        _FieldView(self._get_chat_states(), 'last_summary_at', None).replace(value)

    @property
    def _chat_request_tool_routing(self):
        return _FieldView(self._get_chat_states(), 'tool_routing', None)

    @_chat_request_tool_routing.setter
    def _chat_request_tool_routing(self, value):
        _FieldView(self._get_chat_states(), 'tool_routing', None).replace(value)

    @property
    def _per_chat_locks(self):
        # 'unset' (None) never actually occurs in practice: ConversationState
        # .lock's default_factory always creates a real Lock, so __contains__
        # reduces to "record exists for this key". A setter exists (beyond
        # what the master plan's file-list literally requires) because
        # tests/test_openai_helper_session_api.py's _make_helper() reassigns
        # this whole dict, like it does for the other 8.
        return _FieldView(self._get_chat_states(), 'lock', None)

    @_per_chat_locks.setter
    def _per_chat_locks(self, value):
        _FieldView(self._get_chat_states(), 'lock', None).replace(value)

    async def _chat_lock(self, chat_id) -> asyncio.Lock:
        """Per-chat asyncio.Lock guarding mutations of self.conversations.

        Why: telegram_bot.process_message holds a per-conversation lock for
        the prompt path, but callback queries, inline handlers and plugin
        commands may call top-level OpenAIHelper methods independently for
        the same chat_id. Holding this lock around top-level entry points
        (get_chat_response, get_chat_response_stream, interpret_image*) keeps
        mutations of conversations[chat_id] serialized for that chat_id.
        Note: do not acquire this lock in inner helpers — asyncio.Lock is
        not reentrant and the recursive call paths (handle_function_call,
        retry helpers) would deadlock.

        T11: creating the per-chat Lock used to need a double-checked-locking
        guard (_chat_locks_guard) because two coroutines could race to create
        the first lock for a chat_id. ChatStateRegistry.get_or_create() is a
        plain dict operation with no ``await`` point, so that race is now
        structurally impossible and the guard is gone, not preserved.
        """
        return self._get_chat_states().get_or_create(self._chat_state_key(chat_id)).lock

    @asynccontextmanager
    async def _hold_chat_lock(self, state_key):
        while True:
            lock = self._get_chat_states().get_or_create(state_key).lock
            await lock.acquire()
            if self._get_chat_states().get_or_create(state_key).lock is lock:
                break
            lock.release()
        try:
            yield
        finally:
            lock.release()
            self._get_chat_states().flush_pending_eviction(state_key)

    @asynccontextmanager
    async def _acquire_chat_lock(self, chat_id, state_key=None):
        effective_key = state_key if state_key is not None else self._chat_state_key(chat_id)
        if self._chat_lock_bypass_enabled(chat_id) or _CHAT_STATE_KEY.get() == effective_key:
            yield effective_key
            return
        async with self._hold_chat_lock(effective_key):
            token = _CHAT_STATE_KEY.set(effective_key)
            try:
                yield effective_key
            finally:
                _CHAT_STATE_KEY.reset(token)

    def _chat_state_key(self, chat_id):
        return _CHAT_STATE_KEY.get() or _CHAT_STATE_SCOPE_KEY.get() or chat_id

    def turn_state_key(self, chat_id):
        """Ключ замка истории текущего хода: по нему session_history_lock дождётся конца хода."""
        return self._chat_state_key(chat_id)

    def get_last_chat_model(self, chat_id) -> str | None:
        """Public accessor for the model actually used in the most recent
        chat turn for ``chat_id``. Reflects the automatic switch to
        ``big_model_to_use`` when the conversation exceeds the context
        budget (see the ``_chat_request_models`` write next to this method).
        """
        return self._chat_request_models.get(self._chat_state_key(chat_id))

    def get_last_chat_usage_split(self, chat_id) -> tuple[int, int] | None:
        """Public accessor for the (prompt_tokens, completion_tokens) split
        of the most recent chat turn for ``chat_id``. None when the split is
        unknown or incomplete (e.g. a streaming turn, or a turn where at
        least one round trip did not report usage) -- callers should fall
        back to a blended/legacy price in that case.
        """
        return self._chat_request_usage_split.get(self._chat_state_key(chat_id))

    def _get_steering_queue(self) -> SteeringQueue:
        queue = self.__dict__.get('_steering_queue')
        if queue is None:
            queue = SteeringQueue()
            self.__dict__['_steering_queue'] = queue
        return queue

    def enqueue_steering_message(
        self,
        chat_id: int,
        text: str,
        *,
        raw_text: str | None = None,
        user_id: int | None = None,
        session_id: str | None = None,
        update: Any = None,
        context: Any = None,
        message_id: int | None = None,
        message_timestamp: float | None = None,
        mode: SteeringMode = "steer",
    ) -> int:
        item = SteeringMessage(
            text=text,
            raw_text=text if raw_text is None else raw_text,
            chat_id=chat_id,
            user_id=user_id,
            session_id=session_id,
            update=update,
            context=context,
            message_id=message_id,
            message_timestamp=time.time() if message_timestamp is None else message_timestamp,
            mode=mode,
        )
        return self._get_steering_queue().enqueue(chat_id, item)

    def drain_steering_messages(
        self,
        chat_id: int,
        *,
        session_id: str | None = None,
        mode: SteeringMode | None = None,
        exact_session: bool = False,
    ) -> list[SteeringMessage]:
        return self._get_steering_queue().drain(chat_id, session_id=session_id, mode=mode, exact_session=exact_session)

    def snapshot_steering_messages(self, chat_id: int, *, session_id: str | None, user_id: int) -> list[SteeringMessage]:
        return self._get_steering_queue().snapshot(chat_id, session_id=session_id, user_id=user_id)

    def remove_queued_steering_message(self, chat_id: int, *, session_id: str | None, user_id: int, message_id: int) -> bool:
        return self._get_steering_queue().remove_queued(chat_id, session_id=session_id, user_id=user_id, message_id=message_id)

    def count_steering_messages(self, chat_id: int) -> int:
        return self._get_steering_queue().count(chat_id)

    def clear_steering_messages(self, chat_id: int) -> None:
        self._get_steering_queue().clear(chat_id)

    async def classify_mid_run_message(
        self,
        *,
        user_message: str,
        current_task_summary: str = "",
        recent_tool_activity: str = "",
    ) -> SteeringDecision:
        config = getattr(self, 'config', None) or {}
        return await _classify_mid_run_message(
            helper=self,
            user_message=user_message,
            current_task_summary=current_task_summary,
            recent_tool_activity=recent_tool_activity,
            enabled=bool(config.get('steering_router_enabled', True)),
            model=config.get('steering_router_model') or None,
            timeout_seconds=config.get(
                'steering_router_timeout_seconds',
                DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS,
            ),
            gateway_client=getattr(self, 'gateway_client', None),
            decisions_model=config.get('tool_router_model') or None,
        )

    def _get_side_exchange_buffer(self) -> SideExchangeBuffer:
        buf = self.__dict__.get('_side_exchange_buffer')
        if buf is None:
            buf = SideExchangeBuffer()
            self.__dict__['_side_exchange_buffer'] = buf
        return buf

    def append_side_exchange(
        self,
        chat_id: int,
        user_text: str,
        assistant_text: str,
        *,
        session_id: str | None = None,
    ) -> int:
        item = SideExchange(
            user_text=user_text,
            assistant_text=assistant_text,
            session_id=session_id,
        )
        return self._get_side_exchange_buffer().append(chat_id, item)

    def drain_side_exchanges(
        self,
        chat_id: int,
        *,
        session_id: str | None = None,
    ) -> list[SideExchange]:
        return self._get_side_exchange_buffer().drain(chat_id, session_id=session_id)

    def clear_side_exchanges(self, chat_id: int) -> None:
        self._get_side_exchange_buffer().clear(chat_id)

    def _append_side_exchanges_to_history(
        self,
        chat_id: int,
        items: list[SideExchange],
    ) -> None:
        state_key = self._chat_state_key(chat_id)
        state = self._get_chat_states().get_or_create(state_key)
        if state.history is None:
            state.history = []
        added = 0
        for item in items:
            user_text = item.user_text.strip() if isinstance(item.user_text, str) else ""
            assistant_text = item.assistant_text.strip() if isinstance(item.assistant_text, str) else ""
            if user_text and assistant_text:
                state.history.append({"role": "user", "content": user_text})
                state.history.append({"role": "assistant", "content": assistant_text})
                added += 2
        state.message_seq += added

    async def flush_side_exchanges(
        self,
        chat_id: int,
        *,
        session_id: str | None = None,
    ) -> list[SideExchange]:
        items = self.drain_side_exchanges(chat_id, session_id=session_id)
        if not items:
            return []
        if getattr(self, "db", None) is not None and hasattr(self, "record_plugin_exchange"):
            for item in items:
                user_text = item.user_text.strip() if isinstance(item.user_text, str) else ""
                assistant_text = item.assistant_text.strip() if isinstance(item.assistant_text, str) else ""
                if user_text and assistant_text:
                    await self.record_plugin_exchange(
                        chat_id,
                        user_text,
                        assistant_text,
                        session_id=session_id if session_id is not None else item.session_id,
                    )
        else:
            self._append_side_exchanges_to_history(chat_id, items)
        return items

    @staticmethod
    def _strip_trailing_incomplete_tool_tail(messages: list[dict]) -> tuple[list[dict], int]:
        cleaned = list(messages)
        removed = 0
        while cleaned:
            tool_start = len(cleaned)
            while (
                tool_start > 0
                and isinstance(cleaned[tool_start - 1], dict)
                and cleaned[tool_start - 1].get("role") == "tool"
            ):
                tool_start -= 1

            prev = cleaned[tool_start - 1] if tool_start > 0 else None
            expected_ids = (
                HistoryStateMixin._tool_call_ids(prev)
                if isinstance(prev, dict) and prev.get("role") == "assistant"
                else []
            )
            if expected_ids:
                answered_ids = {
                    str(msg.get("tool_call_id"))
                    for msg in cleaned[tool_start:]
                    if isinstance(msg, dict) and msg.get("tool_call_id")
                }
                if all(call_id in answered_ids for call_id in expected_ids):
                    break
                drop_count = len(cleaned) - (tool_start - 1)
                del cleaned[tool_start - 1:]
                removed += drop_count
                continue

            if tool_start < len(cleaned):
                drop_count = len(cleaned) - tool_start
                del cleaned[tool_start:]
                removed += drop_count
                continue

            break
        return cleaned, removed

    def sanitize_incomplete_tool_calls(self, chat_id: int) -> int:
        state = self._get_chat_states().peek(self._chat_state_key(chat_id))
        if state is None or not isinstance(state.history, list):
            return 0
        _cleaned, removed = self._strip_trailing_incomplete_tool_tail(state.history)
        if removed > 0:
            del state.history[-removed:]
            logger.warning(
                "Sanitized %d trailing incomplete tool-call message(s) for chat_id=%s",
                removed,
                chat_id,
            )
        return removed

    async def answer_side_question(
        self,
        chat_id: int,
        question: str,
        *,
        user_id: int | None = None,
        session_id: str | None = None,
        conversation_state_key: Any = None,
    ) -> str:
        question_text = (question or "").strip()
        if not question_text:
            return ""

        state_key = (
            conversation_state_key
            if conversation_state_key is not None
            else self._chat_state_key(chat_id)
        )
        state = self._get_chat_states().peek(state_key)
        snapshot = list(state.history) if state is not None and isinstance(state.history, list) else []

        safe_history, _ = self._strip_trailing_incomplete_tool_tail(snapshot)

        request_models = getattr(self, "_chat_request_models", None)
        model_to_use = request_models.get(state_key) if request_models is not None else None
        if not model_to_use:
            try:
                model_to_use = await self.get_current_model_async(
                    user_id=user_id,
                    session_id=session_id,
                )
            except Exception:
                model_to_use = (getattr(self, "config", None) or {}).get("model")
        if not model_to_use:
            model_to_use = (getattr(self, "config", None) or {}).get("model") or ""

        messages = [
            *safe_history,
            {"role": "system", "content": SIDE_QUESTION_SYSTEM_PROMPT},
            {"role": "user", "content": question_text},
        ]

        try:
            response = await self.chat_completion(
                model=model_to_use,
                messages=messages,
                stream=False,
                kind="side_question",
                usage_user_id=user_id,
                usage_source="chat",
            )
        except Exception as exc:
            logger.warning(
                "Side question completion failed for chat_id=%s: %s",
                chat_id,
                log_exception_shape(exc),
            )
            return ""

        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        choices = getattr(response, "choices", None)
        if choices:
            first = choices[0]
            msg = getattr(first, "message", None)
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                return content.strip()
        return text.strip() if isinstance(text, str) else ""

    def _get_active_tool_batches(self) -> dict[Any, int]:
        batches = self.__dict__.get('_active_tool_batches')
        if batches is None:
            batches = {}
            self.__dict__['_active_tool_batches'] = batches
        return batches

    def mark_tool_batch_start(self, chat_id: int) -> None:
        batches = self._get_active_tool_batches()
        batches[chat_id] = batches.get(chat_id, 0) + 1

    def mark_tool_batch_end(self, chat_id: int) -> None:
        batches = self._get_active_tool_batches()
        remaining = batches.get(chat_id, 0) - 1
        if remaining > 0:
            batches[chat_id] = remaining
        else:
            batches.pop(chat_id, None)

    def is_tool_batch_active(self, chat_id: int) -> bool:
        return self._get_active_tool_batches().get(chat_id, 0) > 0

    def append_steering_to_history(self, chat_id: int, texts: list[str]) -> None:
        cleaned = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
        if not cleaned:
            return
        state_key = self._chat_state_key(chat_id)
        state = self._get_chat_states().get_or_create(state_key)
        if state.history is None:
            state.history = []
        for text in cleaned:
            state.history.append({"role": "user", "content": text})
        state.message_seq += len(cleaned)

    def _mutable_history(self, chat_id) -> list:
        """Returns the live history list for chat_id, creating an empty one if
        this is the first write this turn. Used by openai_tool_handler.py's
        _conversation_messages(), which needs to .append() through the cache
        (unlike history_snapshot(), which returns a defensive copy).
        """
        state = self._get_chat_states().get_or_create(self._chat_state_key(chat_id))
        if state.history is None:
            state.history = []
        return state.history

    def history_session_id(self, chat_id) -> str | None:
        """Return the session associated with the cached history."""
        return self.loaded_conversation_sessions.get(self._chat_state_key(chat_id))

    def history_snapshot(self, chat_id) -> list[dict] | None:
        """Public read-only access to the warm cache of chat_id's history.
        None means a cold cache -- the caller should read the history from
        the DB and pass it to load_session().

        Returns a shallow copy, like _snapshot_chat_state's "conversation"
        entry: appending to or reordering the returned list cannot corrupt
        the cache. The message dicts inside are still shared, so do not
        mutate them in place either -- write through load_session().
        """
        cached = self.conversations.get(self._chat_state_key(chat_id))
        return None if cached is None else list(cached)

    def session_history_lock(self, chat_id):
        """Serialize session switching with requests using the same history."""
        return self._acquire_chat_lock(chat_id)

    def load_session(self, chat_id, session_id: str | None, messages: list[dict]) -> list[dict]:
        """(Re)fills the history cache for chat_id with messages (usually just
        read from the DB) and remembers session_id as the loaded session for
        chat_id. Image payloads are stripped to a text placeholder before
        caching, same as every other place in this class that populates
        self.conversations from the DB (_messages_without_image_payloads).
        Returns the cached (already-stripped) list so the caller can pass it
        straight along (e.g. into replace_system_message via the cache).
        """
        state_key = self._chat_state_key(chat_id)
        cached = self._messages_without_image_payloads(list(messages))
        self.conversations[state_key] = cached
        self.loaded_conversation_sessions[state_key] = session_id
        return cached

    async def replace_system_message(
        self,
        chat_id,
        content: str,
        *,
        mode_key: str | None = None,
        parse_mode: str = 'HTML',
        temperature: float | None = None,
        max_tokens_percent: int = 80,
    ) -> str | None:
        """Inserts/replaces the first system message in chat_id's cache and
        saves the result to the DB. Requires load_session() to have already
        been called this turn (session_id is read from
        loaded_conversation_sessions, not passed explicitly -- same as the
        original bot/telegram_bot.py code unconditionally overwriting it
        after inserting the system message).
        temperature=None -> falls back to self.config['temperature'] (the
        same default as mode_data.get('temperature', self.config['temperature'])
        in the original bot code).
        Returns the session_id it was saved under (or None on failure), like
        _save_conversation_context.
        """
        async with self._acquire_chat_lock(chat_id) as state_key:
            current_context = self.conversations.get(state_key) or []
            session_id = self.loaded_conversation_sessions.get(state_key)
            system_message: dict = {"role": "system", "content": content}
            if mode_key is not None:
                system_message["mode_key"] = mode_key
            if current_context and current_context[0].get('role') == 'system':
                current_context[0] = system_message
            else:
                current_context.insert(0, system_message)
            self.conversations[state_key] = current_context
            if temperature is None:
                temperature = self.config['temperature']
            return await self._save_conversation_context(
                chat_id, {'messages': current_context}, parse_mode, temperature,
                max_tokens_percent, session_id,
            )

    def evict(self, chat_id) -> None:
        """Public wrapper for _clear_chat_state: drops all per-chat state for
        chat_id (conversations, last_updated, loaded_conversation_sessions,
        per-turn usage/model bookkeeping, the per-chat lock).
        """
        self._clear_chat_state(chat_id)

    def chat_state_scope(self, state_key):
        """Public alias for _with_chat_state: a context manager that
        temporarily overrides the effective chat key (see _chat_state_key)
        with state_key -- used for parallel processing of deferred messages
        in a new session.
        """
        return self._with_chat_state(state_key)

    @contextmanager
    def _with_chat_state(self, state_key):
        token = _CHAT_STATE_SCOPE_KEY.set(state_key)
        try:
            yield
        finally:
            _CHAT_STATE_SCOPE_KEY.reset(token)

    def _emit_turn_end(self, stats_token, user_id, session_id):
        stats = _TURN_STATS.get()
        slog = getattr(self, 'session_logger', None)
        try:
            if slog is not None and stats is not None:
                wall_ms = int((time.monotonic() - stats['start']) * 1000)
                slog.record({'type': 'turn_end', 'round_trips': stats['round_trips'],
                             'llm_ms_total': stats['llm_ms'], 'mutator_ms_total': stats['mutator_ms'],
                             'wall_ms': wall_ms})
                schedule_flush = getattr(slog, "schedule_flush_summary", None)
                if callable(schedule_flush):
                    schedule_flush(user_id, session_id)
                else:
                    try:
                        asyncio.create_task(slog.flush_summary(user_id, session_id))
                    except RuntimeError:
                        pass
        finally:
            try:
                _TURN_STATS.reset(stats_token)
            except Exception:
                pass

    def _chat_lock_bypass_enabled(self, chat_id) -> bool:
        bypass_chat_id = _CHAT_LOCK_BYPASS_CHAT_ID.get()
        return bypass_chat_id is not None and str(bypass_chat_id) == str(chat_id)

    @contextmanager
    def _without_chat_lock(self, chat_id):
        token = _CHAT_LOCK_BYPASS_CHAT_ID.set(chat_id)
        try:
            yield
        finally:
            _CHAT_LOCK_BYPASS_CHAT_ID.reset(token)

    def _clear_chat_state(self, chat_id) -> None:
        """Drop all per-chat state for chat_id.

        Why: conversations / last_updated / loaded_conversation_sessions /
        extra token usage share the same chat_id key.
        Clearing only one of them leaves the others stale.

        T11: this now evicts one whole ConversationState record instead of
        pop()ing 7+ dicts individually, which also fixes a pre-T11 leak --
        gate_fired/last_summary_at were never included in that pop list and
        so were never cleared. Dropping the whole record clears them too.
        """
        self._get_chat_states().evict(chat_id)
