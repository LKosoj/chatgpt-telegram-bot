from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

from .ai_provider import ProviderStreamError
from .tool_loop_policies import (
    ASK_USER_TOOL_NAME as ASK_USER_TOOL_NAME,
    DANGEROUS_TOOL_NAMES as DANGEROUS_TOOL_NAMES,
    DEFAULT_TOOL_LOOP_POLICY,
    DELIVERY_GRACE_ROUNDS as DELIVERY_GRACE_ROUNDS,
    DELIVERY_PLUGIN_PREFIX as DELIVERY_PLUGIN_PREFIX,
    DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT as DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT,
    DELIVERY_REPAIR_ESCALATED_PROMPT as DELIVERY_REPAIR_ESCALATED_PROMPT,
    DELIVERY_REPAIR_MAX_ATTEMPTS as DELIVERY_REPAIR_MAX_ATTEMPTS,
    DELIVERY_REPAIR_PROMPT as DELIVERY_REPAIR_PROMPT,
    DELIVERY_TOOL_NAME as DELIVERY_TOOL_NAME,
    MANAGE_PLAN_TOOL_NAME as MANAGE_PLAN_TOOL_NAME,
    REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION as REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION,
    ToolLoopPolicy,
    _filter_tools_by_name as _filter_tools_by_name,
    _filter_tools_to_names as _filter_tools_to_names,
    _has_tool_specs as _has_tool_specs,
    _tainted_plugin_ids as _tainted_plugin_ids,
    _to_canonical_tool_name,
    _tool_spec_name as _tool_spec_name,
    is_dangerous_tool as is_dangerous_tool,
)
from .tool_result import (
    _artifact_path,
    direct_result_payload as _normalized_direct_result_payload,
    normalize_tool_result,
)
from .ai_events import (
    AIToolCall,
    AIToolExecutionEnd,
    AIToolExecutionStart,
    AIToolResult,
    event_to_log_dict,
)
from .ai_providers.openai_compatible import (
    stream_chunk_finish_reason,
    stream_chunk_has_choice,
    stream_chunk_text_delta,
    stream_chunk_tool_call_deltas,
)
from .chat_response_utils import (
    response_prompt_completion_tokens as _response_prompt_completion_tokens,
)
from .context_compaction import (
    DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS,
    DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS,
    compact_old_tool_outputs,
    count_messages_tokens,
)
from .session_logger import get_trace
from .utils import is_direct_result

logger = logging.getLogger(__name__)

FRAMEWORK_TOOL_ARGS = {"chat_id", "user_id", "message_id", "request_context"}
STEERING_REENTRY_PROMPT = (
    "The user sent an additional clarification while your previous tool step was running "
    "(included above as the latest user message(s)). Factor this clarification into your "
    "next step or final answer. If you have an active task plan and this clarification "
    "changes the approach, steps, or success criteria, update the plan first before continuing."
)
TOOL_LOOP_METER_PREFIX = "[meter]"


def _compact_event_content(value, limit: int = 1000) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "... [truncated]"


def _strip_framework_tool_args(args: dict) -> None:
    for key in FRAMEWORK_TOOL_ARGS:
        args.pop(key, None)


def _resolve_tool_plugin_id(helper, function_name: str) -> str | None:
    try:
        pm = getattr(helper, "plugin_manager", None)
        resolver = getattr(pm, "get_plugin_name_by_function_name", None)
        if callable(resolver):
            try:
                plugin_id = resolver(function_name)
            except Exception:
                plugin_id = None
            if isinstance(plugin_id, str) and plugin_id:
                return plugin_id
        if isinstance(function_name, str) and "." in function_name:
            prefix = function_name.split(".", 1)[0]
            return prefix or None
        return None
    except Exception:
        return None


def _resolve_chat_mode(helper, chat_id) -> str | None:
    if chat_id is None:
        return None
    try:
        conversations = getattr(helper, "conversations", None)
        if not isinstance(conversations, dict):
            return None
        messages = conversations.get(_chat_state_key(helper, chat_id))
        if not isinstance(messages, (list, tuple)):
            return None
        system_msg = next(
            (msg for msg in messages if isinstance(msg, dict) and msg.get("role") == "system"),
            None,
        )
        if not system_msg:
            return None
        mode_key = system_msg.get("mode_key")
        if isinstance(mode_key, str) and mode_key:
            return mode_key
        registry = getattr(helper, "chat_modes_registry", None)
        if registry is None:
            return None
        get_mode_key = getattr(registry, "get_mode_key_by_system_prompt", None)
        if not callable(get_mode_key):
            return None
        resolved = get_mode_key(system_msg.get("content"))
        if isinstance(resolved, str) and resolved:
            return resolved
        return None
    except Exception:
        return None


_TRUNCATED_PAYLOAD_KEYS = ("truncated", "output_truncated", "stdout_truncated", "stderr_truncated")


def _detect_tool_output_truncated(normalized) -> bool:
    if normalized is None:
        return False
    payload = getattr(normalized, "payload", None)
    if isinstance(payload, dict):
        for key in _TRUNCATED_PAYLOAD_KEYS:
            if payload.get(key):
                return True
    content = getattr(normalized, "content", None)
    if isinstance(content, str) and ("... [truncated]" in content or "...[truncated " in content):
        return True
    return False


def _positive_int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _tool_call_batch_semaphore() -> asyncio.Semaphore:
    """Bound on parallel tool calls within ONE model batch, i.e. one chat.

    Tool calls only ever run concurrently inside a single
    ``_execute_prepared_tool_calls`` call, so a fresh semaphore per batch is
    exactly a per-chat bound — no keyed registry, nothing to evict, no loop
    affinity to track.
    """
    return asyncio.Semaphore(_positive_int_env("TOOL_CALL_PARALLELISM", 5))


def _tool_call_global_semaphore(helper) -> asyncio.Semaphore:
    """Process-wide ceiling on parallel tool execution, shared by all chats.

    Why: the per-batch bound alone lets N concurrent chats fan out N×limit
    subprocess/HTTP jobs. This second gate caps the total so one busy chat
    cannot starve the event loop, while the per-batch gate keeps a single
    chat from occupying every global slot.

    Lazy-init keeps the semaphore bound to the current loop — если loop
    пересоздан (restart, отдельные тесты), привязанный к мёртвому loop
    Semaphore поднимет RuntimeError; поэтому проверяем id(loop) и
    пересоздаём по необходимости.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    cached = getattr(helper, "_tool_call_global_semaphore_bundle", None)
    if cached is not None and loop is not None and cached[0] is loop:
        return cached[1]
    sem = asyncio.Semaphore(_positive_int_env("TOOL_CALL_GLOBAL_PARALLELISM", 20))
    if loop is not None:
        helper._tool_call_global_semaphore_bundle = (loop, sem)
    helper._tool_call_global_semaphore = sem
    return sem


@asynccontextmanager
async def _tool_call_slot(semaphore, global_semaphore):
    """Acquire the per-batch slot first, then the process-wide one.

    Order matters: taking the batch slot first means a single chat can never
    hold more than its own limit of places in the global queue.
    """
    async with semaphore:
        if global_semaphore is None:
            yield
            return
        async with global_semaphore:
            yield


async def _call_function_bounded(
    helper,
    name,
    args,
    request_context,
    semaphore,
    tool_call_id=None,
    model_name=None,
    global_semaphore=None,
):
    async with _tool_call_slot(semaphore, global_semaphore):
        without_chat_lock = getattr(helper, "_without_chat_lock", None)
        parsed_tool_args = None
        try:
            candidate_args = json.loads(args) if isinstance(args, str) else args
            if isinstance(candidate_args, dict):
                parsed_tool_args = candidate_args
        except (TypeError, json.JSONDecodeError):
            parsed_tool_args = None
        tool_chat_id = parsed_tool_args.get("chat_id") if parsed_tool_args is not None else None
        tool_user_id = (
            getattr(request_context, "user_id", None)
            or (parsed_tool_args.get("user_id") if parsed_tool_args is not None else None)
            or tool_chat_id
        )
        usage_scope_factory = getattr(helper, "usage_recording_scope", None)
        usage_scope_cm = (
            usage_scope_factory(user_id=tool_user_id, source="plugin", suppress=False)
            if callable(usage_scope_factory)
            else nullcontext()
        )
        slog = getattr(helper, "session_logger", None)
        start = time.monotonic()
        ok = False
        error = None
        result_content = ""
        normalized = None
        tool_call_id_text = str(tool_call_id) if tool_call_id is not None else ""
        arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
        _record_session_event(
            helper,
            event_to_log_dict(AIToolExecutionStart(
                tool_call=AIToolCall(
                    id=tool_call_id_text,
                    name=name,
                    arguments=arguments,
                    model_name=model_name,
                )
            )),
        )
        try:
            with usage_scope_cm:
                if callable(without_chat_lock) and tool_chat_id is not None:
                    with without_chat_lock(tool_chat_id):
                        result = await helper.plugin_manager.call_function(
                            name, helper, args, request_context=request_context
                        )
                else:
                    result = await helper.plugin_manager.call_function(
                        name, helper, args, request_context=request_context
                    )
            normalized = normalize_tool_result(result, tool_name=name)
            ok = normalized.success
            error = normalized.error
            result_content = _compact_event_content(result)
            return result
        except asyncio.CancelledError:
            ok = False
            error = "cancelled"
            raise
        except Exception as exc:
            ok = False
            error = str(exc)
            raise
        finally:
            duration_ms = int((time.monotonic() - start) * 1000)
            try:
                norm_content = getattr(normalized, "content", None)
                output_chars = len(norm_content) if isinstance(norm_content, str) else 0
                truncated = _detect_tool_output_truncated(normalized)
                plugin_id = _resolve_tool_plugin_id(helper, name)
                effective_chat_id = (
                    tool_chat_id
                    if tool_chat_id is not None
                    else getattr(request_context, "chat_id", None)
                )
                chat_mode = _resolve_chat_mode(helper, effective_chat_id)
                logger.info(
                    "Tool execution function_name=%s plugin_id=%s chat_mode=%s ok=%s output_chars=%d truncated=%s duration_ms=%d",
                    name,
                    plugin_id,
                    chat_mode,
                    ok,
                    output_chars,
                    truncated,
                    duration_ms,
                )
            except Exception:
                pass
            if slog is not None and get_trace() is not None:
                _record_session_event(
                    helper,
                    event_to_log_dict(AIToolExecutionEnd(
                        result=AIToolResult(
                            tool_call_id=tool_call_id_text or None,
                            name=name,
                            ok=ok,
                            content=result_content,
                            error=error,
                        ),
                        duration_ms=duration_ms,
                    )),
                )
                slog.record({'type': 'tool_exec', 'name': name,
                             'arguments': args, 'duration_ms': duration_ms,
                             'ok': ok, 'error': error})


async def _execute_prepared_tool_calls(
    helper,
    prepared,
    request_context,
    semaphore,
    global_semaphore=None,
    *,
    policy: ToolLoopPolicy = DEFAULT_TOOL_LOOP_POLICY,
):
    results = [None] * len(prepared)
    phases = policy.order_execution_phases(prepared)
    for phase in phases:
        if not phase:
            continue
        tasks = [
            _call_function_bounded(
                helper,
                name,
                args,
                request_context,
                semaphore,
                tool_call_id=_tool_call_id,
                model_name=model_name,
                global_semaphore=global_semaphore,
            )
            for _idx, (name, model_name, args, _canonical_args, _tool_call_id) in phase
        ]
        phase_results = await asyncio.gather(*tasks, return_exceptions=True)
        for (idx, _item), result in zip(phase, phase_results, strict=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            results[idx] = result
    return results


async def _list_user_sessions(db, user_id, *, is_active: int = 0):
    fn = getattr(db, "list_user_sessions_async", None)
    if fn is None:
        raise RuntimeError("Database.list_user_sessions_async is required in async tool flow")
    return await fn(user_id, is_active=is_active)


async def _get_conversation_context(db, user_id, session_id=None):
    fn = getattr(db, "get_conversation_context_async", None)
    if fn is None:
        raise RuntimeError("Database.get_conversation_context_async is required in async tool flow")
    return await fn(user_id, session_id)


async def _get_current_model(helper, user_id, *, session_id=None):
    fn = getattr(helper, "get_current_model_async", None)
    if fn is None:
        raise RuntimeError("OpenAIHelper.get_current_model_async is required in async tool flow")
    return await fn(user_id, session_id=session_id)


def _chat_state_key(helper, chat_id):
    get_state_key = getattr(helper, "_chat_state_key", None)
    if callable(get_state_key):
        return get_state_key(chat_id)
    return chat_id


def _conversation_messages(helper, chat_id):
    return helper._mutable_history(chat_id)


def _model_owner(chat_id, user_id, session_id):
    return chat_id if session_id else (user_id if user_id is not None else chat_id)


async def _reentry_session(helper, chat_id, user_id, request_context):
    session_id = getattr(request_context, "session_id", None)
    if session_id:
        try:
            _, _, _, max_tokens_percent, resolved_session_id = await _get_conversation_context(
                helper.db,
                chat_id,
                session_id,
            )
        except Exception as exc:
            logger.warning(
                "Failed to load request session %s for tool reentry error=%s",
                session_id,
                type(exc).__name__,
            )
            return session_id, 80
        return resolved_session_id or session_id, max_tokens_percent or 80

    session_owner = user_id if user_id is not None else chat_id
    sessions = await _list_user_sessions(helper.db, session_owner, is_active=1)
    active_session = next((s for s in sessions if s['is_active']), None)
    return (
        active_session['session_id'] if active_session else None,
        active_session['max_tokens_percent'] if active_session else 80,
    )


def _reentry_max_tokens(
    helper,
    chat_id,
    model,
    max_tokens_percent,
    messages,
    tools,
    *,
    token_count: int | None = None,
):
    max_tokens = helper.get_max_tokens(model, max_tokens_percent, chat_id)
    check_budget = getattr(helper, "check_chat_request_budget", None)
    if not callable(check_budget):
        return max_tokens
    if token_count is not None:
        try:
            return check_budget(messages, tools, model, max_tokens, token_count=token_count)
        except TypeError:
            return check_budget(messages, tools, model, max_tokens)
    return check_budget(messages, tools, model, max_tokens)


SUPPRESS_REENTRY_TOOLS_KEY = "suppress_reentry_tools"
RETRY_PLAIN_TEXT_TOOL_INTENT_KEY = "retry_plain_text_tool_intent"
TOOL_INTENT_REPAIR_MAX_ATTEMPTS = 1
TOOL_INTENT_REPAIR_PROMPT = (
    "The previous assistant text narrated a future tool or skill action, but no tool was called. "
    "Treat that text as internal progress, not as a user-visible answer. If a tool is available "
    "and needed, call it now. If no suitable tool is available, answer directly or ask one concrete "
    "clarifying question. Do not say that you will call, load, use, or activate a tool later."
)
EN_SKILL_WORD_RE = r"skill(?:s)?"
TOOL_INTENT_TEXT_RE = re.compile(
    r"(?is)("
    r"позвольте\s+мне\s+(?:загрузить|подобрать|вызвать|использовать)|"
    r"(?:сейчас|сначала|далее)\s+(?:загружу|загрузим|подберу|вызову|использую|активирую)|"
    r"давайте\s+посмотрим.{0,80}(?:навык|навыки|инструмент|tools?|" + EN_SKILL_WORD_RE + r")|"
    r"(?:let me|i will|i'll)\s+(?:load|call|use|activate|find).{0,80}\b(?:skill|tool)\b"
    r")"
)
REFLECTION_NOTE_MAX_TOOLS = 5
REFLECTION_NOTE_PREFIX = "Tool error(s) in last batch: "
REFLECTION_NOTE_INSTRUCTION = (
    " Перед следующим действием объясни в одной фразе, что пошло не так и почему. "
    "Только после этого продолжай."
)
REPEATED_FAILURE_NOTE_PREFIX = "Repeated tool failure detected: "
REPEATED_FAILURE_NOTE_INSTRUCTION = (
    "Do not retry the same tool with the same arguments unchanged. "
    "Choose a different approach, change the arguments, or report the blocker."
)


def _format_reflection_note(failed_calls: list[tuple[str, str]]) -> str:
    """Build a short reflection note listing failed tools.

    Keeps total length under 400 chars (per spec): names are deduplicated and
    truncated to REFLECTION_NOTE_MAX_TOOLS; the instruction tail is fixed.
    """
    seen: list[str] = []
    for name, _err in failed_calls:
        if name and name not in seen:
            seen.append(name)
    visible = seen[:REFLECTION_NOTE_MAX_TOOLS]
    omitted = len(seen) - len(visible)
    names_part = ", ".join(visible)
    if omitted > 0:
        names_part = f"{names_part} (+{omitted} more)"
    return f"{REFLECTION_NOTE_PREFIX}{names_part}.{REFLECTION_NOTE_INSTRUCTION}"


def _canonical_tool_arguments(arguments: str) -> str:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return str(arguments or "").strip()
    if not isinstance(parsed, dict):
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalized_failure_text(error: str) -> str:
    return re.sub(r"\s+", " ", str(error or "").strip())[:240]


def _tool_failure_fingerprint(tool_name: str, canonical_arguments: str, error: str) -> tuple[str, str, str]:
    return (
        str(tool_name or ""),
        canonical_arguments,
        _normalized_failure_text(error),
    )


def _record_repeated_tool_failure(
    state: dict,
    prior_seen: set,
    tool_name: str,
    canonical_arguments: str,
    error: str,
) -> bool:
    fingerprint = _tool_failure_fingerprint(tool_name, canonical_arguments, error)
    escalated = state.setdefault("escalated", set())
    if fingerprint in prior_seen:
        if fingerprint in escalated:
            return False
        escalated.add(fingerprint)
        logger.warning("Repeated tool failure detected tool=%s", tool_name)
        return True
    return False


def _format_repeated_failure_note(
    repeated_calls: list[tuple[str, str]],
    *,
    extra_instruction: str = "",
) -> str:
    seen: list[str] = []
    for name, _err in repeated_calls:
        if name and name not in seen:
            seen.append(name)
    names_part = ", ".join(seen[:REFLECTION_NOTE_MAX_TOOLS])
    if len(seen) > REFLECTION_NOTE_MAX_TOOLS:
        names_part = f"{names_part} (+{len(seen) - REFLECTION_NOTE_MAX_TOOLS} more)"
    instruction = REPEATED_FAILURE_NOTE_INSTRUCTION + extra_instruction
    return f"{REPEATED_FAILURE_NOTE_PREFIX}{names_part}. {instruction}"


async def _prepend_stream_items(items, response):
    for item in items:
        yield item
    async for item in response:
        yield item


class _PrefixedStream:
    def __init__(self, item, response):
        self.item = item
        self.response = response
        self.offered_tool_names = getattr(response, "offered_tool_names", None)

    def __aiter__(self):
        return _prepend_stream_items((self.item,), self.response)

    def record_completed(self):
        record = getattr(self.response, "record_completed", None)
        if callable(record):
            record()

    async def aclose(self):
        close = getattr(self.response, "aclose", None)
        if callable(close):
            await close()


class _MixedToolStream:
    def __init__(self, items, response, dispatch, tools_used):
        self.items = items
        self.response = response
        self.dispatch = dispatch
        self.tools_used = tools_used
        self.offered_tool_names = getattr(response, "offered_tool_names", None)
        self._iterator = None

    def __aiter__(self):
        if self._iterator is None:
            self._iterator = self._iterate()
        return self._iterator

    async def aclose(self):
        try:
            if self._iterator is not None:
                await self._iterator.aclose()
        finally:
            close = getattr(self.response, "aclose", None)
            if callable(close):
                await close()

    async def _iterate(self):
        async for item in _prepend_stream_items(self.items, self.response):
            if item is None:
                continue
            if stream_chunk_tool_call_deltas(item):
                if stream_chunk_text_delta(item):
                    yield item
                result, self.tools_used = await self.dispatch(item, self.response)
                if is_direct_result(result):
                    yield result
                else:
                    try:
                        async for chunk in result:
                            yield chunk
                        self.tools_used = getattr(result, "tools_used", self.tools_used)
                    finally:
                        close = getattr(result, "aclose", None)
                        if callable(close):
                            await close()
                return
            yield item


async def _replay_stream_items(items):
    for item in items:
        yield item


def _stream_item_content(item) -> str:
    return stream_chunk_text_delta(item)


def _response_total_tokens(response) -> int:
    tokens = getattr(getattr(response, "usage", None), "total_tokens", 0) or 0
    try:
        return int(tokens)
    except (TypeError, ValueError):
        return 0


def _direct_result_payload(response) -> dict | None:
    return _normalized_direct_result_payload(response)


def _tool_calls_payload(tool_calls: list[dict]) -> list[dict]:
    return [
        {
            "tool_call_id": call.get("id"),
            "model_name": call.get("model_name"),
            "canonical_name": call.get("name"),
            "arguments": call.get("arguments"),
        }
        for call in tool_calls
    ]


def _tool_call_to_dict(helper, tool_call, index: int) -> dict:
    if isinstance(tool_call, AIToolCall):
        model_name = tool_call.model_name or tool_call.name
        return {
            "id": tool_call.id or f"call_{index}",
            "model_name": model_name,
            "name": _to_canonical_tool_name(helper.plugin_manager, tool_call.name),
            "arguments": tool_call.arguments or "",
        }

    function = getattr(tool_call, "function", None)
    model_name = getattr(function, "name", None) or ""
    return {
        "id": getattr(tool_call, "id", None) or f"call_{index}",
        "model_name": model_name,
        "name": _to_canonical_tool_name(helper.plugin_manager, model_name),
        "arguments": getattr(function, "arguments", None) or "",
    }


def _record_session_event(helper, event: dict) -> None:
    slog = getattr(helper, "session_logger", None)
    if slog is not None and get_trace() is not None:
        slog.record(event)


def _log_model_tool_calls(
    *,
    chat_id,
    model_to_use: str | None,
    stream: bool,
    tool_calls: list[dict],
) -> None:
    trace = get_trace()
    logger.info(
        "Model tool calls received request_id=%s chat_id=%s model=%s stream=%s count=%d",
        trace.turn_id if trace else None,
        chat_id,
        model_to_use,
        stream,
        len(tool_calls),
    )


def _suppressed_reentry_tools(tool_result) -> set[str]:
    payload = tool_result.payload if isinstance(tool_result.payload, dict) else {}
    raw = payload.get(SUPPRESS_REENTRY_TOOLS_KEY)
    if isinstance(raw, str):
        return {raw}
    if isinstance(raw, list):
        return {name for name in raw if isinstance(name, str) and name}
    return set()


def _requires_plain_text_tool_intent_retry(tool_result) -> bool:
    payload = tool_result.payload if isinstance(tool_result.payload, dict) else {}
    return bool(payload.get(RETRY_PLAIN_TEXT_TOOL_INTENT_KEY))


def _looks_like_plain_text_tool_intent(text) -> bool:
    return bool(TOOL_INTENT_TEXT_RE.search(str(text or "")))


_TEXT_PREVIEW_LIMIT = 600
_ARTIFACT_MANIFEST_LIMIT = 50
_DIRECT_RESULT_COMPACT_KEYS = (
    "kind",
    "format",
    "value",
    "file_path",
    "path",
    "output_path",
    "artifact_path",
    "url",
    "mime_type",
    "caption",
    "add_value",
    "file_size",
    "status",
    "verification_summary",
    "blocked_reason",
)
_DIRECT_RESULT_ARTIFACT_KEYS = (
    "kind",
    "format",
    "value",
    "file_path",
    "path",
    "output_path",
    "artifact_path",
    "url",
    "mime_type",
    "caption",
    "add_value",
    "file_size",
    "preserve_after_delivery",
)


def _append_artifact_entry(manifest: list[dict], seen_paths: set[str], entry: dict) -> None:
    path = _artifact_path(entry.get("path"))
    if not path or path in seen_paths:
        return
    seen_paths.add(path)
    manifest.append({k: v for k, v in entry.items() if v is not None})


def _artifact_manifest_message(manifest: list[dict]) -> str:
    visible = manifest[-_ARTIFACT_MANIFEST_LIMIT:]
    omitted = max(0, len(manifest) - len(visible))
    payload: dict[str, Any] = {
        "current_run_artifacts": visible,
        "instruction": (
            "Use these exact paths for artifacts created in this request. "
            "Do not discover artifacts by broad-listing shared directories. "
            "If inspection is needed, run bounded commands against specific paths from this manifest."
        ),
    }
    if omitted:
        payload["omitted_older_artifacts"] = omitted
    return "Current run artifact manifest:\n" + json.dumps(payload, ensure_ascii=False)


def _copy_known_keys(payload: dict, keys: tuple[str, ...]) -> dict:
    return {
        key: payload.get(key)
        for key in keys
        if payload.get(key) is not None
    }


def _compact_artifact_payload(payload: dict) -> dict:
    compact = _copy_known_keys(payload, _DIRECT_RESULT_ARTIFACT_KEYS)
    return compact or {
        key: value
        for key, value in payload.items()
        if key not in ("cleanup_skill", "cleanup_skills")
    }


def _compact_deferred_tool_response(response) -> str:
    """
    Replace a deferred direct_result payload with a compact summary suitable for
    LLM history. Keeps file paths and metadata so the model can reference results
    in subsequent steps, but drops large text bodies and binary blobs that would
    otherwise pollute context with thousands of tokens.
    """
    direct_result = _direct_result_payload(response) or {}
    compact: dict = {"result": "deferred"}
    for key, value in _copy_known_keys(direct_result, _DIRECT_RESULT_COMPACT_KEYS).items():
        if value != "":
            compact[key] = value

    text = direct_result.get("text")
    if isinstance(text, str) and text:
        compact["text_chars"] = len(text)
        if len(text) <= _TEXT_PREVIEW_LIMIT:
            compact["text"] = text
        else:
            compact["text_preview"] = text[:_TEXT_PREVIEW_LIMIT]

    artifacts = direct_result.get("artifacts")
    if isinstance(artifacts, list) and artifacts:
        compact_artifacts = [
            _compact_artifact_payload(item)
            for item in artifacts
            if isinstance(item, dict)
        ]
        compact["artifacts_count"] = len(compact_artifacts)
        if compact_artifacts:
            compact["artifacts"] = compact_artifacts
            compact["artifact_paths"] = [
                str(
                    item.get("value")
                    or item.get("file_path")
                    or item.get("path")
                    or item.get("output_path")
                    or item.get("artifact_path")
                    or ""
                )
                for item in compact_artifacts
                if (
                    item.get("value")
                    or item.get("file_path")
                    or item.get("path")
                    or item.get("output_path")
                    or item.get("artifact_path")
                )
            ]

    cleanup_skill = direct_result.get("cleanup_skill")
    if isinstance(cleanup_skill, dict):
        compact["cleanup_skill"] = cleanup_skill

    cleanup_skills = direct_result.get("cleanup_skills")
    if isinstance(cleanup_skills, list) and cleanup_skills:
        compact["cleanup_skills"] = [
            item for item in cleanup_skills if isinstance(item, dict)
        ]
        compact["cleanup_skills_count"] = len(compact["cleanup_skills"])

    return json.dumps(compact, ensure_ascii=False)


def _merge_direct_results_into_final(direct_results: list) -> dict:
    text_parts: list[str] = []
    artifacts: list[dict] = []
    cleanup_directives: list[dict] = []
    statuses: list[str] = []
    verification_summaries: list[str] = []
    blocked_reasons: list[str] = []
    for tool_response in direct_results:
        payload = tool_response
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if not isinstance(payload, dict):
            continue
        direct_result = _direct_result_payload(payload)
        if not direct_result:
            continue

        single_cleanup = direct_result.get("cleanup_skill")
        if isinstance(single_cleanup, dict):
            cleanup_directives.append(single_cleanup)
        many_cleanup = direct_result.get("cleanup_skills")
        if isinstance(many_cleanup, list):
            cleanup_directives.extend(item for item in many_cleanup if isinstance(item, dict))

        status = direct_result.get("status")
        if status:
            statuses.append(str(status))
        verification_summary = direct_result.get("verification_summary")
        if verification_summary:
            verification_summaries.append(str(verification_summary))
        blocked_reason = direct_result.get("blocked_reason")
        if blocked_reason:
            blocked_reasons.append(str(blocked_reason))

        kind = direct_result.get("kind")
        if kind == "final":
            text = direct_result.get("text")
            if text:
                text_parts.append(str(text))
            for artifact in direct_result.get("artifacts") or []:
                if isinstance(artifact, dict):
                    artifacts.append(artifact)
            continue
        if kind == "text":
            value = direct_result.get("add_value") or direct_result.get("value")
            if value:
                text_parts.append(str(value))
            continue
        if kind in ("file", "photo", "gif"):
            artifacts.append(_compact_artifact_payload(direct_result))
            continue
        artifacts.append({k: v for k, v in direct_result.items() if k not in ("cleanup_skill", "cleanup_skills")})

    merged: dict = {
        "direct_result": {
            "kind": "final",
            "format": "mixed",
            "defer": False,
            "text": "\n\n".join(text_parts),
            "artifacts": artifacts,
        }
    }
    if cleanup_directives:
        merged["direct_result"]["cleanup_skills"] = cleanup_directives
    if statuses:
        merged["direct_result"]["status"] = "blocked" if "blocked" in statuses else statuses[-1]
    if verification_summaries:
        merged["direct_result"]["verification_summary"] = "\n\n".join(verification_summaries)
    if blocked_reasons:
        merged["direct_result"]["blocked_reason"] = "\n\n".join(blocked_reasons)
    return merged


def _reentry_tool_choice(tools, *, times: int, max_consecutive_calls: int, final_delivery_required: bool) -> str:
    return DEFAULT_TOOL_LOOP_POLICY.reentry_tool_choice(
        tools,
        times=times,
        max_consecutive_calls=max_consecutive_calls,
        final_delivery_required=final_delivery_required,
    )


@dataclass
class ToolLoopState:
    chat_id: Any
    stream: bool = False
    times: int = 0
    tools_used: tuple[str, ...] = ()
    allowed_plugins: Any = None
    user_id: Any = None
    request_context: Any = None
    final_delivery_required: bool = False
    model_to_use: str | None = None
    delivery_repair_attempts: int = 0
    artifact_manifest: list[Any] = field(default_factory=list)
    suppressed_reentry_tools: set[str] = field(default_factory=set)
    retry_plain_text_tool_intent: bool = False
    tool_intent_repair_attempts: int = 0
    token_accumulator: list[Any] | None = None
    failure_escalation_state: dict[str, set] = field(
        default_factory=lambda: {"seen": set(), "escalated": set()}
    )
    usage_accumulator: list[Any] | None = None
    tool_routing: Any = None
    policy: ToolLoopPolicy = field(default_factory=lambda: DEFAULT_TOOL_LOOP_POLICY)
    started_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tools_used = tuple(self.tools_used or ())
        self.artifact_manifest = list(self.artifact_manifest or ())
        self.suppressed_reentry_tools = set(self.suppressed_reentry_tools or ())
        if self.failure_escalation_state is None:
            self.failure_escalation_state = {"seen": set(), "escalated": set()}
        if self.policy is None:
            self.policy = DEFAULT_TOOL_LOOP_POLICY
        if self.request_context is not None:
            self.chat_id = self.request_context.chat_id
            self.user_id = self.request_context.user_id


def _coerce_loop_state(
    state: ToolLoopState | None,
    legacy_kwargs: dict[str, Any],
) -> ToolLoopState:
    if state is not None:
        if legacy_kwargs:
            raise TypeError(
                f"Cannot pass both state and legacy keyword arguments: {sorted(legacy_kwargs)}"
            )
        return state
    return ToolLoopState(**legacy_kwargs)


@dataclass
class _ExtractionResult:
    kind: str
    result: Any = None
    tool_calls: list[dict] = field(default_factory=list)
    ephemeral_messages: list[dict] | None = None
    prefixed_stream: Any = None


@dataclass
class _BatchOutcome:
    direct_results_collected: list[Any] = field(default_factory=list)
    failed_calls: list[tuple[str, str]] = field(default_factory=list)
    repeated_failures: list[tuple[str, str]] = field(default_factory=list)
    tool_outcomes: list[tuple[str, bool]] = field(default_factory=list)
    batch_artifact_count: int = 0


def _delivery_contract_is_required(helper, state: ToolLoopState) -> bool:
    return state.policy.is_delivery_contract_required(
        helper,
        state.chat_id,
        state.final_delivery_required,
        initial_plain_response=state.times == 0 and not state.tools_used,
    )


def _plain_text_repair_message(plain_text=None) -> str:
    plain_text_preview = str(plain_text or "").strip()[:_TEXT_PREVIEW_LIMIT]
    return (
        TOOL_INTENT_REPAIR_PROMPT
        if not plain_text_preview
        else f"{TOOL_INTENT_REPAIR_PROMPT}\n\nUndelivered assistant text: {plain_text_preview}"
    )


def _plan_delivery_repair(helper, state: ToolLoopState, plain_text=None) -> _ExtractionResult | None:
    policy = state.policy
    if not _delivery_contract_is_required(helper, state):
        return None
    if state.delivery_repair_attempts >= policy.delivery_repair_max_attempts:
        logger.error("Delivery contract retry failed for chat_id=%s", state.chat_id)
        return _ExtractionResult(
            kind="return",
            result=(policy.delivery_contract_error(helper), state.tools_used),
        )
    if not policy.can_deliver(helper, state.allowed_plugins):
        logger.error("Delivery contract is required, but %s is not allowed", policy.delivery_tool_name)
        return _ExtractionResult(
            kind="return",
            result=(policy.delivery_contract_error(helper), state.tools_used),
        )
    repair_content = policy.build_delivery_repair_prompt(state.delivery_repair_attempts, plain_text)
    logger.warning(
        "Retrying final response (attempt=%d) because skills_agent returned plain text instead of %s",
        state.delivery_repair_attempts + 1,
        policy.delivery_tool_name,
    )
    state.final_delivery_required = True
    state.delivery_repair_attempts += 1
    return _ExtractionResult(
        kind="retry",
        ephemeral_messages=[{"role": "user", "content": repair_content}],
    )


def _plan_plain_text_repair(state: ToolLoopState, plain_text=None) -> _ExtractionResult | None:
    if (
        not state.retry_plain_text_tool_intent
        or state.tool_intent_repair_attempts >= TOOL_INTENT_REPAIR_MAX_ATTEMPTS
        or not _looks_like_plain_text_tool_intent(plain_text)
    ):
        return None
    repair_content = _plain_text_repair_message(plain_text)
    logger.warning("Retrying plain-text tool intent for chat_id=%s", state.chat_id)
    state.retry_plain_text_tool_intent = True
    state.tool_intent_repair_attempts += 1
    return _ExtractionResult(
        kind="retry",
        ephemeral_messages=[{"role": "user", "content": repair_content}],
    )


def _is_tool_loop_meter_enabled(helper) -> bool:
    config = getattr(helper, "config", None)
    if isinstance(config, dict):
        return bool(config.get("tool_loop_meter_enabled", True))
    return True


def _live_conversation_history(helper, chat_id) -> list | None:
    mutable_history = getattr(helper, "_mutable_history", None)
    if callable(mutable_history):
        try:
            history = mutable_history(chat_id)
            if isinstance(history, list):
                return history
        except Exception:
            return None
    conversations = getattr(helper, "conversations", None)
    if isinstance(conversations, dict):
        history = conversations.get(_chat_state_key(helper, chat_id))
        if isinstance(history, list):
            return history
    return None


def _maybe_compact_tool_loop_history(helper, chat_id, model: str) -> None:
    config = getattr(helper, "config", None)
    if isinstance(config, dict):
        raw_threshold = config.get(
            "tool_loop_compact_threshold_tokens",
            DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS,
        )
        raw_keep = config.get(
            "tool_loop_compact_keep_recent_rounds",
            DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS,
        )
    else:
        raw_threshold = DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS
        raw_keep = DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS

    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, int):
        threshold_tokens = DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS
    else:
        threshold_tokens = raw_threshold

    if threshold_tokens <= 0:
        return

    if isinstance(raw_keep, bool) or not isinstance(raw_keep, int) or raw_keep < 0:
        keep_recent_rounds = DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS
    else:
        keep_recent_rounds = raw_keep

    history = _live_conversation_history(helper, chat_id)
    if not history:
        return

    compact_content_fn = getattr(helper, "_compact_tool_message_content", None)
    try:
        compacted_count, saved_chars = compact_old_tool_outputs(
            history,
            model=model or "gpt-4o",
            threshold_tokens=threshold_tokens,
            keep_recent_rounds=keep_recent_rounds,
            compact_content_fn=compact_content_fn if callable(compact_content_fn) else None,
        )
    except Exception as exc:
        logger.warning(
            "Failed to compact old tool outputs in tool loop chat_id=%s error=%s",
            chat_id,
            type(exc).__name__,
        )
        return

    if compacted_count > 0:
        logger.info(
            "Compacted old tool outputs in tool loop chat_id=%s compacted=%d saved_chars=%d",
            chat_id,
            compacted_count,
            saved_chars,
        )


def _estimate_meter_context_tokens(helper, messages, model_to_use) -> int | None:
    try:
        count_fn = getattr(helper, "count_tokens", None)
        if callable(count_fn):
            try:
                tokens = count_fn(messages, model_to_use)
            except TypeError:
                tokens = count_fn(messages)
        else:
            tokens = count_messages_tokens(messages, model_to_use or "")
        if isinstance(tokens, bool) or not isinstance(tokens, (int, float)):
            return None
        value = int(tokens)
        return value if value >= 0 else None
    except Exception:
        return None


def _resolve_meter_context_window(helper, model_to_use) -> int | None:
    resolver = getattr(helper, "_context_window", None)
    if not callable(resolver):
        return None
    try:
        window = resolver(model_to_use)
        if isinstance(window, bool) or not isinstance(window, (int, float)):
            return None
        window_int = int(window)
        return window_int if window_int > 0 else None
    except Exception:
        return None


def _format_elapsed_seconds(elapsed: float) -> str:
    seconds = max(0.0, float(elapsed))
    if round(seconds, 1) < 60.0:
        return f"{seconds:.1f}s"
    total_seconds = max(60, int(seconds))
    minutes = total_seconds // 60
    rem_seconds = total_seconds % 60
    return f"{minutes}m{rem_seconds:02d}s"


def _format_tool_loop_meter(
    *,
    step: int,
    max_steps: int,
    elapsed_seconds: float,
    runtime_limit_seconds: float | None = None,
    context_tokens: int | None = None,
    context_window: int | None = None,
    usage_accumulator: list[Any] | None = None,
    token_accumulator: list[Any] | None = None,
) -> str:
    parts = [f"{TOOL_LOOP_METER_PREFIX} step {step}/{max_steps}"]
    if context_tokens is not None:
        if context_window is not None:
            parts.append(f"context ~{context_tokens}/{context_window} tokens")
        else:
            parts.append(f"context ~{context_tokens} tokens")
    if (
        isinstance(runtime_limit_seconds, (int, float))
        and not isinstance(runtime_limit_seconds, bool)
        and runtime_limit_seconds > 0
    ):
        remaining_seconds = max(0.0, float(runtime_limit_seconds) - max(0.0, float(elapsed_seconds)))
        parts.append(
            f"elapsed {_format_elapsed_seconds(elapsed_seconds)} / "
            f"limit {_format_elapsed_seconds(runtime_limit_seconds)} "
            f"(remaining {_format_elapsed_seconds(remaining_seconds)})"
        )
    else:
        parts.append(f"elapsed {_format_elapsed_seconds(elapsed_seconds)}")

    spent_added = False
    if usage_accumulator:
        prompt_sum = 0
        completion_sum = 0
        has_usage = False
        for entry in usage_accumulator:
            if not isinstance(entry, dict):
                continue
            prompt_val = entry.get("prompt")
            completion_val = entry.get("completion")
            if isinstance(prompt_val, int) and not isinstance(prompt_val, bool) and prompt_val >= 0:
                prompt_sum += prompt_val
                has_usage = True
            if isinstance(completion_val, int) and not isinstance(completion_val, bool) and completion_val >= 0:
                completion_sum += completion_val
                has_usage = True
        if has_usage and (prompt_sum > 0 or completion_sum > 0):
            parts.append(f"spent {prompt_sum}+{completion_sum} tok")
            spent_added = True

    if not spent_added and token_accumulator:
        total_sum = sum(
            item
            for item in token_accumulator
            if isinstance(item, int) and not isinstance(item, bool) and item > 0
        )
        if total_sum > 0:
            parts.append(f"spent {total_sum} tok")

    return " | ".join(parts)


def _append_meter_message(messages: list, meter_line: str) -> list:
    if (
        messages
        and isinstance(messages[-1], dict)
        and messages[-1].get("role") == "user"
        and isinstance(messages[-1].get("content"), str)
    ):
        trailing = messages[-1]
        merged_content = f"{trailing['content']}\n\n{meter_line}" if trailing["content"] else meter_line
        return [*messages[:-1], {**trailing, "content": merged_content}]
    return [*messages, {"role": "user", "content": meter_line}]


async def _request_reentry_completion(
    helper,
    state: ToolLoopState,
    *,
    force_planner_tool=False,
    ephemeral_messages=None,
    completed_tool_calls_count=None,
):
    session_id, max_tokens_percent = await _reentry_session(
        helper, state.chat_id, state.user_id, state.request_context
    )
    steering_injected = False
    drain_steering = getattr(helper, "drain_steering_messages", None)
    if callable(drain_steering) and not getattr(state.request_context, "background", False):
        try:
            steering_items = drain_steering(state.chat_id, session_id=session_id, mode="steer")
        except TypeError:
            steering_items = drain_steering(state.chat_id, session_id=session_id)
        if steering_items:
            steering_texts = [
                item.text.strip()
                for item in steering_items
                if isinstance(getattr(item, "text", None), str) and item.text.strip()
            ]
            if steering_texts:
                steering_injected = True
                append_steering = getattr(helper, "append_steering_to_history", None)
                if callable(append_steering):
                    append_steering(state.chat_id, steering_texts)
                else:
                    history = _conversation_messages(helper, state.chat_id)
                    for text in steering_texts:
                        history.append({"role": "user", "content": text})
                _record_session_event(helper, {
                    "type": "steering_injected",
                    "chat_id": state.chat_id,
                    "session_id": session_id,
                    "count": len(steering_texts),
                    "messages": [_compact_event_content(text) for text in steering_texts],
                })
                logger.info(
                    "Injected mid-run steering messages chat_id=%s session_id=%s count=%d",
                    state.chat_id,
                    session_id,
                    len(steering_texts),
                )
                ephemeral_messages = [*list(ephemeral_messages or ()), {
                    "role": "user",
                    "content": STEERING_REENTRY_PROMPT,
                }]
                on_steering = getattr(state.policy, "on_steering_injected", None)
                if callable(on_steering):
                    await on_steering(
                        helper,
                        state,
                        session_id=session_id,
                        steering_texts=steering_texts,
                        log=logger,
                    )
    if completed_tool_calls_count is not None:
        logger.info(
            "Function calls completed session_id=%s count=%d",
            session_id,
            completed_tool_calls_count,
        )

    model_to_use = state.model_to_use or await _get_current_model(
        helper,
        _model_owner(state.chat_id, state.user_id, session_id),
        session_id=session_id,
    )
    state.model_to_use = model_to_use
    max_consecutive_calls = helper.config['functions_max_consecutive_calls']
    tools = helper.plugin_manager.get_functions_specs(helper, model_to_use, state.allowed_plugins)
    tools, tool_choice = state.policy.prepare_reentry_tools(
        helper,
        state,
        tools=tools,
        max_consecutive_calls=max_consecutive_calls,
        force_planner_tool=force_planner_tool,
    )

    _maybe_compact_tool_loop_history(helper, state.chat_id, model_to_use)
    messages = await helper._apply_before_chat_request_mutators(
        chat_id=state.chat_id,
        user_id=state.user_id,
        session_id=session_id,
        request_id=None,
        persist=False,
    )
    if ephemeral_messages:
        messages = [*messages, *ephemeral_messages]
    reentry_token_count: int | None = None
    if (
        state.times >= 1
        and completed_tool_calls_count is not None
        and not steering_injected
        and tool_choice != "none"
        and _is_tool_loop_meter_enabled(helper)
    ):
        max_steps = state.policy.max_reentry_rounds(
            max_consecutive_calls,
            final_delivery_required=state.final_delivery_required,
        )
        if max_steps > 0 and state.times < max_steps:
            context_tokens = _estimate_meter_context_tokens(helper, messages, model_to_use)
            meter_line = _format_tool_loop_meter(
                step=state.times + 1,
                max_steps=max_steps,
                elapsed_seconds=time.monotonic() - state.started_at,
                runtime_limit_seconds=getattr(state.request_context, "runtime_limit_seconds", None),
                context_tokens=context_tokens,
                context_window=_resolve_meter_context_window(helper, model_to_use),
                usage_accumulator=state.usage_accumulator,
                token_accumulator=state.token_accumulator,
            )
            if context_tokens is not None:
                meter_tokens = _estimate_meter_context_tokens(
                    helper,
                    [{"role": "user", "content": meter_line}],
                    model_to_use,
                )
                if meter_tokens is not None:
                    reentry_token_count = context_tokens + meter_tokens
            messages = _append_meter_message(messages, meter_line)

    return await helper.chat_completion(
        model=model_to_use,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        max_tokens=_reentry_max_tokens(
            helper,
            state.chat_id,
            model_to_use,
            max_tokens_percent,
            messages,
            tools,
            token_count=reentry_token_count,
        ),
        stream=state.stream,
    )


async def _run_reentry_completion(
    helper,
    state: ToolLoopState,
    *,
    force_planner_tool=False,
    ephemeral_messages=None,
    completed_tool_calls_count=None,
):
    next_state = replace(state)
    response = await _request_reentry_completion(
        helper,
        next_state,
        force_planner_tool=force_planner_tool,
        ephemeral_messages=ephemeral_messages,
        completed_tool_calls_count=completed_tool_calls_count,
    )
    next_state.times += 1
    return await _run_tool_loop(helper, response, next_state)


async def _retry_missing_delivery_tool(
    helper,
    state: ToolLoopState | None = None,
    *,
    plain_text=None,
    **legacy_kwargs,
):
    state = _coerce_loop_state(state, legacy_kwargs)
    policy = state.policy
    if not policy.can_deliver(helper, state.allowed_plugins):
        logger.error("Delivery contract is required, but %s is not allowed", policy.delivery_tool_name)
        return policy.delivery_contract_error(helper), state.tools_used

    repair_content = policy.build_delivery_repair_prompt(state.delivery_repair_attempts, plain_text)
    logger.warning(
        "Retrying final response (attempt=%d) because skills_agent returned plain text instead of %s",
        state.delivery_repair_attempts + 1, policy.delivery_tool_name,
    )

    return await _run_reentry_completion(
        helper,
        replace(
            state,
            final_delivery_required=True,
            delivery_repair_attempts=state.delivery_repair_attempts + 1,
        ),
        ephemeral_messages=[{"role": "user", "content": repair_content}],
    )


async def _retry_plain_text_tool_intent(
    helper,
    state: ToolLoopState | None = None,
    *,
    plain_text=None,
    **legacy_kwargs,
):
    state = _coerce_loop_state(state, legacy_kwargs)
    repair_content = _plain_text_repair_message(plain_text)
    logger.warning("Retrying plain-text tool intent for chat_id=%s", state.chat_id)

    return await _run_reentry_completion(
        helper,
        replace(
            state,
            retry_plain_text_tool_intent=True,
            tool_intent_repair_attempts=state.tool_intent_repair_attempts + 1,
        ),
        ephemeral_messages=[{"role": "user", "content": repair_content}],
    )


def _make_deferred_stream_dispatcher(helper, state: ToolLoopState, offered_tool_names):
    snapshot = replace(state, stream=True)

    async def dispatch_later(first_item, remaining):
        prefixed = _PrefixedStream(first_item, remaining)
        prefixed.offered_tool_names = offered_tool_names
        return await _run_tool_loop(helper, prefixed, replace(snapshot, stream=True))

    return dispatch_later


async def _inspect_text_stream(
    helper,
    response,
    first_item,
    state: ToolLoopState,
    offered_tool_names,
    dispatch_later,
) -> _ExtractionResult | None:
    requires_delivery = _delivery_contract_is_required(helper, state)
    repair_tool_intent = (
        state.retry_plain_text_tool_intent
        and state.tool_intent_repair_attempts < TOOL_INTENT_REPAIR_MAX_ATTEMPTS
    )
    if not requires_delivery and not repair_tool_intent:
        return None
    buffered_items = [first_item]
    text_parts = [_stream_item_content(first_item)]
    try:
        async for next_item in response:
            if stream_chunk_tool_call_deltas(next_item):
                if requires_delivery:
                    prefixed = _PrefixedStream(next_item, response)
                    prefixed.offered_tool_names = offered_tool_names
                    return _ExtractionResult(kind="reprocess_stream", prefixed_stream=prefixed)
                buffered_items.append(next_item)
                return _ExtractionResult(
                    kind="return",
                    result=(
                        _MixedToolStream(buffered_items, response, dispatch_later, state.tools_used),
                        state.tools_used,
                    ),
                )
            buffered_items.append(next_item)
            text_parts.append(_stream_item_content(next_item))
    except ProviderStreamError as e:
        logger.error(
            "API Error while buffering plain-text tool intent stream error=%s",
            type(e).__name__,
        )
        if not requires_delivery:
            return _ExtractionResult(
                kind="return",
                result=(_replay_stream_items(buffered_items), state.tools_used),
            )
    plain_text = "".join(text_parts)
    enforced = _plan_delivery_repair(helper, state, plain_text)
    if enforced is not None:
        return enforced
    repaired = _plan_plain_text_repair(state, plain_text)
    if repaired is not None:
        return repaired
    return _ExtractionResult(
        kind="return",
        result=(_replay_stream_items(buffered_items), state.tools_used),
    )


async def _extract_stream_outcome(
    helper,
    response,
    state: ToolLoopState,
    offered_tool_names,
) -> _ExtractionResult:
    dispatch_later = _make_deferred_stream_dispatcher(helper, state, offered_tool_names)
    repair_tool_intent = (
        state.retry_plain_text_tool_intent
        and state.tool_intent_repair_attempts < TOOL_INTENT_REPAIR_MAX_ATTEMPTS
    )
    tool_call_parts = {}
    try:
        async for item in response:
            if not stream_chunk_has_choice(item):
                if tool_call_parts or _delivery_contract_is_required(helper, state) or repair_tool_intent:
                    continue
                return _ExtractionResult(
                    kind="return",
                    result=(
                        _MixedToolStream((item,), response, dispatch_later, state.tools_used),
                        state.tools_used,
                    ),
                )
            tool_call_deltas = stream_chunk_tool_call_deltas(item)
            if tool_call_deltas:
                if (
                    stream_chunk_text_delta(item)
                    and not tool_call_parts
                    and not isinstance(response, _PrefixedStream)
                    and not _delivery_contract_is_required(helper, state)
                ):
                    return _ExtractionResult(
                        kind="return",
                        result=(
                            _MixedToolStream((item,), response, dispatch_later, state.tools_used),
                            state.tools_used,
                        ),
                    )
                logger.info("found tool calls")
                for tc in tool_call_deltas:
                    idx = tc.index
                    entry = tool_call_parts.setdefault(
                        idx,
                        {"id": "", "model_name": "", "name": "", "arguments": ""},
                    )
                    # id/name приходят одним куском в первой дельте;
                    # дублирующие чанки (reconnect/quirks провайдера)
                    # при `+=` склеивались бы в "call_abc1call_abc1"
                    # и ломали tool_call_id matching на стороне OpenAI.
                    if tc.id and not entry["id"]:
                        entry["id"] = tc.id
                    if tc.name and not entry["model_name"]:
                        entry["model_name"] = tc.name
                        entry["name"] = _to_canonical_tool_name(helper.plugin_manager, tc.name)
                    if tc.arguments:
                        entry["arguments"] += tc.arguments
            elif stream_chunk_finish_reason(item) == 'tool_calls':
                record_completed = getattr(response, "record_completed", None)
                if callable(record_completed):
                    record_completed()
                close_stream = getattr(response, "aclose", None)
                if callable(close_stream):
                    try:
                        await close_stream()
                    except Exception as exc:
                        logger.debug(
                            "Stream close after tool_calls finish failed error=%s",
                            type(exc).__name__,
                        )
                break
            elif tool_call_parts:
                continue
            elif not stream_chunk_text_delta(item) and not stream_chunk_finish_reason(item):
                continue
            else:
                repaired = await _inspect_text_stream(
                    helper, response, item, state, offered_tool_names, dispatch_later
                )
                if repaired is not None:
                    return repaired
                return _ExtractionResult(
                    kind="return",
                    result=(
                        _MixedToolStream((item,), response, dispatch_later, state.tools_used),
                        state.tools_used,
                    ),
                )
    except ProviderStreamError as e:
        logger.error(
            "API Error in function call streaming error=%s",
            type(e).__name__,
        )
        return _ExtractionResult(kind="return", result=(response, state.tools_used))

    tool_calls = []
    for idx, entry in sorted(tool_call_parts.items(), key=lambda x: x[0]):
        entry["id"] = entry["id"] or f"call_{idx}"
        entry["name"] = _to_canonical_tool_name(
            helper.plugin_manager,
            entry.get("model_name") or entry["name"],
        )
        tool_calls.append(entry)

    if not tool_calls:
        enforced = _plan_delivery_repair(helper, state)
        if enforced is not None:
            return enforced
        return _ExtractionResult(kind="return", result=(response, state.tools_used))

    return _ExtractionResult(kind="tool_calls", tool_calls=tool_calls)


def _extract_non_stream_outcome(helper, response, state: ToolLoopState) -> _ExtractionResult:
    tool_calls = []
    if len(response.choices) > 0:
        first_choice = response.choices[0]
        first_message = getattr(first_choice, "message", None)
        logger.info(
            "First response choice received finish_reason=%s has_tool_calls=%s message_type=%s",
            getattr(first_choice, "finish_reason", None),
            bool(getattr(first_message, "tool_calls", None)),
            type(first_message).__name__,
        )
        raw_tool_calls = getattr(first_message, "tool_calls", None) or ()
        if raw_tool_calls:
            logger.info("found tool calls")
            for tc in raw_tool_calls:
                tool_calls.append(_tool_call_to_dict(helper, tc, len(tool_calls)))
            return _ExtractionResult(kind="tool_calls", tool_calls=tool_calls)
        plain_text = getattr(first_message, "content", None)
        enforced = _plan_delivery_repair(helper, state, plain_text)
        if enforced is not None:
            return enforced
        repaired = _plan_plain_text_repair(state, plain_text)
        if repaired is not None:
            return repaired
        return _ExtractionResult(kind="return", result=(response, state.tools_used))

    enforced = _plan_delivery_repair(helper, state)
    if enforced is not None:
        return enforced
    return _ExtractionResult(kind="return", result=(response, state.tools_used))


def _prepare_tool_calls(helper, tool_calls, state: ToolLoopState, offered_tool_names):
    prepared = []
    errors = []
    synthetic_results = []
    offered_canonical_names = (
        {_to_canonical_tool_name(helper.plugin_manager, name) for name in offered_tool_names}
        if offered_tool_names is not None else None
    )
    for call in tool_calls:
        tool_call_id = call.get("id")
        tool_name = call["name"]
        model_tool_name = call.get("model_name") or tool_name
        arguments = call["arguments"]
        canonical_arguments = _canonical_tool_arguments(arguments)
        if offered_canonical_names is not None and tool_name not in offered_canonical_names:
            error = 'The model requested a tool that was not offered in this request'
            logger.warning("%s chat_id=%s tool_call_id=%s", error, state.chat_id, tool_call_id)
            errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': error}, ensure_ascii=False)))
            continue
        synthetic = state.policy.handle_synthetic_tool_call(
            helper,
            state,
            tool_name=tool_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
            canonical_arguments=canonical_arguments,
            log=logger,
        )
        if synthetic is not None:
            kind, entry = synthetic
            if kind == "synthetic":
                synthetic_results.append(entry)
            else:
                errors.append(entry)
            continue
        logger.info(
            "Preparing tool call chat_id=%s tool_call_id=%s model_name=%s canonical_name=%s",
            state.chat_id,
            tool_call_id,
            model_tool_name,
            tool_name,
        )
        if not helper.plugin_manager.is_function_allowed(tool_name, state.allowed_plugins):
            error = f'Tool {tool_name} is not allowed in the current chat mode'
            logger.warning(
                "%s chat_id=%s tool_call_id=%s model_name=%s",
                error,
                state.chat_id,
                tool_call_id,
                model_tool_name,
            )
            errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': error}, ensure_ascii=False)))
            continue
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict):
                raise TypeError("tool arguments must be a JSON object")
            _strip_framework_tool_args(args)
            if state.request_context is not None:
                args['chat_id'] = state.request_context.plugin_chat_id
                args['user_id'] = state.request_context.user_id
                if state.request_context.message_id is not None:
                    args['message_id'] = state.request_context.message_id
            else:
                args['chat_id'] = int(state.chat_id) if state.chat_id is not None else state.chat_id
                args['user_id'] = state.user_id if state.user_id is not None else args['chat_id']
            pre_error = state.policy.check_pre_execution(
                helper,
                state,
                tool_name=tool_name,
                args=args,
                log=logger,
            )
            if pre_error:
                errors.append((
                    tool_name,
                    _canonical_tool_arguments(json.dumps(args, ensure_ascii=False)),
                    tool_call_id,
                    json.dumps(pre_error, ensure_ascii=False),
                ))
                continue
            arguments = json.dumps(args, ensure_ascii=False)
            prepared.append((
                tool_name,
                model_tool_name,
                arguments,
                _canonical_tool_arguments(arguments),
                tool_call_id,
            ))
        except json.JSONDecodeError as exc:
            logger.error(
                "Failed to parse tool arguments JSON chat_id=%s tool_call_id=%s model_name=%s canonical_name=%s error_type=%s",
                state.chat_id,
                tool_call_id,
                model_tool_name,
                tool_name,
                type(exc).__name__,
            )
            errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': f'Invalid arguments for {tool_name}'}, ensure_ascii=False)))
        except TypeError as exc:
            logger.error(
                "Invalid tool arguments chat_id=%s tool_call_id=%s model_name=%s canonical_name=%s error_type=%s",
                state.chat_id,
                tool_call_id,
                model_tool_name,
                tool_name,
                type(exc).__name__,
            )
            errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': f'Invalid arguments for {tool_name}'}, ensure_ascii=False)))
    return prepared, errors, synthetic_results


def _process_tool_batch_results(
    helper,
    state: ToolLoopState,
    prepared,
    results,
    synthetic_results,
    errors,
    *,
    structured_tool_history: bool,
    defer_direct_results: bool,
) -> _BatchOutcome:
    def add_tool_result(tool_name, tool_response, tool_call_id=None):
        if structured_tool_history:
            helper._add_function_call_to_history(
                chat_id=state.chat_id,
                function_name=tool_name,
                content=tool_response,
                tool_call_id=tool_call_id,
                model_to_use=state.model_to_use,
            )
        else:
            helper._add_function_call_to_history(
                chat_id=state.chat_id,
                function_name=tool_name,
                content=tool_response,
                model_to_use=state.model_to_use,
            )

    outcome = _BatchOutcome()
    tools_used = state.tools_used
    final_delivery_required = state.final_delivery_required
    retry_plain_text_tool_intent = state.retry_plain_text_tool_intent
    seen_artifact_paths = {
        entry.get("path") for entry in state.artifact_manifest if isinstance(entry, dict)
    }
    seen_artifact_paths.discard(None)
    prior_failure_fingerprints = set(state.failure_escalation_state.get("seen") or set())
    batch_failure_fingerprints: set[tuple[str, str, str]] = set()

    for (tool_name, _model_tool_name, _, canonical_arguments, tool_call_id), tool_response in zip(prepared, results, strict=True):
        if isinstance(tool_response, asyncio.CancelledError):
            raise tool_response
        if isinstance(tool_response, Exception):
            tool_response = json.dumps({'error': str(tool_response)}, ensure_ascii=False)
        tool_result = normalize_tool_result(tool_response, tool_name=tool_name)
        logger.info(
            "Function %s completed success=%s",
            tool_name,
            tool_result.success,
        )
        if tool_name not in tools_used:
            tools_used += (tool_name,)
        state.suppressed_reentry_tools.update(_suppressed_reentry_tools(tool_result))
        retry_plain_text_tool_intent = (
            retry_plain_text_tool_intent
            or _requires_plain_text_tool_intent_retry(tool_result)
        )
        if state.policy.should_require_final_delivery(
            helper,
            tool_result=tool_result,
            defer_direct_results=defer_direct_results,
            allowed_plugins=state.allowed_plugins,
        ):
            final_delivery_required = True
        outcome.tool_outcomes.append((tool_name, bool(tool_result.success)))
        for entry in tool_result.artifacts:
            before = len(state.artifact_manifest)
            _append_artifact_entry(state.artifact_manifest, seen_artifact_paths, entry)
            if len(state.artifact_manifest) > before:
                outcome.batch_artifact_count += 1
        is_dr = isinstance(tool_result.direct_result, dict)
        if is_dr and not state.policy.should_defer_tool_direct_result(
            tool_response,
            defer_direct_results,
            tool_name,
        ):
            outcome.direct_results_collected.append(tool_response)
            history_result = tool_result.direct_result.get("history_result")
            if history_result is not None:
                history_content = (
                    history_result
                    if isinstance(history_result, str)
                    else json.dumps(history_result, default=str, ensure_ascii=False)
                )
            else:
                history_content = json.dumps({'result': 'Direct result returned to Telegram handler for delivery.'})
            add_tool_result(
                tool_name,
                history_content,
                tool_call_id,
            )
        else:
            if is_dr:
                logger.info("Deferring direct result from tool %s to model reentry", tool_name)
                add_tool_result(
                    tool_name,
                    _compact_deferred_tool_response(tool_response),
                    tool_call_id,
                )
            else:
                add_tool_result(tool_name, tool_result.content, tool_call_id)
                if not tool_result.success:
                    if _record_repeated_tool_failure(
                        state.failure_escalation_state,
                        prior_failure_fingerprints,
                        tool_name,
                        canonical_arguments,
                        tool_result.error or tool_result.content[:200],
                    ):
                        outcome.repeated_failures.append(
                            (tool_name, tool_result.error or tool_result.content[:200])
                        )
                    batch_failure_fingerprints.add(_tool_failure_fingerprint(
                        tool_name,
                        canonical_arguments,
                        tool_result.error or tool_result.content[:200],
                    ))
                    outcome.failed_calls.append(
                        (tool_name, tool_result.error or tool_result.content[:200])
                    )

    for tool_name, tool_call_id, tool_response in synthetic_results:
        if tool_name not in tools_used:
            tools_used += (tool_name,)
        add_tool_result(tool_name, tool_response, tool_call_id)

    for tool_name, canonical_arguments, tool_call_id, tool_response in errors:
        if tool_name not in tools_used:
            tools_used += (tool_name,)
        add_tool_result(tool_name, tool_response, tool_call_id)
        err_tr = normalize_tool_result(tool_response, tool_name=tool_name)
        if _record_repeated_tool_failure(
            state.failure_escalation_state,
            prior_failure_fingerprints,
            tool_name,
            canonical_arguments,
            err_tr.error or err_tr.content[:200],
        ):
            outcome.repeated_failures.append((tool_name, err_tr.error or err_tr.content[:200]))
        batch_failure_fingerprints.add(_tool_failure_fingerprint(
            tool_name,
            canonical_arguments,
            err_tr.error or err_tr.content[:200],
        ))
        outcome.failed_calls.append(
            (tool_name, err_tr.error or err_tr.content[:200])
        )
        outcome.tool_outcomes.append((tool_name, False))

    state.failure_escalation_state.setdefault("seen", set()).update(batch_failure_fingerprints)
    state.tools_used = tools_used
    state.final_delivery_required = final_delivery_required
    state.retry_plain_text_tool_intent = retry_plain_text_tool_intent
    return outcome


async def _run_tool_loop(helper, response, state: ToolLoopState):
    try:
        while True:
            offered_tool_names = getattr(response, "offered_tool_names", None)

            if state.token_accumulator is not None:
                tokens = _response_total_tokens(response)
                if tokens:
                    state.token_accumulator.append(tokens)
            if state.usage_accumulator is not None:
                split = _response_prompt_completion_tokens(response)
                if split is not None:
                    state.usage_accumulator.append(split)

            raw_allowed_plugins = state.allowed_plugins if state.allowed_plugins is not None else ['All']
            state.allowed_plugins = helper.plugin_manager.filter_allowed_plugins(raw_allowed_plugins)

            if state.stream:
                outcome = await _extract_stream_outcome(helper, response, state, offered_tool_names)
            else:
                outcome = _extract_non_stream_outcome(helper, response, state)

            if outcome.kind == "return":
                return outcome.result
            if outcome.kind == "reprocess_stream":
                response = outcome.prefixed_stream
                continue
            if outcome.kind == "retry":
                response = await _request_reentry_completion(
                    helper,
                    state,
                    ephemeral_messages=outcome.ephemeral_messages,
                )
                state.times += 1
                continue

            tool_calls = outcome.tool_calls
            if offered_tool_names == frozenset() and state.times > state.policy.max_reentry_rounds(
                helper.config['functions_max_consecutive_calls'],
                final_delivery_required=state.final_delivery_required,
            ):
                raise RuntimeError("The model requested tools after the tool-call limit.")

            request_session_id = getattr(state.request_context, "session_id", None)
            state.model_to_use = state.model_to_use or await _get_current_model(
                helper,
                _model_owner(state.chat_id, state.user_id, request_session_id),
                session_id=request_session_id,
            )
            _log_model_tool_calls(
                chat_id=state.chat_id,
                model_to_use=state.model_to_use,
                stream=state.stream,
                tool_calls=tool_calls,
            )
            _record_session_event(helper, {
                "type": "tool_calls_received",
                "chat_id": state.chat_id,
                "model": state.model_to_use,
                "stream": state.stream,
                "tool_calls": _tool_calls_payload(tool_calls),
            })
            uses_structured_tool_history = getattr(helper, "_uses_structured_tool_history", lambda _model: False)
            add_assistant_tool_calls_to_history = getattr(helper, "_add_assistant_tool_calls_to_history", None)
            structured_tool_history = (
                uses_structured_tool_history(state.model_to_use)
                and callable(add_assistant_tool_calls_to_history)
                and all(call.get("id") for call in tool_calls)
            )
            if structured_tool_history:
                add_assistant_tool_calls_to_history(state.chat_id, tool_calls)
            mode_defers_direct_results = bool(
                getattr(helper, "_defer_direct_tool_results", lambda _chat_id: False)(state.chat_id)
            )
            defer_direct_results = state.policy.should_defer_direct_results(
                helper,
                mode_defers_direct_results=mode_defers_direct_results,
                tool_calls=tool_calls,
                tools_used=state.tools_used,
                allowed_plugins=state.allowed_plugins,
            )
            if defer_direct_results:
                logger.info("Direct tool results will be deferred for chat_id=%s", state.chat_id)

            prepared, errors, synthetic_results = _prepare_tool_calls(
                helper, tool_calls, state, offered_tool_names
            )
            prepared, plan_required = await state.policy.apply_plan_preflight(
                helper, prepared, errors, state, request_session_id
            )
            track_tool_batch = not getattr(state.request_context, "background", False)
            mark_batch_start = getattr(helper, "mark_tool_batch_start", None) if track_tool_batch else None
            mark_batch_end = getattr(helper, "mark_tool_batch_end", None) if track_tool_batch else None
            if callable(mark_batch_start):
                mark_batch_start(state.chat_id)
            try:
                batch_hook_contexts = await state.policy.on_tool_batch_start(
                    helper, state, log=logger
                )

                semaphore = _tool_call_batch_semaphore()
                results = await _execute_prepared_tool_calls(
                    helper,
                    prepared,
                    state.request_context,
                    semaphore,
                    _tool_call_global_semaphore(helper),
                    policy=state.policy,
                )

                batch = _process_tool_batch_results(
                    helper,
                    state,
                    prepared,
                    results,
                    synthetic_results,
                    errors,
                    structured_tool_history=structured_tool_history,
                    defer_direct_results=defer_direct_results,
                )
                await state.policy.on_tool_batch_end(
                    batch_hook_contexts,
                    batch.tool_outcomes,
                    log=logger,
                )
            finally:
                if callable(mark_batch_end):
                    mark_batch_end(state.chat_id)

            ephemeral_messages: list[dict] = []
            if batch.repeated_failures and not batch.direct_results_collected:
                extra_instruction, require_delivery = state.policy.repeated_failure_escalation(
                    helper, state
                )
                ephemeral_messages.append({
                    "role": "user",
                    "content": _format_repeated_failure_note(
                        batch.repeated_failures,
                        extra_instruction=extra_instruction,
                    ),
                })
                if require_delivery:
                    state.final_delivery_required = True

            if batch.failed_calls and not batch.direct_results_collected:
                ephemeral_messages.append({
                    "role": "user",
                    "content": _format_reflection_note(batch.failed_calls),
                })

            if batch.direct_results_collected:
                if len(batch.direct_results_collected) == 1:
                    return batch.direct_results_collected[0], state.tools_used
                return _merge_direct_results_into_final(batch.direct_results_collected), state.tools_used

            if batch.batch_artifact_count:
                _conversation_messages(helper, state.chat_id).append({
                    "role": "user",
                    "content": _artifact_manifest_message(state.artifact_manifest),
                })

            response = await _request_reentry_completion(
                helper,
                state,
                force_planner_tool=bool(plan_required and not prepared),
                ephemeral_messages=ephemeral_messages,
                completed_tool_calls_count=len(tool_calls),
            )
            state.times += 1
    except Exception as exc:
        logger.error('Error in function call handling error=%s', type(exc).__name__)
        raise


async def handle_function_call(
    helper,
    chat_id,
    response,
    stream=False,
    times=0,
    tools_used=(),
    allowed_plugins=None,
    user_id=None,
    request_context=None,
    final_delivery_required=False,
    model_to_use=None,
    delivery_repair_attempts=0,
    artifact_manifest=None,
    suppressed_reentry_tools=None,
    retry_plain_text_tool_intent=False,
    tool_intent_repair_attempts=0,
    token_accumulator=None,
    failure_escalation_state=None,
    usage_accumulator=None,
    tool_routing=None,
    *,
    state: ToolLoopState | None = None,
    policy: ToolLoopPolicy | None = None,
):
    if state is None:
        state = ToolLoopState(
            chat_id=chat_id,
            stream=stream,
            times=times,
            tools_used=tools_used,
            allowed_plugins=allowed_plugins,
            user_id=user_id,
            request_context=request_context,
            final_delivery_required=final_delivery_required,
            model_to_use=model_to_use,
            delivery_repair_attempts=delivery_repair_attempts,
            artifact_manifest=artifact_manifest,
            suppressed_reentry_tools=suppressed_reentry_tools,
            retry_plain_text_tool_intent=retry_plain_text_tool_intent,
            tool_intent_repair_attempts=tool_intent_repair_attempts,
            token_accumulator=token_accumulator,
            failure_escalation_state=failure_escalation_state,
            usage_accumulator=usage_accumulator,
            tool_routing=tool_routing,
            policy=policy or DEFAULT_TOOL_LOOP_POLICY,
        )
    else:
        state = replace(state, policy=policy) if policy is not None else replace(state)
    return await _run_tool_loop(helper, response, state)
