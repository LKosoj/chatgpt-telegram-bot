from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager, nullcontext
from typing import Any

from .ai_provider import ProviderStreamError
from .i18n import localized_text
from .skill_script_routing import (
    _is_skills_agent_mode,
    _skill_script_routing_error,
    _system_message,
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
from .session_logger import get_trace
from .tool_router import ENABLE_DOMAIN_TOOL_NAME, append_enable_domain_tool
from .utils import compute_session_scope_key, is_direct_result

logger = logging.getLogger(__name__)

FRAMEWORK_TOOL_ARGS = {"chat_id", "user_id", "message_id", "request_context"}
STEERING_REENTRY_PROMPT = (
    "The user sent an additional clarification while your previous tool step was running "
    "(included above as the latest user message(s)). Factor this clarification into your "
    "next step or final answer."
)


def _compact_event_content(value, limit: int = 1000) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "... [truncated]"


def _strip_framework_tool_args(args: dict) -> None:
    for key in FRAMEWORK_TOOL_ARGS:
        args.pop(key, None)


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
        ok = True
        error = None
        result_content = ""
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
        except Exception as exc:
            ok = False
            error = str(exc)
            raise
        finally:
            if slog is not None and get_trace() is not None:
                duration_ms = int((time.monotonic() - start) * 1000)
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
    helper, prepared, request_context, semaphore, global_semaphore=None,
):
    results = [None] * len(prepared)
    phases = [
        [(idx, item) for idx, item in enumerate(prepared) if item[0] != DELIVERY_TOOL_NAME],
        [(idx, item) for idx, item in enumerate(prepared) if item[0] == DELIVERY_TOOL_NAME],
    ]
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
        for (idx, _item), result in zip(phase, phase_results):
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


def _reentry_max_tokens(helper, chat_id, model, max_tokens_percent, messages, tools):
    max_tokens = helper.get_max_tokens(model, max_tokens_percent, chat_id)
    check_budget = getattr(helper, "check_chat_request_budget", None)
    return check_budget(messages, tools, model, max_tokens) if callable(check_budget) else max_tokens


DELIVERY_TOOL_NAME = "agent_tools.deliver_to_user"
DELIVERY_PLUGIN_PREFIX = DELIVERY_TOOL_NAME.rsplit(".", 1)[0] + "."
MANAGE_PLAN_TOOL_NAME = DELIVERY_PLUGIN_PREFIX + "manage_plan_tasks"
ASK_USER_TOOL_NAME = DELIVERY_PLUGIN_PREFIX + "ask_telegram_user"

# Инструменты с эффектом за пределами рассуждений модели (шелл, код, установка/
# создание скиллов, регистрация MCP-сервера, автономный cron, финальная доставка).
# Если в этом запросе уже отработал плагин с returns_untrusted_content=True,
# вызов одного из них всё равно выполняется — только громко логируется
# (T08, prompt injection).
DANGEROUS_TOOL_NAMES = frozenset({
    "terminal.terminal",
    "codeinterpreter.deep_analysis",
    "agent_tools.install_skill",
    "agent_tools.create_skill",
    "agent_tools.run_skill_script",
    "agent_tools.run_skill_agent",
    "mcp_server.register_mcp_server",
    "agent_cron.create_cron_job",
    DELIVERY_TOOL_NAME,
})


def _tainted_plugin_ids(helper, tools_used) -> set[str]:
    """plugin_id из ``tools_used``, чьи плагины помечены returns_untrusted_content.

    ``tools_used`` копится по кругам одного и того же запроса (см. рекурсию
    handle_function_call) и обновляется только ПОСЛЕ того как результаты
    текущего батча известны — то есть на момент подготовки батча N здесь лежат
    только инструменты из круга 1..N-1, никогда из текущего батча. Это и даёт
    семантику "уже выполнялся до этого вызова", а не гонку внутри одного
    параллельного gather.
    Defensive: многие тестовые PluginManager-дублёры не реализуют get_plugin.
    """
    get_plugin = getattr(helper.plugin_manager, "get_plugin", None)
    if not callable(get_plugin):
        return set()
    tainted: set[str] = set()
    for used_name in tools_used:
        plugin_id = str(used_name or "").split(".", 1)[0]
        if not plugin_id or plugin_id in tainted:
            continue
        try:
            plugin = get_plugin(plugin_id)
        except Exception:
            continue
        if plugin is not None and getattr(plugin, "returns_untrusted_content", False):
            tainted.add(plugin_id)
    return tainted


DELIVERY_REPAIR_MAX_ATTEMPTS = 2
DELIVERY_GRACE_ROUNDS = 2  # extra re-entry rounds beyond max_consecutive_calls while
                           # final_delivery_required=True and deliver_to_user has not
                           # yet succeeded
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
DELIVERY_REPAIR_PROMPT = (
    "The previous assistant text was not delivered to the user; treat it as internal progress. "
    "Continue solving the original user task from the current conversation state. Do not narrate "
    "a future action as the final response. Choose the next appropriate action: if the next step "
    "requires a tool, call that tool; if user input is needed, call agent_tools.ask_telegram_user; "
    "if the task is complete or blocked, call agent_tools.deliver_to_user with status, final text, "
    "artifacts if any, and a concise verification_summary or blocked_reason. If previous tool "
    "results created local files, use their paths as artifacts."
)
DELIVERY_REPAIR_ESCALATED_PROMPT = (
    "You repeated narrative text instead of calling a tool. Previously you wrote:\n"
    "«{narrative}»\n"
    "That text was treated as internal progress and never reached the user. "
    "Plain text is not a valid response. Choose exactly one path now:\n"
    "1) If you can perform what you described, call the appropriate tool right now. Do not narrate.\n"
    "2) If you cannot perform it, call agent_tools.deliver_to_user with status=\"blocked\" and put "
    "the concrete reason into blocked_reason (e.g. wrong path, missing data, tool unavailable, "
    "ambiguous request)."
)
DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT = (
    "You repeated a non-tool response again. Plain text is not a valid response. "
    "Choose exactly one path now: call the appropriate tool, or call agent_tools.deliver_to_user "
    "with status=\"blocked\" and put the concrete reason into blocked_reason."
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
REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION = (
    " In skills_agent mode, first update the active plan with "
    f"{MANAGE_PLAN_TOOL_NAME}(action=\"update\") or finish through "
    f"{DELIVERY_TOOL_NAME}(status=\"blocked\", blocked_reason=...)."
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


def _format_repeated_failure_note(repeated_calls: list[tuple[str, str]], *, skills_agent: bool) -> str:
    seen: list[str] = []
    for name, _err in repeated_calls:
        if name and name not in seen:
            seen.append(name)
    names_part = ", ".join(seen[:REFLECTION_NOTE_MAX_TOOLS])
    if len(seen) > REFLECTION_NOTE_MAX_TOOLS:
        names_part = f"{names_part} (+{len(seen) - REFLECTION_NOTE_MAX_TOOLS} more)"
    instruction = REPEATED_FAILURE_NOTE_INSTRUCTION
    if skills_agent:
        instruction += REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION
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


def _should_defer_direct_result(response, defer_direct_results: bool, tool_name: str = "") -> bool:
    if not defer_direct_results:
        return False
    direct_result = _direct_result_payload(response)
    if direct_result and direct_result.get("kind") in {"final", "already_delivered"}:
        return False
    if tool_name == ASK_USER_TOOL_NAME:
        return False
    return True


def _tool_spec_name(spec) -> str | None:
    if not isinstance(spec, dict):
        return None
    function_spec = spec.get("function")
    if isinstance(function_spec, dict):
        return function_spec.get("name")
    return spec.get("name")


def _to_canonical_tool_name(plugin_manager, name: str | None) -> str:
    if not name:
        return ""
    mapper = getattr(plugin_manager, "to_canonical_function_name", None)
    return mapper(name) if callable(mapper) else name


def _filter_tools_by_name(tools, suppressed_names: set[str], plugin_manager=None):
    if not suppressed_names:
        return tools

    def is_suppressed(name: str | None) -> bool:
        if not name:
            return False
        canonical = _to_canonical_tool_name(plugin_manager, name)
        return canonical in suppressed_names

    if isinstance(tools, list):
        return [
            spec for spec in tools
            if not is_suppressed(_tool_spec_name(spec))
        ]
    return tools


def _filter_tools_to_names(tools, allowed_names: set[str], plugin_manager=None):
    def is_allowed(name: str | None) -> bool:
        if not name:
            return False
        canonical = _to_canonical_tool_name(plugin_manager, name)
        return canonical in allowed_names

    if isinstance(tools, list):
        return [
            spec for spec in tools
            if is_allowed(_tool_spec_name(spec))
        ]
    return tools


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


def _has_tool_specs(tools) -> bool:
    return bool(tools)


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


def _agent_delivery_workflow_active(tool_calls: list[dict], tools_used: tuple) -> bool:
    names = [str(name or "") for name in tools_used]
    names.extend(str(call.get("name") or "") for call in tool_calls if isinstance(call, dict))
    return any(
        name.startswith(DELIVERY_PLUGIN_PREFIX) and name != DELIVERY_TOOL_NAME
        for name in names
    )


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


def _delivery_contract_required(
    helper,
    chat_id,
    final_delivery_required: bool,
    *,
    initial_plain_response: bool = False,
) -> bool:
    if _is_skills_agent_mode(helper, chat_id) and (
        final_delivery_required or initial_plain_response
    ):
        return True
    if not final_delivery_required:
        return False
    system_message = _system_message(helper, chat_id)
    if not isinstance(system_message, dict):
        return False
    mode_from_system = getattr(helper, "_mode_from_system_message", None)
    if not callable(mode_from_system):
        return False
    current_mode = mode_from_system(system_message)
    if not isinstance(current_mode, dict):
        return False
    prompt = str(current_mode.get("prompt_start") or "")
    return bool(current_mode.get("defer_direct_results") and DELIVERY_TOOL_NAME in prompt)


def _delivery_tool_is_allowed(helper, allowed_plugins) -> bool:
    is_allowed = getattr(helper.plugin_manager, "is_function_allowed", None)
    if not callable(is_allowed):
        return False
    return bool(is_allowed(DELIVERY_TOOL_NAME, allowed_plugins))


def _delivery_contract_error(helper) -> dict:
    bot_language = (getattr(helper, "config", None) or {}).get("bot_language", "en")
    return {
        "direct_result": {
            "kind": "text",
            "format": "text",
            "value": localized_text("delivery_contract_error", bot_language),
            "internal_error": "delivery_contract_error",
        }
    }


def _reentry_tool_choice(tools, *, times: int, max_consecutive_calls: int, final_delivery_required: bool) -> str:
    if not _has_tool_specs(tools):
        return "none"
    if final_delivery_required:
        return "auto" if times < max_consecutive_calls + DELIVERY_GRACE_ROUNDS else "none"
    return "auto" if times < max_consecutive_calls else "none"


async def _run_reentry_completion(
    helper,
    chat_id,
    stream,
    times,
    tools_used,
    allowed_plugins,
    user_id,
    request_context,
    *,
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
    force_planner_tool=False,
    ephemeral_messages=None,
    completed_tool_calls_count=None,
    tool_routing=None,
):
    session_id, max_tokens_percent = await _reentry_session(helper, chat_id, user_id, request_context)
    drain_steering = getattr(helper, "drain_steering_messages", None)
    if callable(drain_steering):
        steering_items = drain_steering(chat_id, session_id=session_id)
        if steering_items:
            steering_texts = [
                item.text.strip()
                for item in steering_items
                if isinstance(getattr(item, "text", None), str) and item.text.strip()
            ]
            if steering_texts:
                append_steering = getattr(helper, "append_steering_to_history", None)
                if callable(append_steering):
                    append_steering(chat_id, steering_texts)
                else:
                    history = _conversation_messages(helper, chat_id)
                    for text in steering_texts:
                        history.append({"role": "user", "content": text})
                _record_session_event(helper, {
                    "type": "steering_injected",
                    "chat_id": chat_id,
                    "session_id": session_id,
                    "count": len(steering_texts),
                    "messages": [_compact_event_content(text) for text in steering_texts],
                })
                logger.info(
                    "Injected mid-run steering messages chat_id=%s session_id=%s count=%d",
                    chat_id,
                    session_id,
                    len(steering_texts),
                )
                ephemeral_messages = [*list(ephemeral_messages or ()), {
                    "role": "user",
                    "content": STEERING_REENTRY_PROMPT,
                }]
    if completed_tool_calls_count is not None:
        logger.info(
            "Function calls completed session_id=%s count=%d",
            session_id,
            completed_tool_calls_count,
        )

    model_to_use = model_to_use or await _get_current_model(
        helper,
        _model_owner(chat_id, user_id, session_id),
        session_id=session_id,
    )
    suppressed_reentry_tools = set(suppressed_reentry_tools or ())
    max_consecutive_calls = helper.config['functions_max_consecutive_calls']
    tools = helper.plugin_manager.get_functions_specs(helper, model_to_use, allowed_plugins)
    tools = append_enable_domain_tool(tools, tool_routing)
    tools = _filter_tools_by_name(tools, suppressed_reentry_tools, helper.plugin_manager)
    if final_delivery_required and times >= max_consecutive_calls:
        tools = _filter_tools_to_names(tools, {DELIVERY_TOOL_NAME}, helper.plugin_manager)
    tool_choice = _reentry_tool_choice(
        tools,
        times=times,
        max_consecutive_calls=max_consecutive_calls,
        final_delivery_required=final_delivery_required,
    )
    if force_planner_tool and times < max_consecutive_calls and tool_choice != "none":
        planner_specs = _filter_tools_to_names(tools, {MANAGE_PLAN_TOOL_NAME}, helper.plugin_manager)
        planner_name = _tool_spec_name(planner_specs[0]) if isinstance(planner_specs, list) and planner_specs else None
        if planner_name:
            tools = planner_specs
            tool_choice = {"type": "function", "function": {"name": planner_name}}
        else:
            tools = []
            tool_choice = "none"

    if tool_choice == "none":
        tools = None

    messages = await helper._apply_before_chat_request_mutators(
        chat_id=chat_id,
        user_id=user_id,
        session_id=session_id,
        request_id=None,
        persist=False,
    )
    if ephemeral_messages:
        messages = [*messages, *ephemeral_messages]

    response = await helper.chat_completion(
        model=model_to_use,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        max_tokens=_reentry_max_tokens(helper, chat_id, model_to_use, max_tokens_percent, messages, tools),
        stream=stream,
    )
    return await handle_function_call(
        helper,
        chat_id,
        response,
        stream,
        times + 1,
        tools_used,
        allowed_plugins,
        user_id,
        request_context,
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
    )


async def _retry_missing_delivery_tool(
    helper,
    chat_id,
    stream,
    times,
    tools_used,
    allowed_plugins,
    user_id,
    request_context,
    model_to_use=None,
    delivery_repair_attempts=0,
    plain_text=None,
    artifact_manifest=None,
    suppressed_reentry_tools=None,
    token_accumulator=None,
    failure_escalation_state=None,
    usage_accumulator=None,
    tool_routing=None,
):
    if not _delivery_tool_is_allowed(helper, allowed_plugins):
        logger.error("Delivery contract is required, but %s is not allowed", DELIVERY_TOOL_NAME)
        return _delivery_contract_error(helper), tools_used

    plain_text_preview = str(plain_text or "").strip()[:_TEXT_PREVIEW_LIMIT]
    if delivery_repair_attempts >= 1:
        repair_content = (
            DELIVERY_REPAIR_ESCALATED_PROMPT.format(narrative=plain_text_preview)
            if plain_text_preview
            else DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT
        )
    else:
        repair_content = (
            f"{DELIVERY_REPAIR_PROMPT}\n\nUndelivered assistant text: {plain_text_preview}"
            if plain_text_preview
            else DELIVERY_REPAIR_PROMPT
        )
    logger.warning(
        "Retrying final response (attempt=%d) because skills_agent returned plain text instead of %s",
        delivery_repair_attempts + 1, DELIVERY_TOOL_NAME,
    )

    return await _run_reentry_completion(
        helper,
        chat_id,
        stream,
        times,
        tools_used,
        allowed_plugins,
        user_id,
        request_context,
        final_delivery_required=True,
        model_to_use=model_to_use,
        delivery_repair_attempts=delivery_repair_attempts + 1,
        artifact_manifest=artifact_manifest,
        suppressed_reentry_tools=suppressed_reentry_tools,
        token_accumulator=token_accumulator,
        failure_escalation_state=failure_escalation_state,
        usage_accumulator=usage_accumulator,
        ephemeral_messages=[{"role": "user", "content": repair_content}],
        tool_routing=tool_routing,
    )


async def _retry_plain_text_tool_intent(
    helper,
    chat_id,
    stream,
    times,
    tools_used,
    allowed_plugins,
    user_id,
    request_context,
    model_to_use=None,
    plain_text=None,
    artifact_manifest=None,
    suppressed_reentry_tools=None,
    tool_intent_repair_attempts=0,
    token_accumulator=None,
    failure_escalation_state=None,
    usage_accumulator=None,
    tool_routing=None,
):
    plain_text_preview = str(plain_text or "").strip()[:_TEXT_PREVIEW_LIMIT]
    repair_content = (
        TOOL_INTENT_REPAIR_PROMPT
        if not plain_text_preview
        else f"{TOOL_INTENT_REPAIR_PROMPT}\n\nUndelivered assistant text: {plain_text_preview}"
    )
    logger.warning("Retrying plain-text tool intent for chat_id=%s", chat_id)

    return await _run_reentry_completion(
        helper,
        chat_id,
        stream,
        times,
        tools_used,
        allowed_plugins,
        user_id,
        request_context,
        model_to_use=model_to_use,
        artifact_manifest=artifact_manifest,
        suppressed_reentry_tools=suppressed_reentry_tools,
        retry_plain_text_tool_intent=True,
        tool_intent_repair_attempts=tool_intent_repair_attempts + 1,
        token_accumulator=token_accumulator,
        failure_escalation_state=failure_escalation_state,
        usage_accumulator=usage_accumulator,
        ephemeral_messages=[{"role": "user", "content": repair_content}],
        tool_routing=tool_routing,
    )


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
):
    tool_calls = []
    offered_tool_names = getattr(response, "offered_tool_names", None)
    try:
        if token_accumulator is not None:
            tokens = _response_total_tokens(response)
            if tokens:
                token_accumulator.append(tokens)
        if usage_accumulator is not None:
            split = _response_prompt_completion_tokens(response)
            if split is not None:
                usage_accumulator.append(split)
        artifact_manifest = list(artifact_manifest or [])
        suppressed_reentry_tools = set(suppressed_reentry_tools or ())
        if failure_escalation_state is None:
            failure_escalation_state = {"seen": set(), "escalated": set()}
        if request_context is not None:
            chat_id = request_context.chat_id
            user_id = request_context.user_id

        if allowed_plugins is None:
            allowed_plugins = ['All']
        allowed_plugins = helper.plugin_manager.filter_allowed_plugins(allowed_plugins)

        def delivery_contract_required():
            return _delivery_contract_required(
                helper,
                chat_id,
                final_delivery_required,
                initial_plain_response=times == 0 and not tools_used,
            )

        async def enforce_delivery_contract_if_needed(plain_text=None):
            if not delivery_contract_required():
                return None
            if delivery_repair_attempts >= DELIVERY_REPAIR_MAX_ATTEMPTS:
                logger.error("Delivery contract retry failed for chat_id=%s", chat_id)
                return _delivery_contract_error(helper), tools_used
            return await _retry_missing_delivery_tool(
                helper,
                chat_id,
                stream,
                times,
                tools_used,
                allowed_plugins,
                user_id,
                request_context,
                model_to_use,
                delivery_repair_attempts,
                plain_text,
                artifact_manifest,
                suppressed_reentry_tools,
                token_accumulator,
                failure_escalation_state,
                usage_accumulator=usage_accumulator,
            )

        async def retry_plain_text_tool_intent_if_needed(plain_text=None):
            if (
                not retry_plain_text_tool_intent
                or tool_intent_repair_attempts >= TOOL_INTENT_REPAIR_MAX_ATTEMPTS
                or not _looks_like_plain_text_tool_intent(plain_text)
            ):
                return None
            return await _retry_plain_text_tool_intent(
                helper,
                chat_id,
                stream,
                times,
                tools_used,
                allowed_plugins,
                user_id,
                request_context,
                model_to_use,
                plain_text,
                artifact_manifest,
                suppressed_reentry_tools,
                tool_intent_repair_attempts,
                token_accumulator,
                failure_escalation_state,
                usage_accumulator=usage_accumulator,
            )

        repair_tool_intent = (
            retry_plain_text_tool_intent
            and tool_intent_repair_attempts < TOOL_INTENT_REPAIR_MAX_ATTEMPTS
        )

        async def inspect_text_stream(first_item):
            requires_delivery = delivery_contract_required()
            if not requires_delivery and not repair_tool_intent:
                return None
            buffered_items = [first_item]
            text_parts = [_stream_item_content(first_item)]
            try:
                async for next_item in response:
                    if stream_chunk_tool_call_deltas(next_item):
                        if requires_delivery:
                            return await dispatch_later(next_item, response)
                        buffered_items.append(next_item)
                        return _MixedToolStream(buffered_items, response, dispatch_later, tools_used), tools_used
                    buffered_items.append(next_item)
                    text_parts.append(_stream_item_content(next_item))
            except ProviderStreamError as e:
                logger.error(
                    "API Error while buffering plain-text tool intent stream error=%s",
                    type(e).__name__,
                )
                if not requires_delivery:
                    return _replay_stream_items(buffered_items), tools_used
            plain_text = "".join(text_parts)
            enforced = await enforce_delivery_contract_if_needed(plain_text)
            if enforced is not None:
                return enforced
            repaired = await retry_plain_text_tool_intent_if_needed(plain_text)
            if repaired is not None:
                return repaired
            return _replay_stream_items(buffered_items), tools_used

        async def dispatch_later(first_item, remaining):
            prefixed = _PrefixedStream(first_item, remaining)
            prefixed.offered_tool_names = offered_tool_names
            return await handle_function_call(
                helper, chat_id, prefixed, True,
                times, tools_used, allowed_plugins, user_id, request_context,
                final_delivery_required, model_to_use, delivery_repair_attempts,
                artifact_manifest, suppressed_reentry_tools, retry_plain_text_tool_intent,
                tool_intent_repair_attempts, token_accumulator, failure_escalation_state,
                usage_accumulator=usage_accumulator,
            )

        if stream:
            try:
                tool_call_parts = {}
                async for item in response:
                    if not stream_chunk_has_choice(item):
                        if tool_call_parts or delivery_contract_required() or repair_tool_intent:
                            continue
                        return _MixedToolStream((item,), response, dispatch_later, tools_used), tools_used
                    tool_call_deltas = stream_chunk_tool_call_deltas(item)
                    if tool_call_deltas:
                        if (
                            stream_chunk_text_delta(item)
                            and not tool_call_parts
                            and not isinstance(response, _PrefixedStream)
                            and not delivery_contract_required()
                        ):
                            return _MixedToolStream((item,), response, dispatch_later, tools_used), tools_used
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
                        repaired = await inspect_text_stream(item)
                        if repaired is not None:
                            return repaired
                        return _MixedToolStream((item,), response, dispatch_later, tools_used), tools_used
            except ProviderStreamError as e:
                logger.error(
                    "API Error in function call streaming error=%s",
                    type(e).__name__,
                )
                return response, tools_used
            for idx, entry in sorted(tool_call_parts.items(), key=lambda x: x[0]):
                entry["id"] = entry["id"] or f"call_{idx}"
                entry["name"] = _to_canonical_tool_name(
                    helper.plugin_manager,
                    entry.get("model_name") or entry["name"],
                )
                tool_calls.append(entry)
        else:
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
                else:
                    plain_text = getattr(first_message, "content", None)
                    enforced = await enforce_delivery_contract_if_needed(plain_text)
                    if enforced is not None:
                        return enforced
                    repaired = await retry_plain_text_tool_intent_if_needed(plain_text)
                    if repaired is not None:
                        return repaired
                    return response, tools_used
            else:
                enforced = await enforce_delivery_contract_if_needed()
                if enforced is not None:
                    return enforced
                return response, tools_used

        if not tool_calls:
            enforced = await enforce_delivery_contract_if_needed()
            if enforced is not None:
                return enforced
            return response, tools_used

        if offered_tool_names == frozenset() and times > (
            helper.config['functions_max_consecutive_calls']
            + (DELIVERY_GRACE_ROUNDS if final_delivery_required else 0)
        ):
            raise RuntimeError("The model requested tools after the tool-call limit.")

        request_session_id = getattr(request_context, "session_id", None)
        model_to_use = model_to_use or await _get_current_model(
            helper,
            _model_owner(chat_id, user_id, request_session_id),
            session_id=request_session_id,
        )
        _log_model_tool_calls(
            chat_id=chat_id,
            model_to_use=model_to_use,
            stream=stream,
            tool_calls=tool_calls,
        )
        _record_session_event(helper, {
            "type": "tool_calls_received",
            "chat_id": chat_id,
            "model": model_to_use,
            "stream": stream,
            "tool_calls": _tool_calls_payload(tool_calls),
        })
        uses_structured_tool_history = getattr(helper, "_uses_structured_tool_history", lambda _model: False)
        add_assistant_tool_calls_to_history = getattr(helper, "_add_assistant_tool_calls_to_history", None)
        structured_tool_history = (
            uses_structured_tool_history(model_to_use)
            and callable(add_assistant_tool_calls_to_history)
            and all(call.get("id") for call in tool_calls)
        )
        if structured_tool_history:
            add_assistant_tool_calls_to_history(chat_id, tool_calls)
        mode_defers_direct_results = bool(
            getattr(helper, "_defer_direct_tool_results", lambda _chat_id: False)(chat_id)
        )
        agent_delivery_workflow = (
            _agent_delivery_workflow_active(tool_calls, tools_used)
            and _delivery_tool_is_allowed(helper, allowed_plugins)
        )
        defer_direct_results = mode_defers_direct_results or agent_delivery_workflow
        if defer_direct_results:
            logger.info("Direct tool results will be deferred for chat_id=%s", chat_id)

        def add_tool_result(tool_name, tool_response, tool_call_id=None):
            if structured_tool_history:
                helper._add_function_call_to_history(
                    chat_id=chat_id,
                    function_name=tool_name,
                    content=tool_response,
                    tool_call_id=tool_call_id,
                    model_to_use=model_to_use,
                )
            else:
                helper._add_function_call_to_history(
                    chat_id=chat_id,
                    function_name=tool_name,
                    content=tool_response,
                    model_to_use=model_to_use,
                )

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
                logger.warning("%s chat_id=%s tool_call_id=%s", error, chat_id, tool_call_id)
                errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': error}, ensure_ascii=False)))
                continue
            if tool_name == ENABLE_DOMAIN_TOOL_NAME:
                try:
                    args = json.loads(arguments)
                    if not isinstance(args, dict):
                        raise TypeError("tool arguments must be a JSON object")
                    raw_domains = args.get("domains")
                    if isinstance(raw_domains, str):
                        raw_domains = [raw_domains]
                    if not isinstance(raw_domains, list) or not raw_domains:
                        raise TypeError("domains must be a non-empty list")
                    if tool_routing is None:
                        outcome = {
                            "enabled_domains": [],
                            "added_plugins": [],
                            "message": "Dynamic tool routing is not active for this turn.",
                        }
                    else:
                        outcome = tool_routing.enable_domains(raw_domains)
                        allowed_plugins = helper.plugin_manager.filter_allowed_plugins(
                            tool_routing.active_plugins
                        )
                    synthetic_results.append(
                        (tool_name, tool_call_id, json.dumps(outcome, ensure_ascii=False))
                    )
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        "Invalid arguments for %s chat_id=%s error=%s",
                        ENABLE_DOMAIN_TOOL_NAME, chat_id, type(exc).__name__,
                    )
                    errors.append((
                        tool_name,
                        canonical_arguments,
                        tool_call_id,
                        json.dumps({'error': f'Invalid arguments for {tool_name}'}, ensure_ascii=False),
                    ))
                continue
            logger.info(
                "Preparing tool call chat_id=%s tool_call_id=%s model_name=%s canonical_name=%s",
                chat_id,
                tool_call_id,
                model_tool_name,
                tool_name,
            )
            if not helper.plugin_manager.is_function_allowed(tool_name, allowed_plugins):
                error = f'Tool {tool_name} is not allowed in the current chat mode'
                logger.warning(
                    "%s chat_id=%s tool_call_id=%s model_name=%s",
                    error,
                    chat_id,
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
                if request_context is not None:
                    args['chat_id'] = request_context.plugin_chat_id
                    args['user_id'] = request_context.user_id
                    if request_context.message_id is not None:
                        args['message_id'] = request_context.message_id
                else:
                    args['chat_id'] = int(chat_id) if chat_id is not None else chat_id
                    args['user_id'] = user_id if user_id is not None else args['chat_id']
                if tool_name in DANGEROUS_TOOL_NAMES:
                    tainted = _tainted_plugin_ids(helper, tools_used)
                    if tainted:
                        logger.warning(
                            "Dangerous tool %s called chat_id=%s user_id=%s after untrusted "
                            "content from plugins=%s",
                            tool_name, chat_id, user_id, sorted(tainted),
                        )
                routing_error = _skill_script_routing_error(
                    helper, chat_id, tool_name, args,
                    session_id=getattr(request_context, "session_id", None),
                )
                if routing_error:
                    logger.warning("Skill routing rejected tool=%s", tool_name)
                    errors.append((
                        tool_name,
                        _canonical_tool_arguments(json.dumps(args, ensure_ascii=False)),
                        tool_call_id,
                        json.dumps(routing_error, ensure_ascii=False),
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
                    chat_id,
                    tool_call_id,
                    model_tool_name,
                    tool_name,
                    type(exc).__name__,
                )
                errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': f'Invalid arguments for {tool_name}'}, ensure_ascii=False)))
            except TypeError as exc:
                logger.error(
                    "Invalid tool arguments chat_id=%s tool_call_id=%s model_name=%s canonical_name=%s error_type=%s",
                    chat_id,
                    tool_call_id,
                    model_tool_name,
                    tool_name,
                    type(exc).__name__,
                )
                errors.append((tool_name, canonical_arguments, tool_call_id, json.dumps({'error': f'Invalid arguments for {tool_name}'}, ensure_ascii=False)))

        plan_preflight = getattr(helper, "plan_preflight_required", None)
        plan_required = bool(
            prepared
            and callable(plan_preflight)
            and await asyncio.to_thread(
                plan_preflight, chat_id, user_id, request_session_id,
                [{"name": call[0]} for call in prepared],
            )
        )
        if plan_required:
            planner_calls = []
            for call in prepared:
                tool_name, _, _, canonical_arguments, tool_call_id = call
                if tool_name == MANAGE_PLAN_TOOL_NAME:
                    planner_calls.append(call)
                    continue
                errors.append((
                    tool_name, canonical_arguments, tool_call_id,
                    json.dumps({"error": f"Call {MANAGE_PLAN_TOOL_NAME} to create a plan before executing tools."}),
                ))
            prepared = planner_calls

        # Snapshot the in_progress task BEFORE running the batch. If the batch
        # itself contains manage_plan_tasks (which can flip the in_progress task),
        # we want re-plan bookkeeping to attribute the failures to the task that
        # was active when the batch started, not the one chosen mid-batch.
        replan_pre_snapshot: tuple[str | None, str | None] | None = None
        agent_plugin_snapshot = None
        try:
            agent_plugin_snapshot = helper.plugin_manager.get_plugin(DELIVERY_PLUGIN_PREFIX[:-1])
            if agent_plugin_snapshot is not None:
                snapshot_scope = compute_session_scope_key(
                    chat_id, user_id, getattr(request_context, "session_id", None),
                )
                pre_task_id = await asyncio.to_thread(
                    agent_plugin_snapshot._current_in_progress_task_id,
                    snapshot_scope,
                )
                replan_pre_snapshot = (snapshot_scope, pre_task_id)
        except Exception as exc:
            logger.debug(
                "agent_tools re-plan pre-snapshot failed error=%s",
                type(exc).__name__,
            )

        semaphore = _tool_call_batch_semaphore()
        results = await _execute_prepared_tool_calls(
            helper,
            prepared,
            request_context,
            semaphore,
            _tool_call_global_semaphore(helper),
        )

        direct_results_collected: list = []
        failed_calls: list[tuple[str, str]] = []
        # Per-batch outcome log for re-plan trigger bookkeeping. (tool_name, success).
        tool_outcomes: list[tuple[str, bool]] = []
        seen_artifact_paths = {
            entry.get("path") for entry in artifact_manifest if isinstance(entry, dict)
        }
        seen_artifact_paths.discard(None)
        batch_artifact_count = 0
        repeated_failures: list[tuple[str, str]] = []
        prior_failure_fingerprints = set(failure_escalation_state.get("seen") or set())
        batch_failure_fingerprints: set[tuple[str, str, str]] = set()
        for (tool_name, _model_tool_name, _, canonical_arguments, tool_call_id), tool_response in zip(prepared, results):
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
            suppressed_reentry_tools.update(_suppressed_reentry_tools(tool_result))
            retry_plain_text_tool_intent = (
                retry_plain_text_tool_intent
                or _requires_plain_text_tool_intent_retry(tool_result)
            )
            if (
                tool_result.success
                and (defer_direct_results or tool_result.artifacts)
                and _delivery_tool_is_allowed(helper, allowed_plugins)
            ):
                final_delivery_required = True
            tool_outcomes.append((tool_name, bool(tool_result.success)))
            for entry in tool_result.artifacts:
                before = len(artifact_manifest)
                _append_artifact_entry(artifact_manifest, seen_artifact_paths, entry)
                if len(artifact_manifest) > before:
                    batch_artifact_count += 1
            is_dr = isinstance(tool_result.direct_result, dict)
            if is_dr and not _should_defer_direct_result(
                tool_response,
                defer_direct_results,
                tool_name,
            ):
                direct_results_collected.append(tool_response)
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
                            failure_escalation_state,
                            prior_failure_fingerprints,
                            tool_name,
                            canonical_arguments,
                            tool_result.error or tool_result.content[:200],
                        ):
                            repeated_failures.append(
                                (tool_name, tool_result.error or tool_result.content[:200])
                            )
                        batch_failure_fingerprints.add(_tool_failure_fingerprint(
                            tool_name,
                            canonical_arguments,
                            tool_result.error or tool_result.content[:200],
                        ))
                        failed_calls.append(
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
                failure_escalation_state,
                prior_failure_fingerprints,
                tool_name,
                canonical_arguments,
                err_tr.error or err_tr.content[:200],
            ):
                repeated_failures.append((tool_name, err_tr.error or err_tr.content[:200]))
            batch_failure_fingerprints.add(_tool_failure_fingerprint(
                tool_name,
                canonical_arguments,
                err_tr.error or err_tr.content[:200],
            ))
            failed_calls.append(
                (tool_name, err_tr.error or err_tr.content[:200])
            )
            tool_outcomes.append((tool_name, False))

        failure_escalation_state.setdefault("seen", set()).update(batch_failure_fingerprints)

        # Re-plan trigger bookkeeping. agent_tools tracks consecutive tool
        # failures per in_progress task and schedules a system-message inject
        # on the next chat request via on_before_chat_request. Wrapped in
        # try/except — this bookkeeping must never break the tool loop.
        #
        # Policy: collapse the whole batch to a single outcome, attributed to
        # the task that was in_progress BEFORE the batch started (taken from
        # replan_pre_snapshot). The planner's own ``agent_tools.manage_plan_tasks``
        # call is ignored — its job is to update the plan, not to count toward
        # exec-tool failure streaks. If every non-planner call succeeded, the
        # batch is a success (streak resets). Any non-planner failure makes
        # the whole batch a failure (streak increments by 1, not by N).
        try:
            agent_plugin = agent_plugin_snapshot if replan_pre_snapshot is not None else None
            if agent_plugin is not None and tool_outcomes:
                replan_scope, in_progress_task_id = replan_pre_snapshot
                exec_outcomes = [
                    (name, success)
                    for name, success in tool_outcomes
                    if name != MANAGE_PLAN_TOOL_NAME
                ]
                if exec_outcomes:
                    batch_success = all(success for _, success in exec_outcomes)
                    representative_name = next(
                        (name for name, success in exec_outcomes if not success),
                        exec_outcomes[0][0],
                    )
                    await agent_plugin._record_tool_outcome(
                        replan_scope,
                        in_progress_task_id,
                        batch_success,
                        representative_name,
                    )
        except Exception as exc:
            logger.debug(
                "agent_tools re-plan bookkeeping failed error=%s",
                type(exc).__name__,
            )

        ephemeral_messages: list[dict] = []
        if repeated_failures and not direct_results_collected:
            skills_agent_mode = _is_skills_agent_mode(helper, chat_id)
            ephemeral_messages.append({
                "role": "user",
                "content": _format_repeated_failure_note(
                    repeated_failures,
                    skills_agent=skills_agent_mode,
                ),
            })
            if skills_agent_mode:
                final_delivery_required = True

        if failed_calls and not direct_results_collected:
            ephemeral_messages.append({
                "role": "user",
                "content": _format_reflection_note(failed_calls),
            })

        if direct_results_collected:
            if len(direct_results_collected) == 1:
                return direct_results_collected[0], tools_used
            return _merge_direct_results_into_final(direct_results_collected), tools_used

        if batch_artifact_count:
            _conversation_messages(helper, chat_id).append({
                "role": "user",
                "content": _artifact_manifest_message(artifact_manifest),
            })

        return await _run_reentry_completion(
            helper,
            chat_id,
            stream,
            times,
            tools_used,
            allowed_plugins,
            user_id,
            request_context,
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
            force_planner_tool=bool(plan_required and not prepared),
            ephemeral_messages=ephemeral_messages,
            completed_tool_calls_count=len(tool_calls),
            tool_routing=tool_routing,
        )
    except Exception as exc:
        logger.error('Error in function call handling error=%s', type(exc).__name__)
        raise
