from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from ..ai_events import event_to_log_dict
from ..chat_response_utils import late_system_messages_as_user
from ..context_compaction import encoding_for_model_or_default
from ..request_context import GoalTokenBudgetExceeded
from ..session_logger import get_trace
from ..utils import is_direct_result, log_exception_shape
from .runtime_context import (
    _STREAM_USAGE_ACCUMULATOR,
    _SUPPRESS_AUTO_USAGE_RECORDING,
    _TURN_STATS,
    _USAGE_CONTEXT,
)

logger = logging.getLogger(__name__)

USAGE_SOURCES = frozenset({"chat", "vision", "subagent", "cron", "hindsight", "plugin", "utility"})


def _infer_usage_source(kind: str | None) -> str:
    if kind == "vision":
        return "vision"
    if kind in {"session_name", "summary", "auto_chat_mode", "steering_router"}:
        return "utility"
    if kind in {"main", "empty_retry", "tool_reentry", "side_question"}:
        return "chat"
    if kind in {"ask", "chat_completion"}:
        return "plugin"
    return "plugin"


def _extract_usage_counts(usage: Any) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    prompt_tokens: Any = getattr(usage, "prompt_tokens", None)
    completion_tokens: Any = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    valid_prompt = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens > 0
    valid_completion = (
        isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) and completion_tokens > 0
    )
    if (total_tokens is None or total_tokens == 0) and valid_prompt and valid_completion:
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


def _tool_specs_footprint(tools: Any) -> tuple[int, int, int]:
    if not tools:
        return (0, 0, 0)
    try:
        tools_count = len(tools)
    except TypeError:
        return (0, 0, 0)
    try:
        serialized = json.dumps(tools, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return (tools_count, 0, 0)
    tools_chars = len(serialized)
    tools_approx_tokens = tools_chars // 4
    return (tools_count, tools_chars, tools_approx_tokens)


def _make_stream_chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
    has_choice: bool = True,
) -> Any:
    if not has_choice:
        return SimpleNamespace(choices=[], usage=usage)
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(
        delta=delta,
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


class _AIProviderStreamProxy:
    def __init__(
        self,
        events: Any,
        *,
        kind: str,
        provider: str,
        session_logger: Any,
        offered_tool_names,
        initial_events: list[Any] | None = None,
    ):
        self._events = events
        self._kind = kind
        self._provider = provider
        self._session_logger = session_logger
        self.offered_tool_names = offered_tool_names
        self._iterator = None
        self._pending_events = deque(initial_events or ())
        self._pending_chunks: deque[Any] = deque()
        self._completed = False
        self._text_chars = 0
        self._emitted_text = False
        self._tool_call_count = 0
        self._error_count = 0
        self._finish_reason: str | None = None
        self.usage: Any = None

    def __aiter__(self):
        if self._iterator is None:
            self._iterator = self._events.__aiter__()
        return self

    def _record(self, event: dict[str, Any]) -> None:
        if self._session_logger is not None and get_trace() is not None:
            self._session_logger.record(event)

    def _convert_event(self, event: Any) -> list[Any]:
        from ..ai_events import (
            AIProviderError,
            AIResponseEnd,
            AIResponseStart,
            AITextDelta,
            AIThinkingDelta,
            AIToolCallReceived,
        )
        from ..ai_provider import ProviderStreamError

        if is_direct_result(event):
            return [event]
        if isinstance(event, AIResponseStart):
            return []
        if isinstance(event, AITextDelta):
            if event.delta:
                self._text_chars += len(event.delta)
                self._emitted_text = True
                return [_make_stream_chunk(content=event.delta)]
            return []
        if isinstance(event, AIThinkingDelta):
            if event.delta:
                return [_make_stream_chunk(reasoning_content=event.delta)]
            return []
        if isinstance(event, AIToolCallReceived):
            tc = event.tool_call
            idx = self._tool_call_count
            self._tool_call_count += 1
            tc_delta = SimpleNamespace(
                index=idx,
                id=tc.id,
                function=SimpleNamespace(
                    name=tc.model_name or tc.name,
                    arguments=tc.arguments,
                ),
            )
            return [_make_stream_chunk(tool_calls=[tc_delta])]
        if isinstance(event, AIProviderError):
            self._error_count += 1
            self._record(event_to_log_dict(event))
            if not event.recoverable:
                raise ProviderStreamError(event.message)
            return []
        if isinstance(event, AIResponseEnd):
            chunks: list[Any] = []
            if event.finish_reason is not None:
                self._finish_reason = event.finish_reason
            if event.usage is not None:
                self.usage = event.usage
            if event.message is not None:
                if not self._emitted_text and event.message.content:
                    self._text_chars += len(event.message.content)
                    self._emitted_text = True
                    chunks.append(_make_stream_chunk(content=event.message.content))
                if self._tool_call_count == 0 and event.message.tool_calls:
                    for tc in event.message.tool_calls:
                        idx = self._tool_call_count
                        self._tool_call_count += 1
                        tc_delta = SimpleNamespace(
                            index=idx,
                            id=tc.id,
                            function=SimpleNamespace(
                                name=tc.model_name or tc.name,
                                arguments=tc.arguments,
                            ),
                        )
                        chunks.append(_make_stream_chunk(tool_calls=[tc_delta]))
            if event.finish_reason is not None:
                chunks.append(_make_stream_chunk(finish_reason=event.finish_reason))
            if event.usage is not None:
                chunks.append(_make_stream_chunk(has_choice=False, usage=event.usage))
            return chunks
        return []

    async def __anext__(self):
        from ..ai_events import AIProviderError

        if self._iterator is None:
            self._iterator = self._events.__aiter__()
        while True:
            if self._pending_chunks:
                return self._pending_chunks.popleft()
            if self._pending_events:
                event = self._pending_events.popleft()
            else:
                try:
                    event = await self._iterator.__anext__()
                except StopAsyncIteration:
                    self.record_completed()
                    raise
                except Exception as exc:
                    self._error_count += 1
                    self._record(event_to_log_dict(AIProviderError(
                        message=str(exc),
                        recoverable=False,
                        data={
                            "kind": self._kind,
                            "provider": self._provider,
                        },
                    )))
                    raise
            chunks = self._convert_event(event)
            if chunks:
                self._pending_chunks.extend(chunks)
                return self._pending_chunks.popleft()

    async def aclose(self) -> None:
        close = None
        if self._iterator is not None:
            close = getattr(self._iterator, "aclose", None)
        if close is None:
            close = getattr(self._events, "aclose", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result

    def record_completed(self) -> None:
        if self._completed:
            return
        self._completed = True
        self._record({
            "type": "ai_provider_response",
            "kind": self._kind,
            "provider": self._provider,
            "text_chars": self._text_chars,
            "tool_call_count": self._tool_call_count,
            "error_count": self._error_count,
            "finish_reason": self._finish_reason,
        })


class ProviderCallsMixin:
    """Запросы к модели через провайдера: вызов, поток, логирование и учёт расхода токенов."""

    # Предоставляют OpenAIHelper и другие его части:
    config: dict[str, Any]

    def set_usage_recorder(self, recorder) -> None:
        self._usage_recorder = recorder

    async def record_media_usage(self, user_id, amount, *, kind, model):
        recorder = getattr(self, "_usage_recorder", None)
        if recorder is None or user_id is None:
            return
        try:
            await recorder(user_id, amount, kind=kind, model=model)
        except Exception as exc:
            logger.error("Failed to record media usage error=%s", type(exc).__name__)

    @contextmanager
    def suppress_auto_usage_recording(self):
        token = _SUPPRESS_AUTO_USAGE_RECORDING.set(True)
        try:
            yield
        finally:
            _SUPPRESS_AUTO_USAGE_RECORDING.reset(token)

    @contextmanager
    def usage_recording_scope(self, *, user_id=None, source=None, suppress: bool | None = None):
        current = _USAGE_CONTEXT.get()
        merged_user_id = user_id if user_id is not None else (current[0] if current is not None else None)
        merged_source = source if source is not None else (current[1] if current is not None else None)
        ctx_token = _USAGE_CONTEXT.set((merged_user_id, merged_source))
        suppress_token = (
            _SUPPRESS_AUTO_USAGE_RECORDING.set(bool(suppress))
            if suppress is not None
            else None
        )
        try:
            yield
        finally:
            if suppress_token is not None:
                _SUPPRESS_AUTO_USAGE_RECORDING.reset(suppress_token)
            _USAGE_CONTEXT.reset(ctx_token)

    def _resolve_usage_attribution(self, *, kind, usage_user_id=None, usage_source=None):
        ctx = _USAGE_CONTEXT.get()
        resolved_user_id = usage_user_id if usage_user_id is not None else (ctx[0] if ctx is not None else None)
        if resolved_user_id is None:
            trace = get_trace()
            resolved_user_id = getattr(trace, 'user_id', None) if trace is not None else None
        resolved_source = usage_source if usage_source is not None else (ctx[1] if ctx is not None else None)
        if not resolved_source:
            resolved_source = _infer_usage_source(kind)
        return resolved_user_id, resolved_source

    async def _maybe_record_usage(
        self,
        *,
        kind,
        model,
        usage,
        usage_user_id=None,
        usage_source=None,
    ) -> None:
        recorder = getattr(self, '_usage_recorder', None)
        if recorder is None or _SUPPRESS_AUTO_USAGE_RECORDING.get() or usage is None:
            return
        prompt_tokens, completion_tokens, total_tokens = _extract_usage_counts(usage)
        if not isinstance(total_tokens, int) or isinstance(total_tokens, bool) or total_tokens <= 0:
            return
        user_id, source = self._resolve_usage_attribution(
            kind=kind,
            usage_user_id=usage_user_id,
            usage_source=usage_source,
        )
        if user_id is None:
            logger.debug(
                "Skipping automatic usage recording: unresolved user_id kind=%s model=%s total_tokens=%s",
                kind,
                model,
                total_tokens,
            )
            return
        try:
            await recorder(
                user_id,
                total_tokens,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                source=source,
                kind=kind,
            )
        except Exception as exc:
            logger.warning(
                "Automatic usage recording failed kind=%s source=%s error=%s",
                kind,
                source,
                log_exception_shape(exc),
            )

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list,
        tools: list | None = None,
        tool_choice=None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        json_mode: bool = False,
        response_format: dict | None = None,
        extra_headers: dict | None = None,
        kind: str = 'chat_completion',
        usage_user_id=None,
        usage_source: str | None = None,
        **extra,
    ):
        """Low-level chat completion through the configured chat-response path.

        Does not mutate history, does not synthesize messages, does not pick
        the model. For high-level chat interactions use ``ask`` or
        ``get_chat_response`` instead.
        """
        kwargs: dict = {"model": model, "messages": messages, "stream": stream}
        if tools is not None and not tools:
            # Some OpenAI-compatible gateways reject tools=[] with a 400 error
            # regardless of tool_choice. "No tools" always means tools=None.
            tools = None
            tool_choice = "none"
        if tools is not None and tool_choice != "none":
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        kwargs["extra_headers"] = (
            extra_headers if extra_headers is not None else {"X-Title": "tgBot"}
        )
        if stream and self.config.get("stream_include_usage") and "stream_options" not in extra:
            kwargs["stream_options"] = {"include_usage": True}
        if extra:
            kwargs.update(extra)
        usage_kwargs: dict[str, Any] = {}
        if usage_user_id is not None:
            usage_kwargs["usage_user_id"] = usage_user_id
        if usage_source is not None:
            usage_kwargs["usage_source"] = usage_source
        return await self._create_chat_response_completion(
            kind=kind,
            **usage_kwargs,
            **kwargs,
        )

    async def _timed_create(self, *, kind, usage_user_id=None, usage_source=None, **kwargs):
        """Wrapper around client.chat.completions.create: measures duration,
        writes an llm_call event to session_logger (when a trace is active),
        and updates per-turn aggregates. For stream=True duration = TTFB,
        usage is unavailable."""
        start = time.monotonic()
        slog = getattr(self, 'session_logger', None)
        if slog is not None and get_trace() is not None:
            slog.record({
                'type': 'llm_request',
                'kind': kind,
                'model': kwargs.get('model'),
                'payload': kwargs,
            })
        trace = get_trace()
        logger.info("LLM request request_id=%s kind=%s model=%s stream=%s tools_count=%d",
                    trace.turn_id if trace else None, kind, kwargs.get('model'),
                    bool(kwargs.get('stream')), len(kwargs.get('tools') or []))
        try:
            response = await self._provider.create_response(self._ai_provider_request_from_kwargs(kwargs))
        except Exception as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            if trace is None:
                bg_user_id, bg_source = self._resolve_usage_attribution(
                    kind=kind, usage_user_id=usage_user_id, usage_source=usage_source,
                )
                logger.error(
                    "LLM request failed background=True kind=%s model=%s user_id=%s source=%s duration_ms=%d error_type=%s",
                    kind, kwargs.get('model'), bg_user_id, bg_source, duration_ms, type(exc).__name__,
                )
            else:
                logger.error(
                    "LLM request failed request_id=%s kind=%s model=%s duration_ms=%d error_type=%s",
                    trace.turn_id, kind, kwargs.get('model'),
                    duration_ms, type(exc).__name__,
                )
            if slog is not None and get_trace() is not None:
                slog.record({
                    'type': 'llm_error',
                    'kind': kind,
                    'model': kwargs.get('model'),
                    'error': str(exc),
                    'payload': kwargs,
                })
            raise
        duration_ms = int((time.monotonic() - start) * 1000)
        is_stream = bool(kwargs.get('stream'))
        usage = getattr(response, 'usage', None) if not is_stream else None
        if trace is None:
            bg_user_id, bg_source = self._resolve_usage_attribution(
                kind=kind, usage_user_id=usage_user_id, usage_source=usage_source,
            )
            p_tok, c_tok, t_tok = _extract_usage_counts(usage)
            logger.info(
                "LLM request completed background=True kind=%s model=%s user_id=%s source=%s "
                "prompt_tokens=%s completion_tokens=%s total_tokens=%s cached_tokens=%s duration_ms=%d",
                kind, kwargs.get('model'), bg_user_id, bg_source, p_tok, c_tok, t_tok,
                getattr(usage, 'cached_tokens', None), duration_ms,
            )
        else:
            logger.info(
                "LLM request completed request_id=%s kind=%s model=%s prompt_tokens=%s cached_tokens=%s duration_ms=%d",
                trace.turn_id, kind, kwargs.get('model'),
                getattr(usage, 'prompt_tokens', None), getattr(usage, 'cached_tokens', None), duration_ms,
            )
        stats = _TURN_STATS.get()
        if stats is not None:
            stats['round_trips'] += 1
            stats['llm_ms'] += duration_ms
        if slog is not None and get_trace() is not None:
            event = {
                'type': 'llm_call', 'kind': kind,
                'model': kwargs.get('model'),
                'duration_ms': duration_ms, 'stream': is_stream,
                'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None, 'cached_tokens': None,
                'finish_reason': None, 'tools_count': len(kwargs.get('tools') or []),
                'tool_calls_returned': None,
                'response_tool_calls': None,
            }
            if not is_stream:
                try:
                    if usage is not None:
                        event['prompt_tokens'] = getattr(usage, 'prompt_tokens', None)
                        event['completion_tokens'] = getattr(usage, 'completion_tokens', None)
                        event['total_tokens'] = getattr(usage, 'total_tokens', None)
                        event['cached_tokens'] = getattr(usage, 'cached_tokens', None)
                    choices = getattr(response, 'choices', None) or []
                    if choices:
                        event['finish_reason'] = getattr(choices[0], 'finish_reason', None)
                        msg = getattr(choices[0], 'message', None)
                        tcs = getattr(msg, 'tool_calls', None) if msg is not None else None
                        event['tool_calls_returned'] = len(tcs) if tcs else 0
                        event['response_tool_calls'] = [
                            {
                                'tool_call_id': getattr(tc, 'id', None),
                                'name': getattr(getattr(tc, 'function', None), 'name', None),
                                'arguments': getattr(getattr(tc, 'function', None), 'arguments', None),
                            }
                            for tc in (tcs or [])
                        ] if tcs else []
                except Exception:
                    pass
            slog.record(event)
        if not is_stream:
            await self._maybe_record_usage(
                kind=kind,
                model=kwargs.get('model'),
                usage=usage,
                usage_user_id=usage_user_id,
                usage_source=usage_source,
            )
        return response

    def _ai_provider_request_from_kwargs(self, kwargs: dict[str, Any]):
        from ..ai_provider import AIProviderRequest

        known_keys = {
            "model",
            "messages",
            "stream",
            "tools",
            "tool_choice",
            "temperature",
            "max_tokens",
            "response_format",
            "extra_headers",
            "usage_user_id",
            "usage_source",
        }
        extra = {
            key: value
            for key, value in kwargs.items()
            if key not in known_keys and value is not None
        }
        return AIProviderRequest(
            model=kwargs["model"],
            messages=tuple(kwargs.get("messages") or ()),
            stream=bool(kwargs.get("stream", False)),
            tools=kwargs.get("tools"),
            tool_choice=kwargs.get("tool_choice"),
            temperature=kwargs.get("temperature"),
            max_tokens=kwargs.get("max_tokens"),
            response_format=kwargs.get("response_format"),
            extra_headers=kwargs.get("extra_headers"),
            extra=extra,
        )

    async def _timed_provider_stream(self, *, kind, request, kwargs, usage_user_id=None, usage_source=None):
        from ..ai_events import AIResponseEnd, AIToolCallReceived

        start = time.monotonic()
        slog = getattr(self, 'session_logger', None)
        if slog is not None and get_trace() is not None:
            slog.record({
                'type': 'llm_request',
                'kind': kind,
                'model': kwargs.get('model'),
                'payload': kwargs,
            })
        trace = get_trace()
        if logger.isEnabledFor(logging.INFO):
            tools_count, tools_chars, tools_approx_tokens = _tool_specs_footprint(kwargs.get('tools'))
            logger.info(
                "LLM request request_id=%s kind=%s model=%s stream=%s tools_count=%d tools_chars=%d tools_approx_tokens=%d",
                trace.turn_id if trace else None,
                kind,
                kwargs.get('model'),
                bool(kwargs.get('stream')),
                tools_count,
                tools_chars,
                tools_approx_tokens,
            )
        first_finish_reason = None
        last_usage = None
        final_tool_calls = None
        received_tool_calls = []
        recorded_stream_usage = False
        telemetry_finalized = False

        async def _finalize_telemetry() -> None:
            nonlocal telemetry_finalized
            if telemetry_finalized:
                return
            telemetry_finalized = True
            duration_ms = int((time.monotonic() - start) * 1000)
            if trace is None:
                bg_user_id, bg_source = self._resolve_usage_attribution(
                    kind=kind, usage_user_id=usage_user_id, usage_source=usage_source,
                )
                p_tok, c_tok, t_tok = _extract_usage_counts(last_usage)
                logger.info(
                    "LLM request completed background=True kind=%s model=%s user_id=%s source=%s "
                    "prompt_tokens=%s completion_tokens=%s total_tokens=%s cached_tokens=%s duration_ms=%d",
                    kind,
                    kwargs.get('model'),
                    bg_user_id,
                    bg_source,
                    p_tok,
                    c_tok,
                    t_tok,
                    getattr(last_usage, 'cached_tokens', None),
                    duration_ms,
                )
            else:
                logger.info(
                    "LLM request completed request_id=%s kind=%s model=%s prompt_tokens=%s cached_tokens=%s duration_ms=%d",
                    trace.turn_id,
                    kind,
                    kwargs.get('model'),
                    getattr(last_usage, 'prompt_tokens', None),
                    getattr(last_usage, 'cached_tokens', None),
                    duration_ms,
                )
            stats = _TURN_STATS.get()
            if stats is not None:
                stats['round_trips'] += 1
                stats['llm_ms'] += duration_ms
            if slog is not None and get_trace() is not None:
                tcs = final_tool_calls if final_tool_calls is not None else tuple(received_tool_calls)
                call_event = {
                    'type': 'llm_call',
                    'kind': kind,
                    'model': kwargs.get('model'),
                    'duration_ms': duration_ms,
                    'stream': bool(kwargs.get('stream')),
                    'prompt_tokens': getattr(last_usage, 'prompt_tokens', None) if last_usage is not None else None,
                    'completion_tokens': getattr(last_usage, 'completion_tokens', None) if last_usage is not None else None,
                    'total_tokens': getattr(last_usage, 'total_tokens', None) if last_usage is not None else None,
                    'cached_tokens': getattr(last_usage, 'cached_tokens', None) if last_usage is not None else None,
                    'finish_reason': first_finish_reason,
                    'tools_count': len(kwargs.get('tools') or []),
                    'tool_calls_returned': len(tcs) if tcs else 0,
                    'response_tool_calls': [
                        {
                            'tool_call_id': getattr(tc, 'id', None),
                            'name': getattr(tc, 'name', None),
                            'arguments': getattr(tc, 'arguments', None),
                        }
                        for tc in tcs
                    ] if tcs else [],
                }
                slog.record(call_event)
            await self._maybe_record_usage(
                kind=kind,
                model=kwargs.get('model'),
                usage=last_usage,
                usage_user_id=usage_user_id,
                usage_source=usage_source,
            )

        provider_stream = self._provider.stream_response(request)
        try:
            async for event in provider_stream:
                if isinstance(event, AIToolCallReceived):
                    received_tool_calls.append(event.tool_call)
                elif isinstance(event, AIResponseEnd):
                    if first_finish_reason is None:
                        first_finish_reason = event.finish_reason
                    if event.usage is not None:
                        last_usage = event.usage
                    if final_tool_calls is None and event.message is not None and event.message.tool_calls:
                        final_tool_calls = event.message.tool_calls
                    if kwargs.get("stream") and not recorded_stream_usage:
                        acc = _STREAM_USAGE_ACCUMULATOR.get()
                        if acc is not None:
                            recorded_stream_usage = True
                            acc["rounds"] += 1
                            usage = event.usage
                            if usage is not None:
                                total = usage.total_tokens or 0
                                if (
                                    not total
                                    and usage.prompt_tokens is not None
                                    and usage.completion_tokens is not None
                                ):
                                    total = usage.prompt_tokens + usage.completion_tokens
                                if total:
                                    acc["tokens"].append(int(total))
                                if usage.prompt_tokens is not None and usage.completion_tokens is not None:
                                    acc["splits"].append({
                                        "prompt": int(usage.prompt_tokens),
                                        "completion": int(usage.completion_tokens),
                                    })
                    if kwargs.get("stream"):
                        await _finalize_telemetry()
                yield event
        except Exception as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            if trace is None:
                bg_user_id, bg_source = self._resolve_usage_attribution(
                    kind=kind, usage_user_id=usage_user_id, usage_source=usage_source,
                )
                logger.error(
                    "LLM request failed background=True kind=%s model=%s user_id=%s source=%s duration_ms=%d error_type=%s",
                    kind,
                    kwargs.get('model'),
                    bg_user_id,
                    bg_source,
                    duration_ms,
                    type(exc).__name__,
                )
            else:
                logger.error(
                    "LLM request failed request_id=%s kind=%s model=%s duration_ms=%d error_type=%s",
                    trace.turn_id,
                    kind,
                    kwargs.get('model'),
                    duration_ms,
                    type(exc).__name__,
                )
            if slog is not None and get_trace() is not None:
                slog.record({
                    'type': 'llm_error',
                    'kind': kind,
                    'model': kwargs.get('model'),
                    'error': str(exc),
                    'payload': kwargs,
                })
            raise
        finally:
            aclose = getattr(provider_stream, "aclose", None)
            if callable(aclose):
                result = aclose()
                if inspect.isawaitable(result):
                    await result
        await _finalize_telemetry()

    async def _timed_create_via_ai_provider(self, *, kind, usage_user_id=None, usage_source=None, **kwargs):
        from dataclasses import replace
        from ..ai_events import AIProviderError
        from ..ai_provider import collect_ai_response

        provider = self._provider
        provider_name = getattr(provider, "provider_name", type(provider).__name__)
        request = self._ai_provider_request_from_kwargs(kwargs)
        offered_tool_names = frozenset(
            spec.get("function", {}).get("name")
            for spec in (request.tools or ())
            if isinstance(spec, dict) and isinstance(spec.get("function"), dict)
            and spec["function"].get("name")
        )
        if request.tool_choice == "none":
            offered_tool_names = frozenset()
        elif isinstance(request.tool_choice, dict):
            forced_name = (request.tool_choice.get("function") or {}).get("name")
            offered_tool_names &= frozenset([forced_name]) if forced_name else frozenset()
        slog = getattr(self, 'session_logger', None)
        usage_kwargs: dict[str, Any] = {}
        if usage_user_id is not None:
            usage_kwargs["usage_user_id"] = usage_user_id
        if usage_source is not None:
            usage_kwargs["usage_source"] = usage_source
        if kwargs.get("stream"):
            from ..ai_events import AIResponseStart

            if "_timed_create" in self.__dict__:
                # Legacy test compatibility when helper._timed_create is monkeypatched.
                from ..ai_providers.openai_compatible import _streaming_events

                try:
                    raw_response = await self._timed_create(
                        kind=kind,
                        **usage_kwargs,
                        **kwargs,
                    )
                except Exception as exc:
                    if slog is not None and get_trace() is not None:
                        slog.record(event_to_log_dict(AIProviderError(
                            message=str(exc),
                            recoverable=False,
                            data={
                                "kind": kind,
                                "provider": provider_name,
                            },
                        )))
                    raise
                return _AIProviderStreamProxy(
                    _streaming_events(raw_response),
                    kind=kind,
                    provider=provider_name,
                    session_logger=slog,
                    offered_tool_names=offered_tool_names,
                )

            event_stream = self._timed_provider_stream(
                kind=kind,
                request=request,
                kwargs=kwargs,
                **usage_kwargs,
            )
            initial_events: list[Any] = []
            try:
                first_event = await event_stream.__anext__()
                if not isinstance(first_event, AIResponseStart):
                    initial_events.append(first_event)
            except StopAsyncIteration:
                pass
            except Exception as exc:
                if slog is not None and get_trace() is not None:
                    slog.record(event_to_log_dict(AIProviderError(
                        message=str(exc),
                        recoverable=False,
                        data={
                            "kind": kind,
                            "provider": provider_name,
                        },
                    )))
                raise
            return _AIProviderStreamProxy(
                event_stream,
                kind=kind,
                provider=provider_name,
                session_logger=slog,
                offered_tool_names=offered_tool_names,
                initial_events=initial_events,
            )
        try:
            provider_response = await collect_ai_response(
                self._timed_provider_stream(
                    kind=kind,
                    request=request,
                    kwargs=kwargs,
                    **usage_kwargs,
                )
            )
        except Exception as exc:
            if slog is not None and get_trace() is not None:
                slog.record(event_to_log_dict(AIProviderError(
                    message=str(exc),
                    recoverable=False,
                    data={
                        "kind": kind,
                        "provider": provider_name,
                    },
                )))
            raise
        non_recoverable_errors = []
        if slog is not None and get_trace() is not None:
            for error in provider_response.errors:
                slog.record(event_to_log_dict(error))
                if not error.recoverable:
                    non_recoverable_errors.append(error)
        else:
            non_recoverable_errors = [
                error for error in provider_response.errors if not error.recoverable
            ]
        if non_recoverable_errors:
            raise RuntimeError(non_recoverable_errors[0].message)
        if slog is not None and get_trace() is not None:
            slog.record({
                "type": "ai_provider_response",
                "kind": kind,
                "provider": provider_name,
                "text_chars": len(provider_response.text or ""),
                "tool_call_count": len(provider_response.tool_calls),
                "error_count": len(provider_response.errors),
                "finish_reason": provider_response.finish_reason,
            })
        return replace(provider_response, offered_tool_names=offered_tool_names)

    async def _create_chat_response_completion(self, *, kind, usage_user_id=None, usage_source=None, **kwargs):
        if kwargs.get("messages"):
            kwargs["messages"] = late_system_messages_as_user(kwargs["messages"])
        usage_kwargs: dict[str, Any] = {}
        if usage_user_id is not None:
            usage_kwargs["usage_user_id"] = usage_user_id
        if usage_source is not None:
            usage_kwargs["usage_source"] = usage_source
        stats = _TURN_STATS.get()
        budget = stats.get("goal_token_budget") if stats else None
        usage_context = _USAGE_CONTEXT.get()
        # субагент работает внутри вызова инструмента, но его расход входит в лимит цели
        from_plugin = usage_context and usage_context[1] == "plugin" and usage_source != "subagent"
        budgeted = budget is not None and kind in {"main", "empty_retry", "chat_completion", "auto_chat_mode", "summary"} and not from_plugin
        if budgeted:
            goal_usage = stats["goal_token_usage"]
            encoding = encoding_for_model_or_default(kwargs.get("model") or "")
            input_tokens = self.count_tokens(kwargs.get("messages") or [], kwargs.get("model"))
            if kwargs.get("tools"):
                input_tokens += len(encoding.encode(json.dumps(kwargs["tools"], ensure_ascii=False)))
            while (
                remaining := budget - goal_usage.get("used", 0) - goal_usage.get("reserved", 0) - input_tokens
            ) < 1:
                if not goal_usage.get("reserved"):
                    raise GoalTokenBudgetExceeded("Goal token budget exhausted")
                # не хватает только из-за резерва параллельных запросов: ждём, пока один из них закончится
                await goal_usage.setdefault("released", asyncio.Event()).wait()
            kwargs["max_tokens"] = min(kwargs.get("max_tokens") or remaining, remaining)
            # вход резервируется на время запроса, чтобы параллельные вызовы видели друг друга
            goal_usage["reserved"] = goal_usage.get("reserved", 0) + input_tokens
        try:
            response = await self._timed_create_via_ai_provider(
                kind=kind,
                **usage_kwargs,
                **kwargs,
            )
        finally:
            if budgeted:
                goal_usage["reserved"] -= input_tokens
                if released := goal_usage.pop("released", None):
                    released.set()
        if budgeted:
            _, _, total = _extract_usage_counts(getattr(response, "usage", None))
            if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
                output = getattr(response, "text", "") or ""
                calls = getattr(response, "tool_calls", None) or ()
                output += "".join(str(getattr(call, "name", "")) + str(getattr(call, "arguments", "")) for call in calls)
                total = input_tokens + len(encoding.encode(output))
            goal_usage["used"] = goal_usage.get("used", 0) + total
        return response
