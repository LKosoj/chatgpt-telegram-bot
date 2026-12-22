from __future__ import annotations

import json
from contextlib import nullcontext

import pytest

from bot.ai_events import (
    AIMessage,
    AIProviderError,
    AIResponseEnd,
    AITextDelta,
    AIThinkingDelta,
    AIToolCall,
    AIToolCallReceived,
    AIUsage,
)
from bot.ai_provider import ProviderRateLimitError
from bot.ai_providers.fake import FakeAIProvider
from bot.chat_response_utils import EMPTY_MODEL_RESPONSE_ERROR
from bot.chat_run import ChatRun
from bot.llm.runtime_context import _STREAM_USAGE_ACCUMULATOR
from bot.openai_helper import OpenAIHelper
from bot.session_logger import clear_trace, set_trace
from tests.test_openai_helper_tool_calls import (
    CaptureSessionLogger,
    DummyDB,
    DummyPluginManager,
    _make_helper,
)


def _make_helper_with_fake_provider(
    provider: FakeAIProvider,
    *,
    plugins: dict | None = None,
    config_overrides: dict | None = None,
) -> OpenAIHelper:
    pm = DummyPluginManager(plugins or {})
    base = _make_helper(pm)
    cfg = dict(base.config)
    cfg["enable_functions"] = True
    cfg["show_usage"] = False
    cfg["show_plugins_used"] = False
    if config_overrides:
        cfg.update(config_overrides)
    helper = OpenAIHelper(
        config=cfg,
        plugin_manager=pm,
        db=DummyDB(),
        provider=provider,
    )
    helper.session_logger = CaptureSessionLogger()
    return helper


@pytest.mark.asyncio
async def test_streaming_runs_through_chat_run_and_fake_ai_provider():
    provider = FakeAIProvider()
    assert not hasattr(provider, "create_response")
    provider.queue_events((
        AIThinkingDelta("internal thought"),
        AITextDelta("Hello "),
        AITextDelta("world!"),
        AIResponseEnd(
            message=AIMessage(role="assistant", content="Hello world!"),
            finish_reason="stop",
            usage=AIUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20),
        ),
    ))
    helper = _make_helper_with_fake_provider(provider)

    token = set_trace(101, "sess-1", "turn-1")
    try:
        chunks = [
            chunk
            async for chunk in helper.get_chat_response_stream(
                chat_id=101,
                query="Say hi",
                user_id=101,
            )
        ]
    finally:
        clear_trace(token)

    assert chunks == [
        ("Hello ", "not_finished"),
        ("Hello world!", "not_finished"),
        ("Hello world!", "20"),
    ]
    assert len(provider.requests) == 1
    assert provider.requests[0].stream is True
    assert helper.get_last_chat_usage_split(101) == (12, 8)
    provider.assert_no_pending_events()

    run_ends = [e for e in helper.session_logger.events if e.get("type") == "run_end"]
    assert run_ends == [{"type": "run_end", "reason": "completed"}]


@pytest.mark.asyncio
async def test_chat_run_stream_direct_call_accumulates_split_usage_across_tool_calls():
    provider = FakeAIProvider()
    # Round 1: model calls tool p.lookup
    provider.queue_events((
        AIToolCallReceived(AIToolCall(
            id="call_lookup_1",
            name="p.lookup",
            model_name="p.lookup",
            arguments=json.dumps({"q": "weather"}),
        )),
        AIResponseEnd(
            message=AIMessage(
                role="assistant",
                content=None,
                tool_calls=(AIToolCall(
                    id="call_lookup_1",
                    name="p.lookup",
                    model_name="p.lookup",
                    arguments=json.dumps({"q": "weather"}),
                ),),
            ),
            finish_reason="tool_calls",
            usage=AIUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        ),
    ))
    # Round 2: model streams final answer after tool result
    provider.queue_events((
        AITextDelta("It is "),
        AITextDelta("sunny."),
        AIResponseEnd(
            message=AIMessage(role="assistant", content="It is sunny."),
            finish_reason="stop",
            usage=AIUsage(prompt_tokens=35, completion_tokens=5, total_tokens=40),
        ),
    ))

    helper = _make_helper_with_fake_provider(
        provider,
        plugins={"p.lookup": json.dumps({"forecast": "sunny"})},
        config_overrides={"stream_include_usage": True},
    )

    chunks = [
        chunk
        async for chunk in ChatRun(helper).run_stream(
            chat_id=202,
            query="What is the weather?",
            user_id=202,
            request_id="req-202",
        )
    ]

    assert chunks == [
        ("It is ", "not_finished"),
        ("It is sunny.", "not_finished"),
        ("It is sunny.", "70"),
    ]
    assert helper.get_last_chat_usage_split(202) == (55, 15)
    assert len(provider.requests) == 2
    assert provider.requests[0].stream is True
    assert provider.requests[1].stream is True
    # Both initial and re-entry streaming requests pass stream_options when enabled.
    assert provider.requests[0].extra.get("stream_options") == {"include_usage": True}
    assert provider.requests[1].extra.get("stream_options") == {"include_usage": True}
    provider.assert_no_pending_events()


@pytest.mark.asyncio
async def test_streaming_usage_split_is_none_when_any_round_missing_usage_or_extra_tokens():
    # Case 1: Round 1 has no usage, Round 2 has usage -> split must be None (no partial split)
    provider = FakeAIProvider()
    provider.queue_events((
        AIToolCallReceived(AIToolCall(
            id="call_1",
            name="p.do",
            model_name="p.do",
            arguments="{}",
        )),
        AIResponseEnd(finish_reason="tool_calls", usage=None),
    ))
    provider.queue_events((
        AITextDelta("done"),
        AIResponseEnd(
            message=AIMessage(role="assistant", content="done"),
            finish_reason="stop",
            usage=AIUsage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
        ),
    ))
    helper = _make_helper_with_fake_provider(provider, plugins={"p.do": "ok"})

    chunks = [
        chunk
        async for chunk in helper.get_chat_response_stream(
            chat_id=303,
            query="run tool",
            user_id=303,
        )
    ]
    assert chunks[-1][0] == "done"
    assert helper.get_last_chat_usage_split(303) is None

    # Case 2: Single round with usage + extra_tokens -> split is None, total includes extra_tokens
    provider2 = FakeAIProvider()
    provider2.queue_events((
        AITextDelta("classified answer"),
        AIResponseEnd(
            message=AIMessage(role="assistant", content="classified answer"),
            finish_reason="stop",
            usage=AIUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
    ))
    helper2 = _make_helper_with_fake_provider(provider2)
    helper2._chat_request_extra_tokens[helper2._chat_state_key(304)] = 7

    chunks2 = [
        chunk
        async for chunk in ChatRun(helper2).run_stream(
            chat_id=304,
            query="hello",
            user_id=304,
        )
    ]
    assert chunks2[-1] == ("classified answer", "22")
    assert helper2.get_last_chat_usage_split(304) is None


@pytest.mark.asyncio
async def test_streaming_error_handling_connection_midstream_and_empty():
    # 1. Connection / open error from provider.stream_response
    class _FailingStartProvider(FakeAIProvider):
        async def stream_response(self, request):
            self.requests.append(request)
            raise ProviderRateLimitError("rate limited")
            yield  # pragma: no cover

    helper_fail = _make_helper_with_fake_provider(_FailingStartProvider())
    token = set_trace(401, "sess-fail", "turn-fail")
    try:
        with pytest.raises(Exception, match="rate limited"):
            async for _chunk in helper_fail.get_chat_response_stream(chat_id=401, query="hi", user_id=401):
                pytest.fail("ошибка модели не должна приходить текстом ответа")
    finally:
        clear_trace(token)
    assert [e for e in helper_fail.session_logger.events if e.get("type") == "run_end"] == [
        {"type": "run_end", "reason": "error"}
    ]

    # 2. Non-recoverable AIProviderError mid-stream after partial text
    provider_mid = FakeAIProvider()
    provider_mid.queue_events((
        AITextDelta("partial "),
        AIProviderError(message="upstream dropped", recoverable=False),
    ))
    helper_mid = _make_helper_with_fake_provider(provider_mid)
    token = set_trace(402, "sess-mid", "turn-mid")
    try:
        chunks_mid = [
            chunk
            async for chunk in helper_mid.get_chat_response_stream(chat_id=402, query="hi", user_id=402)
        ]
    finally:
        clear_trace(token)
    assert chunks_mid[0] == ("partial ", "not_finished")
    assert chunks_mid[-1][0] == "partial \n\nResponse interrupted. Please try again."
    assert chunks_mid[-1][1] != "not_finished"
    assert [e for e in helper_mid.session_logger.events if e.get("type") == "run_end"] == [
        {"type": "run_end", "reason": "error"}
    ]

    # 3. Empty streamed response
    provider_empty = FakeAIProvider()
    provider_empty.queue_events((
        AIResponseEnd(message=AIMessage(role="assistant", content=""), finish_reason="stop"),
    ))
    helper_empty = _make_helper_with_fake_provider(provider_empty)
    token = set_trace(403, "sess-empty", "turn-empty")
    try:
        with pytest.raises(ValueError, match=EMPTY_MODEL_RESPONSE_ERROR):
            async for _chunk in helper_empty.get_chat_response_stream(chat_id=403, query="hi", user_id=403):
                pytest.fail("пустой ответ не должен приходить текстом ошибки")
    finally:
        clear_trace(token)
    assert [e for e in helper_empty.session_logger.events if e.get("type") == "run_end"] == [
        {"type": "run_end", "reason": "error"}
    ]


@pytest.mark.asyncio
async def test_streaming_direct_result_records_usage_and_run_end():
    direct_payload = {"direct_result": {"kind": "file", "value": "/tmp/out.txt"}}
    provider = FakeAIProvider()
    provider.queue_events((
        AIToolCallReceived(AIToolCall(
            id="call_direct_1",
            name="p.send_file",
            model_name="p.send_file",
            arguments="{}",
        )),
        AIResponseEnd(
            finish_reason="tool_calls",
            usage=AIUsage(prompt_tokens=25, completion_tokens=15, total_tokens=40),
        ),
    ))
    helper = _make_helper_with_fake_provider(
        provider,
        plugins={"p.send_file": direct_payload},
    )

    token = set_trace(505, "sess-direct", "turn-direct")
    try:
        chunks = [
            chunk
            async for chunk in helper.get_chat_response_stream(chat_id=505, query="send file", user_id=505)
        ]
    finally:
        clear_trace(token)

    assert len(chunks) == 1
    assert chunks[0] == (direct_payload, "40")
    assert helper.get_last_chat_usage_split(505) == (25, 15)
    assert [e for e in helper.session_logger.events if e.get("type") == "run_end"] == [
        {"type": "run_end", "reason": "direct_result"}
    ]


@pytest.mark.asyncio
async def test_direct_result_resets_stream_usage_accumulator():
    direct_payload = {"direct_result": {"kind": "file", "value": "/tmp/direct.txt"}}
    provider = FakeAIProvider()
    provider.queue_events((
        AIToolCallReceived(AIToolCall(
            id="call_direct_reset",
            name="p.send_file",
            model_name="p.send_file",
            arguments="{}",
        )),
        AIResponseEnd(
            finish_reason="tool_calls",
            usage=AIUsage(prompt_tokens=14, completion_tokens=6, total_tokens=20),
        ),
    ))
    helper = _make_helper_with_fake_provider(
        provider,
        plugins={"p.send_file": direct_payload},
    )

    assert _STREAM_USAGE_ACCUMULATOR.get() is None
    chunks = [
        chunk
        async for chunk in helper.get_chat_response_stream(
            chat_id=506,
            query="send file",
            user_id=506,
        )
    ]

    assert chunks == [(direct_payload, "20")]
    assert _STREAM_USAGE_ACCUMULATOR.get() is None


@pytest.mark.asyncio
async def test_two_round_streaming_tool_calls_records_telemetry_and_usage_for_both_rounds():
    provider = FakeAIProvider()
    provider.queue_events((
        AIToolCallReceived(AIToolCall(
            id="call_r1",
            name="p.lookup",
            model_name="p.lookup",
            arguments=json.dumps({"q": "status"}),
        )),
        AIResponseEnd(
            message=AIMessage(
                role="assistant",
                content=None,
                tool_calls=(AIToolCall(
                    id="call_r1",
                    name="p.lookup",
                    model_name="p.lookup",
                    arguments=json.dumps({"q": "status"}),
                ),),
            ),
            finish_reason="tool_calls",
            usage=AIUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        ),
    ))
    provider.queue_events((
        AITextDelta("All "),
        AITextDelta("good."),
        AIResponseEnd(
            message=AIMessage(role="assistant", content="All good."),
            finish_reason="stop",
            usage=AIUsage(prompt_tokens=35, completion_tokens=5, total_tokens=40),
        ),
    ))

    helper = _make_helper_with_fake_provider(
        provider,
        plugins={"p.lookup": json.dumps({"status": "ok"})},
        config_overrides={"stream_include_usage": True},
    )
    recorded_usage = []

    async def _record_usage(user_id, total_tokens, **meta):
        recorded_usage.append((user_id, total_tokens, meta))

    helper._usage_recorder = _record_usage

    chunks = [
        chunk
        async for chunk in helper.get_chat_response_stream(
            chat_id=507,
            query="check status",
            user_id=507,
        )
    ]

    assert chunks[-1] == ("All good.", "70")
    llm_calls = [e for e in helper.session_logger.events if e.get("type") == "llm_call"]
    assert len(llm_calls) == 2
    assert llm_calls[0]["finish_reason"] == "tool_calls"
    assert llm_calls[0]["prompt_tokens"] == 20
    assert llm_calls[0]["completion_tokens"] == 10
    assert llm_calls[0]["total_tokens"] == 30
    assert llm_calls[0]["tool_calls_returned"] == 1
    assert llm_calls[1]["finish_reason"] == "stop"
    assert llm_calls[1]["prompt_tokens"] == 35
    assert llm_calls[1]["completion_tokens"] == 5
    assert llm_calls[1]["total_tokens"] == 40

    assert len(recorded_usage) == 2
    assert (recorded_usage[0][0], recorded_usage[0][1]) == (507, 30)
    assert recorded_usage[0][2]["prompt_tokens"] == 20
    assert recorded_usage[0][2]["completion_tokens"] == 10
    assert (recorded_usage[1][0], recorded_usage[1][1]) == (507, 40)
    assert recorded_usage[1][2]["prompt_tokens"] == 35
    assert recorded_usage[1][2]["completion_tokens"] == 5


@pytest.mark.asyncio
async def test_mid_stream_error_resets_chat_request_usage_split():
    provider = FakeAIProvider()
    provider.queue_events((
        AITextDelta("partial "),
        AIProviderError(message="upstream dropped", recoverable=False),
    ))
    helper = _make_helper_with_fake_provider(provider)
    state_key = helper._chat_state_key(508)
    helper._chat_request_usage_split[state_key] = (99, 11)

    chunks = [
        chunk
        async for chunk in helper.get_chat_response_stream(
            chat_id=508,
            query="hi",
            user_id=508,
        )
    ]

    assert chunks[0] == ("partial ", "not_finished")
    assert chunks[-1][0] == "partial \n\nResponse interrupted. Please try again."
    assert chunks[-1][1] != "not_finished"
    assert helper._chat_request_usage_split[state_key] is None
    assert helper.get_last_chat_usage_split(508) is None

@pytest.mark.asyncio
@pytest.mark.parametrize('partial', ['', 'unfinished'])
async def test_interrupted_stream_reports_error_without_saving_partial_answer(partial):
    provider = FakeAIProvider()
    events = ([AITextDelta(partial)] if partial else []) + [AIProviderError(message='dropped', recoverable=False)]
    provider.queue_events(tuple(events))
    helper = _make_helper_with_fake_provider(provider)
    chunks = []
    with nullcontext() if partial else pytest.raises(Exception):
        async for item in helper.get_chat_response_stream(chat_id=910, query='question', user_id=910):
            chunks.append(item)
    if partial:
        assert chunks[-1][0].endswith('Response interrupted. Please try again.')
        assert int(chunks[-1][1]) >= 0
    else:
        assert chunks == []
    history = helper.history_snapshot(910) or []
    assert not any(m.get('role') == 'assistant' and partial in (m.get('content') or '') for m in history)
    assert helper.get_last_chat_usage_split(910) is None

@pytest.mark.asyncio
async def test_next_streamed_turn_accepts_special_token_in_history():
    provider = FakeAIProvider()
    for answer in ('first', 'second'):
        provider.queue_events((AITextDelta(answer), AIResponseEnd(
            message=AIMessage(role='assistant', content=answer), finish_reason='stop',
        )))
    helper = _make_helper_with_fake_provider(provider)
    first = [item async for item in helper.get_chat_response_stream(chat_id=911, query='hello <|endoftext|>', user_id=911)]
    second = [item async for item in helper.get_chat_response_stream(chat_id=911, query='next', user_id=911)]
    assert first[-1][0] == 'first'
    assert second[-1][0] == 'second'
