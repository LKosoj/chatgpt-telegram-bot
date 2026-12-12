import pytest

from tests.test_openai_helper_tool_calls import (
    DummyClient, DummyPluginManager, FakeClosableAsyncStream, FakeStreamItem,
    FakeStreamToolCallDelta, _fake_stream, _make_helper,
)
from tests.test_stream_usage import FakeUsageChunk


@pytest.mark.parametrize('prefix', [None, 'thinking '])
async def test_stream_text_then_tool_runs_once_and_keeps_incremental_output(prefix):
    pm = DummyPluginManager({'p.do': 'tool ok'}, specs=[{'type': 'function', 'function': {'name': 'p.do'}}])
    source = FakeClosableAsyncStream([
        FakeStreamItem(content=prefix),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name='p.do', arguments='{"x"')]),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, arguments=': 1}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    helper = _make_helper(pm, client=DummyClient([source, _fake_stream(['done'])]))
    stream = helper.get_chat_response_stream(1, 'hello', user_id=1)
    if prefix:
        assert await anext(stream) == (prefix, 'not_finished')
        assert pm.calls == []
    output = [item async for item in stream]
    assert output[-1][0] == (prefix or '') + 'done'
    assert len(pm.calls) == 1
    assert source.closed
    assert helper._chat_request_usage_split[helper._chat_state_key(1)] is None


async def test_usage_only_chunk_survives_service_prefix_with_tools_enabled():
    helper = _make_helper(DummyPluginManager({}), client=DummyClient([
        FakeClosableAsyncStream([FakeStreamItem(), FakeStreamItem(content='hello'), FakeUsageChunk(40, 7)])
    ]))
    helper.config['stream_include_usage'] = True
    output = [item async for item in helper.get_chat_response_stream(1, 'hello', user_id=1)]
    assert output[-1] == ('hello', '47')
    assert helper._chat_request_usage_split[helper._chat_state_key(1)] == (40, 7)


async def test_late_direct_result_reaches_chat_consumer():
    result = {'direct_result': {'kind': 'text', 'format': 'markdown', 'value': 'ok'}}
    pm = DummyPluginManager({'p.do': result}, specs=[{'type': 'function', 'function': {'name': 'p.do'}}])
    source = FakeClosableAsyncStream([
        FakeStreamItem(content='working '),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name='p.do', arguments='{}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    helper = _make_helper(pm, client=DummyClient([source]))
    lock = await helper._chat_lock(1)
    stream = helper.get_chat_response_stream(1, 'hello', user_id=1)
    assert await anext(stream) == ('working ', 'not_finished')
    assert (await anext(stream))[0] == result
    assert not lock.locked()
    assert len(pm.calls) == 1
    await stream.aclose()


async def test_retry_buffer_still_dispatches_late_tool_call():
    pm = DummyPluginManager({'p.do': 'ok'}, specs=[{'type': 'function', 'function': {'name': 'p.do'}}])
    source = FakeClosableAsyncStream([
        FakeStreamItem(content='thinking '),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name='p.do', arguments='{}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    helper = _make_helper(pm, client=DummyClient([_fake_stream(['done'])]))
    response, _ = await helper._handle_function_call(1, source, stream=True, user_id=1, retry_plain_text_tool_intent=True)
    from bot.ai_providers.openai_compatible import stream_chunk_text_delta
    text = ''.join([stream_chunk_text_delta(item) async for item in response])
    assert text == 'thinking done'
    assert len(pm.calls) == 1


async def test_text_and_tool_in_same_chunk_are_both_processed():
    pm = DummyPluginManager({'p.do': 'ok'}, specs=[{'type': 'function', 'function': {'name': 'p.do'}}])
    source = FakeClosableAsyncStream([
        FakeStreamItem(content='thinking ', tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name='p.do', arguments='{}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    helper = _make_helper(pm, client=DummyClient([source, _fake_stream(['done'])]))
    output = [item async for item in helper.get_chat_response_stream(1, 'hello', user_id=1)]
    assert output[0] == ('thinking ', 'not_finished')
    assert output[-1][0] == 'thinking done'
    assert len(pm.calls) == 1


async def test_stopping_mixed_stream_closes_provider_stream():
    source = FakeClosableAsyncStream([FakeStreamItem(content='partial'), FakeStreamItem(content='later')])
    helper = _make_helper(DummyPluginManager({}))
    response, _ = await helper._handle_function_call(1, source, stream=True, user_id=1)
    iterator = response.__aiter__()
    assert (await anext(iterator)).choices[0].delta.content == 'partial'
    await response.aclose()
    assert source.closed


async def test_agent_delivery_waits_for_late_tool_and_keeps_prelude_internal():
    tool = 'agent_tools.deliver_to_user'
    result = {'direct_result': {'kind': 'final', 'format': 'mixed', 'text': 'finished'}}
    pm = DummyPluginManager({tool: result})
    source = FakeClosableAsyncStream([
        FakeStreamItem(content='internal prelude'),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name=tool, arguments='{}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    client = DummyClient([source])
    helper = _make_helper(pm, client=client)
    helper.conversations[1] = [{"role": "system", "mode_key": "skills_agent", "content": "agent mode"}]

    output = [item async for item in helper.get_chat_response_stream(1, 'hello', user_id=1)]

    assert len(output) == 1
    assert output[0][0] == result
    assert client.calls == 1
    assert [name for name, _ in pm.calls] == [tool]


async def test_stopping_mixed_stream_closes_the_reply_after_the_tool():
    pm = DummyPluginManager({'p.do': 'ok'})
    source = FakeClosableAsyncStream([
        FakeStreamItem(content='working '),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id='call-1', name='p.do', arguments='{}')]),
        FakeStreamItem(finish_reason='tool_calls'),
    ])
    continuation = FakeClosableAsyncStream([FakeStreamItem(content='almost '), FakeStreamItem(content='done')])
    helper = _make_helper(pm, client=DummyClient([source, continuation]))
    stream = helper.get_chat_response_stream(1, 'hello', user_id=1)

    assert await anext(stream) == ('working ', 'not_finished')
    assert await anext(stream) == ('working almost ', 'not_finished')
    await stream.aclose()

    assert source.closed
    assert continuation.closed


# ---------------------------------------------------------------------------
# Streaming <think> stripping & AIRunEnd telemetry
# ---------------------------------------------------------------------------


class _RecordingSessionLogger:
    def __init__(self):
        self.events = []

    def record(self, event):
        self.events.append(event)

    def schedule_flush_summary(self, user_id, session_id):
        return None


def _run_end_reasons(slog):
    return [e["reason"] for e in slog.events if isinstance(e, dict) and e.get("type") == "run_end"]


async def test_stream_strips_think_tags_and_emits_completed_run_end():
    from bot.session_logger import clear_trace, set_trace

    source = FakeClosableAsyncStream([
        FakeStreamItem(content="<thi"),
        FakeStreamItem(content="nk>secret reasoning</th"),
        FakeStreamItem(content="ink>hello "),
        FakeStreamItem(content="world"),
    ])
    helper = _make_helper(DummyPluginManager({}), client=DummyClient([source]))
    helper.config["enable_functions"] = False
    slog = _RecordingSessionLogger()
    helper.session_logger = slog

    token = set_trace(1, "s-stream-think", "t-stream-think")
    try:
        output = [item async for item in helper.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token)

    assert all("secret" not in text for text, _ in output)
    assert output[-1][0] == "hello world"
    assert _run_end_reasons(slog) == ["completed"]


async def test_stream_think_only_response_yields_error_and_emits_single_error_run_end():
    from bot.chat_response_utils import EMPTY_MODEL_RESPONSE_ERROR
    from bot.session_logger import clear_trace, set_trace

    source = FakeClosableAsyncStream([
        FakeStreamItem(content="<think>only hidden reasoning</think>"),
    ])
    helper = _make_helper(DummyPluginManager({}), client=DummyClient([source]))
    helper.config["enable_functions"] = False
    slog = _RecordingSessionLogger()
    helper.session_logger = slog

    token = set_trace(1, "s-stream-think-only", "t-stream-think-only")
    try:
        output = [item async for item in helper.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token)

    assert len(output) == 1
    assert EMPTY_MODEL_RESPONSE_ERROR in output[0][0]
    assert output[0][1] == "0"
    assert _run_end_reasons(slog) == ["error"]


async def test_stream_direct_result_emits_direct_result_run_end():
    from bot.session_logger import clear_trace, set_trace

    result = {"direct_result": {"kind": "text", "format": "markdown", "value": "ok"}}
    pm = DummyPluginManager({"p.do": result}, specs=[{"type": "function", "function": {"name": "p.do"}}])
    source = FakeClosableAsyncStream([
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id="call-1", name="p.do", arguments="{}")]),
        FakeStreamItem(finish_reason="tool_calls"),
    ])
    helper = _make_helper(pm, client=DummyClient([source]))
    slog = _RecordingSessionLogger()
    helper.session_logger = slog

    token = set_trace(1, "s-stream-direct", "t-stream-direct")
    try:
        output = [item async for item in helper.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token)

    assert output[-1][0] == result
    assert _run_end_reasons(slog) == ["direct_result"]


async def test_interpret_images_emits_run_end_for_completed_direct_and_error(monkeypatch):
    from types import SimpleNamespace
    import bot.openai_helper as oh_mod
    from bot.session_logger import clear_trace, set_trace

    monkeypatch.setattr(
        oh_mod,
        "encode_image",
        lambda f: "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    )

    # 1) completed
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="a cat", tool_calls=None), finish_reason="stop")],
        usage=SimpleNamespace(total_tokens=12, prompt_tokens=8, completion_tokens=4),
    )
    helper = _make_helper(DummyPluginManager({}), client=DummyClient([resp]))
    helper.config["enable_functions"] = False
    slog = _RecordingSessionLogger()
    helper.session_logger = slog
    token = set_trace(1, "s-vision-ok", "t-vision-ok")
    try:
        text, tokens = await helper.interpret_images(1, [b"img"], prompt="describe", user_id=1)
    finally:
        clear_trace(token)
    assert text == "a cat"
    assert tokens == 12
    assert _run_end_reasons(slog) == ["completed"]

    # 2) direct_result
    direct = {"direct_result": {"kind": "text", "value": "done"}}
    helper2 = _make_helper(DummyPluginManager({}), client=DummyClient([resp]))
    helper2.config["enable_functions"] = True
    async def _fake_hfc(*args, **kwargs):
        return direct, ("p.do",)
    helper2._handle_function_call = _fake_hfc
    slog2 = _RecordingSessionLogger()
    helper2.session_logger = slog2
    token2 = set_trace(1, "s-vision-direct", "t-vision-direct")
    try:
        out, _ = await helper2.interpret_images(1, [b"img"], prompt="describe", user_id=1)
    finally:
        clear_trace(token2)
    assert out == direct
    assert _run_end_reasons(slog2) == ["direct_result"]

    # 3) error (empty fileobjs)
    helper3 = _make_helper(DummyPluginManager({}), client=DummyClient([]))
    slog3 = _RecordingSessionLogger()
    helper3.session_logger = slog3
    token3 = set_trace(1, "s-vision-err", "t-vision-err")
    try:
        with pytest.raises(ValueError, match="No images provided"):
            await helper3.interpret_images(1, [], prompt="describe", user_id=1)
    finally:
        clear_trace(token3)
    assert _run_end_reasons(slog3) == ["error"]


async def test_interpret_image_stream_strips_think_and_emits_run_end(monkeypatch):
    import bot.openai_helper as oh_mod
    from bot.chat_response_utils import EMPTY_MODEL_RESPONSE_ERROR
    from bot.session_logger import clear_trace, set_trace

    monkeypatch.setattr(
        oh_mod,
        "encode_image",
        lambda f: "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
    )

    # 1) completed with <think> stripped
    stream_ok = FakeClosableAsyncStream([
        FakeStreamItem(content="<think>checking"),
        FakeStreamItem(content=" pixels</think>a dog"),
    ])
    helper = _make_helper(DummyPluginManager({}), client=DummyClient([stream_ok]))
    helper.config["enable_functions"] = False
    slog = _RecordingSessionLogger()
    helper.session_logger = slog
    token = set_trace(1, "s-vstream-ok", "t-vstream-ok")
    try:
        chunks = [item async for item in helper.interpret_image_stream(1, b"img", prompt="describe", user_id=1)]
    finally:
        clear_trace(token)
    assert all("checking" not in text for text, _ in chunks)
    assert chunks[-1][0] == "a dog"
    assert _run_end_reasons(slog) == ["completed"]

    # 2) think-only raises EMPTY_MODEL_RESPONSE_ERROR and emits single error run_end
    stream_think_only = FakeClosableAsyncStream([
        FakeStreamItem(content="<think>nothing visible</think>"),
    ])
    helper2 = _make_helper(DummyPluginManager({}), client=DummyClient([stream_think_only]))
    helper2.config["enable_functions"] = False
    slog2 = _RecordingSessionLogger()
    helper2.session_logger = slog2
    token2 = set_trace(1, "s-vstream-empty", "t-vstream-empty")
    try:
        with pytest.raises(ValueError, match=EMPTY_MODEL_RESPONSE_ERROR):
            _ = [item async for item in helper2.interpret_image_stream(1, b"img", prompt="describe", user_id=1)]
    finally:
        clear_trace(token2)
    assert _run_end_reasons(slog2) == ["error"]

    # 3) direct_result
    direct = {"direct_result": {"kind": "text", "value": "vision direct"}}
    helper3 = _make_helper(DummyPluginManager({}), client=DummyClient([FakeClosableAsyncStream([])]))
    helper3.config["enable_functions"] = True
    async def _fake_hfc(*args, **kwargs):
        return direct, ("p.do",)
    helper3._handle_function_call = _fake_hfc
    slog3 = _RecordingSessionLogger()
    helper3.session_logger = slog3
    token3 = set_trace(1, "s-vstream-direct", "t-vstream-direct")
    try:
        chunks3 = [item async for item in helper3.interpret_image_stream(1, b"img", prompt="describe", user_id=1)]
    finally:
        clear_trace(token3)
    assert chunks3[-1][0] == direct
    assert _run_end_reasons(slog3) == ["direct_result"]


async def test_stream_mid_stream_exception_flushes_pending_and_drops_unclosed_think():
    from bot.session_logger import clear_trace, set_trace

    class _FailingStream:
        def __init__(self, items):
            self._items = list(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._items:
                return self._items.pop(0)
            raise RuntimeError("mid-stream boom")

        async def aclose(self):
            return None

    # 1) Unclosed <think> is dropped on mid-stream error; partial visible prefix preserved; single run_end="error"
    helper1 = _make_helper(
        DummyPluginManager({}),
        client=DummyClient([_FailingStream([FakeStreamItem(content="ok "), FakeStreamItem(content="<think>secret")])]),
    )
    helper1.config["enable_functions"] = False
    slog1 = _RecordingSessionLogger()
    helper1.session_logger = slog1
    token1 = set_trace(1, "s-mid-err-1", "t-mid-err-1")
    try:
        out1 = [item async for item in helper1.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token1)
    assert out1[-1][0] == "ok \n\nResponse interrupted. Please try again."
    assert "secret" not in out1[-1][0]
    assert _run_end_reasons(slog1) == ["error"]

    # 2) Pending benign "1 <" is flushed on mid-stream error; single run_end="error"
    helper2 = _make_helper(
        DummyPluginManager({}),
        client=DummyClient([_FailingStream([FakeStreamItem(content="1 <")])]),
    )
    helper2.config["enable_functions"] = False
    slog2 = _RecordingSessionLogger()
    helper2.session_logger = slog2
    token2 = set_trace(1, "s-mid-err-2", "t-mid-err-2")
    try:
        out2 = [item async for item in helper2.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token2)
    assert out2[-1][0] == "1 <\n\nResponse interrupted. Please try again."
    assert _run_end_reasons(slog2) == ["error"]


async def test_stream_aclose_raising_after_direct_result_does_not_double_emit_run_end():
    from bot.session_logger import clear_trace, set_trace

    direct = {"direct_result": {"kind": "text", "value": "done"}}

    class _DirectThenBadCloseStream:
        def __init__(self):
            self._yielded = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._yielded:
                self._yielded = True
                return direct
            raise StopAsyncIteration

        async def aclose(self):
            raise RuntimeError("aclose failed")

    helper = _make_helper(DummyPluginManager({}), client=DummyClient([_DirectThenBadCloseStream()]))
    helper.config["enable_functions"] = False
    slog = _RecordingSessionLogger()
    helper.session_logger = slog
    token = set_trace(1, "s-aclose-err", "t-aclose-err")
    try:
        out = [item async for item in helper.get_chat_response_stream(1, "hi", user_id=1)]
    finally:
        clear_trace(token)

    assert out[0][0] == direct
    assert _run_end_reasons(slog) == ["direct_result"]

@pytest.mark.parametrize('partial', ['', 'visible'])
async def test_vision_stream_interruption_reports_notice(monkeypatch, partial):
    import bot.openai_helper as oh_mod
    from bot.i18n import localized_text

    monkeypatch.setattr(oh_mod, 'encode_image', lambda _: 'data:image/png;base64,AA==')
    helper = _make_helper(DummyPluginManager({}))
    helper.config['enable_functions'] = False

    async def broken():
        if partial:
            yield FakeStreamItem(content=partial)
        raise RuntimeError('connection lost')

    async def response(*args, **kwargs):
        return broken()

    monkeypatch.setattr(helper, '_OpenAIHelper__common_get_chat_response_vision', response)
    chunks = [item async for item in helper.interpret_image_stream(1, b'img', prompt='describe', user_id=1)]
    assert chunks[-1][0] == (partial + '\n\n' if partial else '') + localized_text('stream_interrupted', helper.config.get('bot_language', 'en'))
    assert chunks[-1][1] != 'not_finished'
