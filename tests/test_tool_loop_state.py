from dataclasses import replace
import inspect
from types import SimpleNamespace

import pytest

from bot import openai_tool_handler
from bot.openai_tool_handler import (
    DELIVERY_TOOL_NAME,
    ToolLoopState,
    _coerce_loop_state,
    _retry_missing_delivery_tool,
    _retry_plain_text_tool_intent,
    handle_function_call,
)
from bot.request_context import RequestContext
from bot.tool_router import ENABLE_DOMAIN_TOOL_NAME, ToolRoutingState


def _fake_response(content=None, tool_calls=None, total_tokens=15, prompt_tokens=10, completion_tokens=5):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
        usage=SimpleNamespace(
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def _fake_tool_call(name, arguments="{}", call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _DummyPluginManager:
    def __init__(self, specs=None, responses=None):
        self._specs = list(specs or [])
        self._responses = dict(responses or {})

    def filter_allowed_plugins(self, allowed):
        return list(allowed)

    def get_functions_specs(self, _helper, _model, _allowed):
        return list(self._specs)

    def is_function_allowed(self, _tool_name, _allowed):
        return True

    def get_plugin(self, _name):
        return None

    async def call_function(self, tool_name, _helper, _arguments, **_kwargs):
        return self._responses.get(tool_name, '{"ok": true}')


class _DummyDB:
    async def list_user_sessions_async(self, _owner, is_active=1):
        return [{"session_id": "sess-default", "is_active": 1, "max_tokens_percent": 80}]

    async def get_conversation_context_async(self, _chat_id, session_id=None):
        return (None, None, None, 80, session_id or "sess-default")


class _DummyHelper:
    def __init__(self, responses=None, specs=None, plugin_responses=None):
        self.config = {
            "functions_max_consecutive_calls": 3,
            "model": "gpt-4o",
            "max_tokens": 1000,
        }
        self.db = _DummyDB()
        self.plugin_manager = _DummyPluginManager(specs=specs, responses=plugin_responses)
        self.conversations = {1: [{"role": "system", "content": "sys"}]}
        self._responses = list(responses or [])
        self.completion_calls = []

    def get_max_tokens(self, _model, _max_tokens_percent, _chat_id=None):
        return 1000

    def get_conversation(self, chat_id):
        return self.conversations.setdefault(chat_id, [])

    async def _apply_before_chat_request_mutators(self, *, chat_id, **_kwargs):
        return list(self.get_conversation(chat_id))

    async def chat_completion(self, **kwargs):
        self.completion_calls.append(kwargs)
        return self._responses.pop(0)

    def _add_function_call_to_history(self, *, chat_id, function_name, content, tool_call_id=None, model_to_use=None):
        self.get_conversation(chat_id).append({
            "role": "tool",
            "name": function_name,
            "content": content,
            "tool_call_id": tool_call_id,
        })


def test_tool_loop_state_defaults_and_container_isolation():
    s1 = ToolLoopState(chat_id=10)
    s2 = ToolLoopState(chat_id=20)

    assert s1.stream is False
    assert s1.times == 0
    assert s1.tools_used == ()
    assert s1.artifact_manifest == []
    assert s1.suppressed_reentry_tools == set()
    assert s1.failure_escalation_state == {"seen": set(), "escalated": set()}

    s1.artifact_manifest.append({"path": "/tmp/a"})
    s1.suppressed_reentry_tools.add("demo.tool")
    s1.failure_escalation_state["seen"].add(("demo.tool", "{}", "err"))

    assert s2.artifact_manifest == []
    assert s2.suppressed_reentry_tools == set()
    assert s2.failure_escalation_state == {"seen": set(), "escalated": set()}


def test_tool_loop_state_normalization_and_request_context_override():
    ctx = RequestContext(chat_id=-100, user_id=777, session_id="sess-1")
    state = ToolLoopState(
        chat_id=1,
        user_id=2,
        request_context=ctx,
        tools_used=["demo.a", "demo.b"],
        artifact_manifest=({"path": "/tmp/x"},),
        suppressed_reentry_tools=["demo.a"],
        failure_escalation_state=None,
    )

    assert state.chat_id == -100
    assert state.user_id == 777
    assert state.tools_used == ("demo.a", "demo.b")
    assert state.artifact_manifest == [{"path": "/tmp/x"}]
    assert state.suppressed_reentry_tools == {"demo.a"}
    assert state.failure_escalation_state == {"seen": set(), "escalated": set()}


def test_tool_loop_state_preserves_shared_identities_across_replace():
    token_acc = []
    usage_acc = []
    routing = object()
    escalation = {"seen": set(), "escalated": set()}

    state = ToolLoopState(
        chat_id=1,
        token_accumulator=token_acc,
        usage_accumulator=usage_acc,
        tool_routing=routing,
        failure_escalation_state=escalation,
    )
    next_state = replace(state, times=state.times + 1, model_to_use="gpt-4o")

    assert next_state.times == 1
    assert next_state.model_to_use == "gpt-4o"
    assert next_state.token_accumulator is token_acc
    assert next_state.usage_accumulator is usage_acc
    assert next_state.tool_routing is routing
    assert next_state.failure_escalation_state is escalation


def test_coerce_loop_state_validation():
    existing = ToolLoopState(chat_id=5)
    assert _coerce_loop_state(existing, {}) is existing

    with pytest.raises(TypeError, match="Cannot pass both state and legacy keyword arguments"):
        _coerce_loop_state(existing, {"chat_id": 5})

    built = _coerce_loop_state(None, {"chat_id": 9, "times": 2})
    assert built.chat_id == 9
    assert built.times == 2

    with pytest.raises(TypeError):
        _coerce_loop_state(None, {"chat_id": 9, "not_a_real_field": 1})


@pytest.mark.asyncio
async def test_handle_function_call_accepts_direct_tool_loop_state():
    token_acc = []
    usage_acc = []
    escalation = {"seen": set(), "escalated": set()}
    helper = _DummyHelper(
        responses=[_fake_response(content="final answer", total_tokens=20, prompt_tokens=12, completion_tokens=8)],
        specs=[{"type": "function", "function": {"name": "demo.echo"}}],
        plugin_responses={"demo.echo": '{"result": "ok"}'},
    )
    state = ToolLoopState(
        chat_id=1,
        user_id=1,
        allowed_plugins=["All"],
        model_to_use="gpt-4o",
        token_accumulator=token_acc,
        usage_accumulator=usage_acc,
        failure_escalation_state=escalation,
    )
    initial = _fake_response(tool_calls=[_fake_tool_call("demo.echo")], total_tokens=15, prompt_tokens=10, completion_tokens=5)

    out, tools_used = await handle_function_call(helper, 1, initial, state=state)

    assert out.choices[0].message.content == "final answer"
    assert tools_used == ("demo.echo",)
    assert token_acc == [15, 20]
    assert usage_acc == [
        {"prompt": 10, "completion": 5},
        {"prompt": 12, "completion": 8},
    ]
    assert len(helper.completion_calls) == 1


@pytest.mark.asyncio
async def test_retry_missing_delivery_tool_accepts_direct_tool_loop_state():
    specs = [{"type": "function", "function": {"name": openai_tool_handler.DELIVERY_TOOL_NAME}}]
    helper = _DummyHelper(
        responses=[_fake_response(content="still plain")],
        specs=specs,
    )
    state = ToolLoopState(
        chat_id=1,
        user_id=1,
        allowed_plugins=["All"],
        model_to_use="gpt-4o",
        delivery_repair_attempts=openai_tool_handler.DELIVERY_REPAIR_MAX_ATTEMPTS - 1,
    )

    out, tools_used = await _retry_missing_delivery_tool(
        helper,
        state,
        plain_text="plain narrative",
    )

    assert len(helper.completion_calls) == 1
    assert "plain narrative" in helper.completion_calls[0]["messages"][-1]["content"]
    assert tools_used == ()
    assert out is not None


@pytest.mark.asyncio
async def test_retry_plain_text_tool_intent_accepts_direct_tool_loop_state():
    helper = _DummyHelper(
        responses=[_fake_response(content="done")],
        specs=[{"type": "function", "function": {"name": "demo.echo"}}],
    )
    state = ToolLoopState(
        chat_id=1,
        user_id=1,
        allowed_plugins=["All"],
        model_to_use="gpt-4o",
    )

    out, tools_used = await _retry_plain_text_tool_intent(
        helper,
        state,
        plain_text="I will call demo.echo now",
    )

    assert out.choices[0].message.content == "done"
    assert tools_used == ()
    assert len(helper.completion_calls) == 1
    assert "Undelivered assistant text: I will call demo.echo now" in helper.completion_calls[0]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_flat_tool_loop_constant_stack_depth_across_many_rounds():
    rounds = 16
    stack_observations = []

    class _StackInspectingHelper(_DummyHelper):
        async def chat_completion(self, **kwargs):
            frames = [frame.function for frame in inspect.stack()]
            stack_observations.append((
                frames.count("_run_tool_loop"),
                frames.count("handle_function_call"),
            ))
            return await super().chat_completion(**kwargs)

    followup_responses = [
        _fake_response(
            tool_calls=[_fake_tool_call("demo.echo", call_id=f"call_{idx}")],
            total_tokens=10,
            prompt_tokens=6,
            completion_tokens=4,
        )
        for idx in range(1, rounds)
    ]
    followup_responses.append(
        _fake_response(content="all done", total_tokens=12, prompt_tokens=7, completion_tokens=5)
    )

    helper = _StackInspectingHelper(
        responses=followup_responses,
        specs=[{"type": "function", "function": {"name": "demo.echo"}}],
    )
    helper.config["functions_max_consecutive_calls"] = 20

    initial = _fake_response(
        tool_calls=[_fake_tool_call("demo.echo", call_id="call_0")],
        total_tokens=10,
        prompt_tokens=6,
        completion_tokens=4,
    )
    out, tools_used = await handle_function_call(
        helper,
        1,
        initial,
        allowed_plugins=["All"],
        user_id=1,
        model_to_use="gpt-4o",
    )

    assert out.choices[0].message.content == "all done"
    assert tools_used == ("demo.echo",)
    assert len(helper.completion_calls) == rounds
    assert len(stack_observations) == rounds
    assert all(obs == (1, 1) for obs in stack_observations)


@pytest.mark.asyncio
async def test_streaming_reprocess_stream_preserves_times_and_hides_prelude():
    from tests.test_openai_helper_tool_calls import (
        FakeClosableAsyncStream,
        FakeStreamItem,
        FakeStreamToolCallDelta,
    )

    delivery_result = {"direct_result": {"kind": "final", "format": "mixed", "text": "delivered"}}
    stack_observations = []

    class _StackInspectingHelper(_DummyHelper):
        async def chat_completion(self, **kwargs):
            frames = [frame.function for frame in inspect.stack()]
            stack_observations.append((
                frames.count("_run_tool_loop"),
                frames.count("handle_function_call"),
            ))
            return await super().chat_completion(**kwargs)

    specs = [
        {"type": "function", "function": {"name": "demo.echo"}},
        {"type": "function", "function": {"name": DELIVERY_TOOL_NAME}},
    ]
    reentry_stream = FakeClosableAsyncStream([
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id="call_2", name=DELIVERY_TOOL_NAME, arguments="{}")]),
        FakeStreamItem(finish_reason="tool_calls"),
    ])
    helper = _StackInspectingHelper(
        responses=[reentry_stream],
        specs=specs,
        plugin_responses={
            "demo.echo": '{"ok": true}',
            DELIVERY_TOOL_NAME: delivery_result,
        },
    )
    # With max_consecutive_calls=1, if reprocess_stream wrongly incremented state.times
    # to 1 before executing demo.echo, the re-entry would see times >= 1 and drop demo.echo
    # in favor of delivery-only narrowing. Keeping times=0 preserves full tools on re-entry.
    helper.config["functions_max_consecutive_calls"] = 1
    helper.conversations[1] = [{"role": "system", "mode_key": "skills_agent", "content": "agent mode"}]

    initial_stream = FakeClosableAsyncStream([
        FakeStreamItem(content="internal prelude that must not leak"),
        FakeStreamItem(tool_calls=[FakeStreamToolCallDelta(0, id="call_1", name="demo.echo", arguments="{}")]),
        FakeStreamItem(finish_reason="tool_calls"),
    ])

    out, tools_used = await handle_function_call(
        helper,
        1,
        initial_stream,
        stream=True,
        allowed_plugins=["All"],
        user_id=1,
        model_to_use="gpt-4o",
    )

    assert out == delivery_result
    assert tools_used == ("demo.echo", DELIVERY_TOOL_NAME)
    assert len(helper.completion_calls) == 1
    offered_on_reentry = [spec["function"]["name"] for spec in helper.completion_calls[0]["tools"]]
    assert "demo.echo" in offered_on_reentry
    assert DELIVERY_TOOL_NAME in offered_on_reentry
    assert stack_observations == [(1, 1)]


@pytest.mark.asyncio
async def test_flat_loop_multi_round_repair_and_tool_execution_preserves_accumulators_and_routing():
    token_acc = []
    usage_acc = []
    routing = ToolRoutingState(
        routed=True,
        active_plugins=["agent_tools"],
        full_allowed_plugins=["agent_tools", "weather"],
        remaining_domains={"lifestyle": ["weather"]},
    )
    delivery_result = {"direct_result": {"kind": "final", "format": "mixed", "text": "sunny 22C"}}

    class _RoutingAwarePluginManager(_DummyPluginManager):
        def get_functions_specs(self, _helper, _model, allowed):
            specs = [{"type": "function", "function": {"name": DELIVERY_TOOL_NAME}}]
            if "weather" in allowed or "All" in allowed:
                specs.append({"type": "function", "function": {"name": "weather.get_weather"}})
            return specs

        def is_function_allowed(self, tool_name, allowed):
            if tool_name == DELIVERY_TOOL_NAME:
                return "agent_tools" in allowed or "All" in allowed
            if tool_name == "weather.get_weather":
                return "weather" in allowed or "All" in allowed
            return False

        async def call_function(self, tool_name, _helper, _arguments, **_kwargs):
            return self._responses.get(tool_name, '{"ok": true}')

    helper = _DummyHelper(
        responses=[
            # Round 1 (after delivery repair): model enables the lifestyle domain.
            _fake_response(
                tool_calls=[_fake_tool_call(ENABLE_DOMAIN_TOOL_NAME, '{"domains": ["lifestyle"]}', call_id="c1")],
                total_tokens=20,
                prompt_tokens=12,
                completion_tokens=8,
            ),
            # Round 2: model calls weather.get_weather from newly enabled domain.
            _fake_response(
                tool_calls=[_fake_tool_call("weather.get_weather", "{}", call_id="c2")],
                total_tokens=30,
                prompt_tokens=18,
                completion_tokens=12,
            ),
            # Round 3: model delivers final answer via deliver_to_user.
            _fake_response(
                tool_calls=[_fake_tool_call(DELIVERY_TOOL_NAME, "{}", call_id="c3")],
                total_tokens=40,
                prompt_tokens=25,
                completion_tokens=15,
            ),
        ],
    )
    helper.config["functions_max_consecutive_calls"] = 5
    helper.conversations[1] = [{"role": "system", "mode_key": "skills_agent", "content": "agent mode"}]
    helper.plugin_manager = _RoutingAwarePluginManager(
        responses={
            "weather.get_weather": '{"temp": 22}',
            DELIVERY_TOOL_NAME: delivery_result,
        },
    )

    # Round 0: plain text in skills_agent mode triggers delivery repair inside the flat loop.
    initial = _fake_response(
        content="Let me check the weather for you",
        total_tokens=10,
        prompt_tokens=6,
        completion_tokens=4,
    )
    out, tools_used = await handle_function_call(
        helper,
        1,
        initial,
        allowed_plugins=["agent_tools"],
        user_id=1,
        model_to_use="gpt-4o",
        token_accumulator=token_acc,
        usage_accumulator=usage_acc,
        tool_routing=routing,
    )

    assert out == delivery_result
    assert tools_used == (ENABLE_DOMAIN_TOOL_NAME, "weather.get_weather", DELIVERY_TOOL_NAME)
    assert token_acc == [10, 20, 30, 40]
    assert usage_acc == [
        {"prompt": 6, "completion": 4},
        {"prompt": 12, "completion": 8},
        {"prompt": 18, "completion": 12},
        {"prompt": 25, "completion": 15},
    ]
    assert "lifestyle" in routing.enabled_domains
    assert "weather" in routing.active_plugins
    # Round 2 re-entry must have offered weather.get_weather after enable_tool_domain.
    reentry_after_enable_tools = [spec["function"]["name"] for spec in helper.completion_calls[1]["tools"]]
    assert "weather.get_weather" in reentry_after_enable_tools
