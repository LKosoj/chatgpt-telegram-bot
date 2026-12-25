from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.chat_response_utils import late_system_message
from bot.llm_gateway_client import LLMGatewayClient
from bot.model_constants import LLMGATEWAY_DECISIONS_MODEL
from bot.openai_tool_handler import handle_function_call
from bot.tool_router import (
    ENABLE_DOMAIN_TOOL_NAME,
    SPLIT_TO_SUBAGENTS_QUESTION_ID,
    SUBAGENT_SPLIT_HINT,
    TOOL_DOMAINS,
    ToolRoutingState,
    build_decision_state,
    build_enable_domain_tool_spec,
    build_subagent_split_hint,
    inject_subagent_split_hint,
    route_chat_mode_via_decisions,
    route_turn_tools,
)


def _all_mapped_plugins() -> list[str]:
    plugins: list[str] = []
    for domain in TOOL_DOMAINS.values():
        plugins.extend(domain.plugins)
    return plugins


@pytest.mark.asyncio
async def test_gateway_client_decisions_posts_expected_payload():
    client = LLMGatewayClient("https://gateway.example/v1", "secret-key")
    client.post_json = AsyncMock(return_value={"answers": {}, "usage": {"cost_rub": 0.01}})

    questions = {
        "web": {
            "type": "noul",
            "instructions": "Need web?",
            "criteria": {"true": "yes", "false": "no"},
        }
    }
    resp = await client.decisions("user: check news", questions)

    assert resp["usage"]["cost_rub"] == 0.01
    client.post_json.assert_awaited_once()
    path, payload = client.post_json.call_args.args
    assert path == "/decisions"
    assert payload == {
        "model": LLMGATEWAY_DECISIONS_MODEL,
        "state": "user: check news",
        "questions": questions,
    }
    assert client.post_json.call_args.kwargs["timeout"] == client._endpoint_timeout("decisions")


@pytest.mark.asyncio
async def test_route_turn_tools_skips_when_narrow_mode_or_disabled():
    gateway = SimpleNamespace(base_url="https://gateway.example/v1", decisions=AsyncMock())
    narrow = ["ddg_web_search", "website_content", "text_document_qa"]

    res_narrow = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=narrow,
        messages=[{"role": "user", "content": "hello"}],
        min_plugins=9,
    )
    assert res_narrow.routed is False
    assert res_narrow.active_plugins == narrow
    gateway.decisions.assert_not_called()

    res_disabled = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "hello"}],
        enabled=False,
    )
    assert res_disabled.routed is False
    assert res_disabled.active_plugins == _all_mapped_plugins()
    gateway.decisions.assert_not_called()


@pytest.mark.asyncio
async def test_route_turn_tools_selects_domains_by_probability_and_keeps_unmapped():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(
            return_value={
                "answers": {
                    "web": {"type": "noul", "noul": True, "probabilities": {"true": 0.82, "false": 0.18}},
                    "code_dev": {"type": "noul", "noul": False, "probabilities": {"true": 0.40, "false": 0.60}},
                    "docs_text": {"type": "noul", "noul": False, "probabilities": {"true": 0.10, "false": 0.90}},
                    "media": {"type": "noul", "noul": False, "probabilities": {"true": 0.05, "false": 0.95}},
                    "memory_tasks": {"type": "noul", "noul": False, "probabilities": {"true": 0.02, "false": 0.98}},
                    "lifestyle": {"type": "noul", "noul": False, "probabilities": {"true": 0.01, "false": 0.99}},
                    "agent_skills": {"type": "noul", "noul": False, "probabilities": {"true": 0.03, "false": 0.97}},
                },
                "usage": {"cost_rub": 0.05},
            }
        ),
    )

    full_plugins = _all_mapped_plugins() + ["custom_external_plugin"]
    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=full_plugins,
        messages=[{"role": "user", "content": "Find latest Python release and run a benchmark"}],
        mode_key="assistant",
        threshold=0.35,
    )

    assert routing.routed is True
    assert routing.enabled_domains == {"web", "code_dev"}
    assert "ddg_web_search" in routing.active_plugins
    assert "terminal" in routing.active_plugins
    assert "custom_external_plugin" in routing.active_plugins
    assert "skills" not in routing.active_plugins
    assert "vkusvill" not in routing.active_plugins
    assert "agent_skills" in routing.remaining_domains
    assert "lifestyle" in routing.remaining_domains


@pytest.mark.asyncio
async def test_route_turn_tools_reads_numeric_noul_probability():
    """LLMGateway отдаёт вероятность числом в ``noul``, без ``probabilities``."""
    answers = {domain_id: {"type": "noul", "noul": 0.03} for domain_id in TOOL_DOMAINS}
    answers["web"] = {"type": "noul", "noul": 0.97}
    answers["lifestyle"] = {"type": "noul", "noul": 1}
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(return_value={"answers": answers}),
    )

    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "Find latest Python release"}],
        threshold=0.35,
    )

    assert routing.enabled_domains == {"web", "lifestyle"}


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_ok", [True, False])
async def test_prepare_turn_tools_routes_mode_with_all_plugins(gateway_ok):
    """Режим с ``tools: [All]`` маршрутизируется; при сбое шлюза доступны все плагины."""
    from bot.openai_helper import OpenAIHelper

    answers = {domain_id: {"type": "noul", "noul": 0.03} for domain_id in TOOL_DOMAINS}
    answers["web"] = {"type": "noul", "noul": 0.97}
    decisions = AsyncMock(return_value={"answers": answers})
    if not gateway_ok:
        decisions.side_effect = RuntimeError("gateway down")
    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper.config = {}
    helper.chat_modes_registry = SimpleNamespace(get_mode_by_system_prompt=lambda _p: None, get_mode=lambda _k: None)
    helper.gateway_client = SimpleNamespace(base_url="https://gateway.example/v1", decisions=decisions)
    helper.plugin_manager = SimpleNamespace(
        plugins={name: object for name in _all_mapped_plugins()},
        get_functions_specs=lambda _h, _m, active: [
            {"type": "function", "function": {"name": f"{p}.run"}}
            for p in (_all_mapped_plugins() if active == ["All"] else active)
        ],
    )
    helper.resolve_allowed_plugins = AsyncMock(return_value=["All"])

    tools = await helper._prepare_turn_tools(
        42, "sess-1", 7, "gpt-test", [{"role": "user", "content": "Find latest Python release"}],
    )

    decisions.assert_awaited_once()
    names = {tool["function"]["name"] for tool in tools}
    if gateway_ok:
        web = {f"{p}.run" for p in TOOL_DOMAINS["web"].plugins}
        assert names == web | {ENABLE_DOMAIN_TOOL_NAME}
    else:
        assert names == {f"{p}.run" for p in _all_mapped_plugins()}


@pytest.mark.asyncio
async def test_route_turn_tools_pins_core_plugins_for_skills_agent():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(
            return_value={
                "answers": {
                    domain_id: {"type": "noul", "noul": False, "probabilities": {"true": 0.05, "false": 0.95}}
                    for domain_id in TOOL_DOMAINS
                }
            }
        ),
    )

    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "Help me plan a task"}],
        mode_key="skills_agent",
        threshold=0.35,
    )

    assert routing.routed is True
    assert "agent_tools" in routing.active_plugins
    # mcp_server is not pinned so agent_skills remains available for mcp_server
    assert routing.remaining_domains.get("agent_skills") == ["mcp_server"]


@pytest.mark.asyncio
async def test_route_turn_tools_falls_back_on_gateway_error():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(side_effect=RuntimeError("gateway down")),
    )
    full_plugins = _all_mapped_plugins()

    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=full_plugins,
        messages=[{"role": "user", "content": "hello"}],
    )

    assert routing.routed is False
    assert routing.active_plugins == full_plugins
    assert build_enable_domain_tool_spec(routing) is None


def test_enable_domains_expands_active_plugins_and_shrinks_meta_tool():
    routing = ToolRoutingState(
        routed=True,
        active_plugins=[],
        full_allowed_plugins=["ddg_web_search", "website_content", "weather"],
        enabled_domains=set(),
        remaining_domains={
            "web": ["ddg_web_search", "website_content"],
            "lifestyle": ["weather"],
        },
    )

    spec_before = build_enable_domain_tool_spec(routing)
    assert spec_before is not None
    assert spec_before["function"]["name"] == ENABLE_DOMAIN_TOOL_NAME
    assert set(spec_before["function"]["parameters"]["properties"]["domains"]["items"]["enum"]) == {"web", "lifestyle"}

    outcome = routing.enable_domains(["web", "nonexistent"])
    assert outcome["enabled_domains"] == ["web"]
    assert outcome["added_plugins"] == ["ddg_web_search", "website_content"]
    assert outcome["unknown_domains"] == ["nonexistent"]
    assert routing.active_plugins == ["ddg_web_search", "website_content"]

    spec_after = build_enable_domain_tool_spec(routing)
    assert spec_after is not None
    assert spec_after["function"]["parameters"]["properties"]["domains"]["items"]["enum"] == ["lifestyle"]

    routing.enable_domains(["lifestyle"])
    assert build_enable_domain_tool_spec(routing) is None


def test_build_decision_state_handles_multimodal_and_skips_system():
    messages = [
        {"role": "system", "content": "huge system prompt"},
        {"role": "user", "content": [{"type": "text", "text": "What is on this photo?"}, {"type": "image_url", "image_url": {"url": "x"}}]},
    ]
    state = build_decision_state(messages)
    assert "system" not in state
    assert "What is on this photo?" in state
    assert "[image attached]" in state


@pytest.mark.asyncio
async def test_handle_function_call_intercepts_enable_tool_domain_and_expands_reentry_tools():
    routing = ToolRoutingState(
        routed=True,
        active_plugins=[],
        full_allowed_plugins=["ddg_web_search", "weather"],
        enabled_domains=set(),
        remaining_domains={
            "web": ["ddg_web_search"],
            "lifestyle": ["weather"],
        },
    )

    first_tool_call = SimpleNamespace(
        id="call_enable_1",
        function=SimpleNamespace(
            name=ENABLE_DOMAIN_TOOL_NAME,
            arguments=json.dumps({"domains": ["web"]}),
        ),
    )
    first_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[first_tool_call]),
            )
        ],
        usage=None,
    )
    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="Done!", tool_calls=None),
            )
        ],
        usage=None,
    )

    seen_reentry_tools = []

    class FakePluginManager:
        def filter_allowed_plugins(self, allowed):
            return list(allowed or [])

        def get_functions_specs(self, helper, model_to_use, allowed_plugins):
            return [
                {"type": "function", "function": {"name": f"{p}.run", "parameters": {"type": "object"}}}
                for p in (allowed_plugins or [])
            ]

        def resolve_function_name(self, name):
            return name

        def get_plugin(self, _name):
            return None

    class FakeHelper:
        def __init__(self):
            self.plugin_manager = FakePluginManager()
            self.db = SimpleNamespace(list_user_sessions_async=AsyncMock(return_value=[]))
            self.config = {
                "functions_max_consecutive_calls": 5,
                "max_tokens_percent": 70,
                "bot_language": "ru",
            }
            self.conversations = {1: [{"role": "user", "content": "Search something"}]}

        def _chat_state_key(self, chat_id):
            return chat_id

        def _get_chat_states(self):
            return SimpleNamespace(peek=lambda _k: None)

        def _uses_structured_tool_history(self, _model):
            return True

        def _tool_arguments_for_history(self, args):
            return args if isinstance(args, str) else json.dumps(args)

        def _add_function_call_to_history(self, **kwargs):
            self.conversations[kwargs["chat_id"]].append({
                "role": "tool",
                "tool_call_id": kwargs.get("tool_call_id"),
                "name": kwargs.get("function_name"),
                "content": kwargs.get("content"),
            })

        async def _apply_before_chat_request_mutators(self, chat_id, **_kwargs):
            return list(self.conversations[chat_id])

        def get_max_tokens(self, _model, _pct, _chat_id):
            return 1000

        def check_chat_request_budget(self, _messages, _tools, _model, max_tokens):
            return max_tokens

        async def chat_completion(self, *, tools=None, **_kwargs):
            seen_reentry_tools.append(tools)
            return final_response

    helper = FakeHelper()
    resp, tools_used = await handle_function_call(
        helper,
        chat_id=1,
        response=first_response,
        stream=False,
        allowed_plugins=[],
        model_to_use="llmgateway/high",
        tool_routing=routing,
    )

    assert resp is final_response
    assert ENABLE_DOMAIN_TOOL_NAME in tools_used
    assert len(seen_reentry_tools) == 1
    reentry_tool_names = [t["function"]["name"] for t in seen_reentry_tools[0]]
    assert "ddg_web_search.run" in reentry_tool_names
    assert ENABLE_DOMAIN_TOOL_NAME in reentry_tool_names
    # Remaining domains should now only contain 'lifestyle'
    meta_spec = next(t for t in seen_reentry_tools[0] if t["function"]["name"] == ENABLE_DOMAIN_TOOL_NAME)
    assert meta_spec["function"]["parameters"]["properties"]["domains"]["items"]["enum"] == ["lifestyle"]


@pytest.mark.asyncio
async def test_route_chat_mode_via_decisions_returns_choice_and_falls_back_on_error():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(
            return_value={
                "answers": {
                    "chat_mode": {
                        "type": "choice",
                        "choice": "code_assistant",
                        "confidence": 0.91,
                    }
                },
                "usage": {"cost_rub": 0.02},
            }
        ),
    )
    criteria = {
        "assistant": "General assistant",
        "code_assistant": "Programming helper",
        "skills_agent": "Multi-step agent",
    }

    picked = await route_chat_mode_via_decisions(
        gateway_client=gateway,
        query="Fix a Python traceback",
        modes_criteria=criteria,
        instructions="Pick the best chat mode",
    )
    assert picked == "code_assistant"
    _, questions = gateway.decisions.call_args.args
    assert questions["chat_mode"]["type"] == "choice"
    assert questions["chat_mode"]["criteria"] == criteria

    failing_gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(side_effect=RuntimeError("timeout")),
    )
    assert await route_chat_mode_via_decisions(
        gateway_client=failing_gateway,
        query="Fix a Python traceback",
        modes_criteria=criteria,
        instructions="Pick the best chat mode",
    ) is None


@pytest.mark.asyncio
async def test_route_chat_mode_via_decisions_truncates_only_above_4000_chars():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(
            return_value={
                "answers": {"chat_mode": {"type": "choice", "choice": "assistant"}},
            }
        ),
    )
    criteria = {"assistant": "General helper"}

    exact_query = "a" * 4000
    picked = await route_chat_mode_via_decisions(
        gateway_client=gateway,
        query=exact_query,
        modes_criteria=criteria,
        instructions="Pick mode",
    )
    assert picked == "assistant"
    sent_exact, _ = gateway.decisions.call_args.args
    assert sent_exact == exact_query

    long_query = "b" * 4001
    picked_long = await route_chat_mode_via_decisions(
        gateway_client=gateway,
        query=long_query,
        modes_criteria=criteria,
        instructions="Pick mode",
    )
    assert picked_long == "assistant"
    sent_long, _ = gateway.decisions.call_args.args
    assert sent_long.startswith("b" * 4000)
    assert sent_long.endswith("...[обрезано]")
    assert "b" * 4001 not in sent_long


def _make_fake_tool_handler_helper(responses, *, delivery_mode=False):
    seen_reentry_tools = []
    responses_iter = iter(responses)

    class FakePluginManager:
        def filter_allowed_plugins(self, allowed):
            return list(allowed or [])

        def get_functions_specs(self, helper, model_to_use, allowed_plugins):
            return [
                {"type": "function", "function": {"name": f"{p}.run", "parameters": {"type": "object"}}}
                for p in (allowed_plugins or [])
            ]

        def resolve_function_name(self, name):
            return name

        def get_plugin(self, _name):
            return None

        def is_function_allowed(self, func_name, allowed_plugins):
            return func_name == "agent_tools.deliver_to_user" and "agent_tools" in (allowed_plugins or [])

    class FakeHelper:
        def __init__(self):
            self.plugin_manager = FakePluginManager()
            self.db = SimpleNamespace(list_user_sessions_async=AsyncMock(return_value=[]))
            self.config = {
                "functions_max_consecutive_calls": 5,
                "max_tokens_percent": 70,
                "bot_language": "en",
            }
            conv = [{"role": "user", "content": "Help me"}]
            if delivery_mode:
                conv.insert(0, {"role": "system", "content": "Always finish with agent_tools.deliver_to_user"})
            self.conversations = {1: conv}

        def _chat_state_key(self, chat_id):
            return chat_id

        def _get_chat_states(self):
            return SimpleNamespace(peek=lambda _k: None)

        def _mode_from_system_message(self, system_message):
            if delivery_mode:
                return {
                    "defer_direct_results": True,
                    "prompt_start": system_message.get("content", ""),
                }
            return None

        def _uses_structured_tool_history(self, _model):
            return True

        def _tool_arguments_for_history(self, args):
            return args if isinstance(args, str) else json.dumps(args)

        def _add_function_call_to_history(self, **kwargs):
            self.conversations[kwargs["chat_id"]].append({
                "role": "tool",
                "tool_call_id": kwargs.get("tool_call_id"),
                "name": kwargs.get("function_name"),
                "content": kwargs.get("content"),
            })

        async def _apply_before_chat_request_mutators(self, chat_id, **_kwargs):
            return list(self.conversations[chat_id])

        def get_max_tokens(self, _model, _pct, _chat_id):
            return 1000

        def check_chat_request_budget(self, _messages, _tools, _model, max_tokens):
            return max_tokens

        async def chat_completion(self, *, tools=None, **_kwargs):
            seen_reentry_tools.append(tools)
            return next(responses_iter)

    return FakeHelper(), seen_reentry_tools


@pytest.mark.asyncio
async def test_handle_function_call_preserves_tool_routing_on_delivery_repair():
    routing = ToolRoutingState(
        routed=True,
        active_plugins=["agent_tools"],
        full_allowed_plugins=["agent_tools", "ddg_web_search", "weather"],
        enabled_domains=set(),
        remaining_domains={
            "web": ["ddg_web_search"],
            "lifestyle": ["weather"],
        },
    )

    plain_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="Here is a plain narrative.", tool_calls=None),
            )
        ],
        usage=None,
    )
    enable_call = SimpleNamespace(
        id="call_enable_delivery",
        function=SimpleNamespace(
            name=ENABLE_DOMAIN_TOOL_NAME,
            arguments=json.dumps({"domains": ["web"]}),
        ),
    )
    repair_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[enable_call]),
            )
        ],
        usage=None,
    )
    deliver_call = SimpleNamespace(
        id="call_deliver_1",
        function=SimpleNamespace(
            name="agent_tools.deliver_to_user",
            arguments=json.dumps({"status": "completed", "text": "Done"}),
        ),
    )
    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[deliver_call]),
            )
        ],
        usage=None,
    )

    helper, seen_reentry_tools = _make_fake_tool_handler_helper(
        [repair_response, final_response],
        delivery_mode=True,
    )
    helper.plugin_manager.call_function = AsyncMock(
        return_value=json.dumps({"direct_result": {"kind": "text", "value": "Delivered!"}})
    )

    resp, tools_used = await handle_function_call(
        helper,
        chat_id=1,
        response=plain_response,
        stream=False,
        allowed_plugins=["agent_tools"],
        final_delivery_required=True,
        model_to_use="llmgateway/high",
        tool_routing=routing,
    )

    assert json.loads(resp) == {"direct_result": {"kind": "text", "value": "Delivered!"}}
    assert ENABLE_DOMAIN_TOOL_NAME in tools_used
    assert len(seen_reentry_tools) == 2
    first_names = [t["function"]["name"] for t in seen_reentry_tools[0]]
    assert ENABLE_DOMAIN_TOOL_NAME in first_names
    second_names = [t["function"]["name"] for t in seen_reentry_tools[1]]
    assert "ddg_web_search.run" in second_names
    assert ENABLE_DOMAIN_TOOL_NAME in second_names
    meta_spec = next(t for t in seen_reentry_tools[1] if t["function"]["name"] == ENABLE_DOMAIN_TOOL_NAME)
    assert meta_spec["function"]["parameters"]["properties"]["domains"]["items"]["enum"] == ["lifestyle"]


@pytest.mark.asyncio
async def test_handle_function_call_preserves_tool_routing_on_plain_text_tool_intent_retry():
    routing = ToolRoutingState(
        routed=True,
        active_plugins=[],
        full_allowed_plugins=["ddg_web_search", "weather"],
        enabled_domains=set(),
        remaining_domains={
            "web": ["ddg_web_search"],
            "lifestyle": ["weather"],
        },
    )

    intent_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="Let me call the web tool now.", tool_calls=None),
            )
        ],
        usage=None,
    )
    enable_call = SimpleNamespace(
        id="call_enable_intent",
        function=SimpleNamespace(
            name=ENABLE_DOMAIN_TOOL_NAME,
            arguments=json.dumps({"domains": ["web"]}),
        ),
    )
    repair_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[enable_call]),
            )
        ],
        usage=None,
    )
    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="Search complete.", tool_calls=None),
            )
        ],
        usage=None,
    )

    helper, seen_reentry_tools = _make_fake_tool_handler_helper(
        [repair_response, final_response],
        delivery_mode=False,
    )

    resp, tools_used = await handle_function_call(
        helper,
        chat_id=1,
        response=intent_response,
        stream=False,
        allowed_plugins=[],
        retry_plain_text_tool_intent=True,
        model_to_use="llmgateway/high",
        tool_routing=routing,
    )

    assert resp is final_response
    assert ENABLE_DOMAIN_TOOL_NAME in tools_used
    assert len(seen_reentry_tools) == 2
    first_names = [t["function"]["name"] for t in seen_reentry_tools[0]]
    assert ENABLE_DOMAIN_TOOL_NAME in first_names
    second_names = [t["function"]["name"] for t in seen_reentry_tools[1]]
    assert "ddg_web_search.run" in second_names
    assert ENABLE_DOMAIN_TOOL_NAME in second_names


@pytest.mark.asyncio
async def test_handle_function_call_stream_dispatch_later_preserves_tool_routing():
    routing = ToolRoutingState(
        routed=True,
        active_plugins=[],
        full_allowed_plugins=["ddg_web_search", "weather"],
        enabled_domains=set(),
        remaining_domains={
            "web": ["ddg_web_search"],
            "lifestyle": ["weather"],
        },
    )

    async def _initial_stream():
        # First chunk: text delta -> triggers _MixedToolStream with dispatch_later
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Checking...", tool_calls=None), finish_reason=None)]
        )
        # Second chunk: tool_call delta for enable_tool_domain
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_enable_stream",
                                function=SimpleNamespace(
                                    name=ENABLE_DOMAIN_TOOL_NAME,
                                    arguments=json.dumps({"domains": ["web"]}),
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        )

    async def _reentry_stream():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="All set!", tool_calls=None), finish_reason="stop")]
        )

    helper, seen_reentry_tools = _make_fake_tool_handler_helper(
        [_reentry_stream()],
        delivery_mode=False,
    )

    stream_obj, _ = await handle_function_call(
        helper,
        chat_id=1,
        response=_initial_stream(),
        stream=True,
        allowed_plugins=[],
        model_to_use="llmgateway/high",
        tool_routing=routing,
    )

    collected_text = []
    async for chunk in stream_obj:
        delta = chunk.choices[0].delta
        if delta.content:
            collected_text.append(delta.content)

    assert "".join(collected_text) == "Checking...All set!"
    assert "ddg_web_search" in routing.active_plugins
    assert len(seen_reentry_tools) == 1
    reentry_names = [t["function"]["name"] for t in seen_reentry_tools[0]]
    assert "ddg_web_search.run" in reentry_names
    assert ENABLE_DOMAIN_TOOL_NAME in reentry_names


@pytest.mark.asyncio
async def test_chat_run_non_stream_propagates_and_pops_tool_routing():
    from bot.chat_run import ChatRun

    def _make_resp(content=""):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content, tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(total_tokens=5, prompt_tokens=2, completion_tokens=3),
        )

    # Case 1: normal non-stream turn pops routing, derives allowed_plugins from routing.active_plugins,
    # and passes tool_routing to _handle_function_call.
    routing_normal = ToolRoutingState(
        routed=True,
        active_plugins=["terminal"],
        full_allowed_plugins=["terminal", "ddg_web_search"],
        enabled_domains={"code_dev"},
        remaining_domains={"web": ["ddg_web_search"]},
    )

    class _NormalHelper:
        def __init__(self):
            self.config = {
                "enable_functions": True,
                "n_choices": 1,
                "show_usage": False,
                "show_plugins_used": False,
                "bot_language": "en",
            }
            self._gate_fired = {}
            self._chat_request_extra_tokens = {}
            self._chat_request_models = {1: "gpt-test"}
            self._chat_request_usage_split = {}
            self._routing_store = {1: routing_normal}
            self.session_logger = None
            self.plugin_manager = SimpleNamespace(get_plugin_source_name=lambda p: p)
            self.resolve_called = False
            self.hfc_calls = []
            self.history = []

        def _chat_state_key(self, chat_id):
            return chat_id

        def _tool_routing_store(self):
            return self._routing_store

        async def _common_get_chat_response(self, chat_id, query, **kwargs):
            return _make_resp("ok")

        async def resolve_allowed_plugins(self, chat_id, session_id, user_id):
            self.resolve_called = True
            return ["fallback_plugin"]

        async def _handle_function_call(
            self, chat_id, response, *, allowed_plugins, user_id, request_context,
            model_to_use, token_accumulator, usage_accumulator, tool_routing=None,
        ):
            self.hfc_calls.append((list(allowed_plugins), tool_routing))
            return response, ()

        async def _add_to_history(self, chat_id, *, role, content, session_id):
            self.history.append((role, content))

    normal_helper = _NormalHelper()
    answer, _ = await ChatRun(normal_helper).run_non_stream(
        chat_id=1, query="hi", session_id="s1", user_id=1, request_context=None,
    )
    assert answer == "ok"
    assert normal_helper._routing_store == {}
    assert normal_helper.resolve_called is False
    assert normal_helper.hfc_calls == [(["terminal"], routing_normal)]

    # Case 2: empty-response retry after enable_domains uses updated active_plugins and passes tool_routing.
    routing_retry = ToolRoutingState(
        routed=True,
        active_plugins=[],
        full_allowed_plugins=["ddg_web_search", "weather"],
        enabled_domains=set(),
        remaining_domains={"web": ["ddg_web_search"], "lifestyle": ["weather"]},
    )

    class _RetryHelper(_NormalHelper):
        def __init__(self):
            super().__init__()
            self._routing_store = {1: routing_retry}
            self.retry_with_tools_calls = []

        async def _common_get_chat_response(self, chat_id, query, **kwargs):
            return _make_resp("")

        async def _handle_function_call(
            self, chat_id, response, *, allowed_plugins, user_id, request_context,
            model_to_use, token_accumulator, usage_accumulator, tool_routing=None,
        ):
            self.hfc_calls.append((list(allowed_plugins), tool_routing))
            if len(self.hfc_calls) == 1:
                # Simulate enable_tool_domain expanding active_plugins before returning empty text
                tool_routing.enable_domains(["web"])
                return _make_resp(""), (ENABLE_DOMAIN_TOOL_NAME,)
            return _make_resp("recovered"), ()

        async def _retry_empty_response_with_tools(
            self, chat_id, user_id, session_id, allowed_plugins, *, model_to_use, tool_routing=None,
        ):
            self.retry_with_tools_calls.append((list(allowed_plugins), tool_routing))
            return _make_resp("retry-in-flight")

    retry_helper = _RetryHelper()
    answer, _ = await ChatRun(retry_helper).run_non_stream(
        chat_id=1, query="search", session_id="s1", user_id=1, request_context=None,
    )
    assert answer == "recovered"
    assert retry_helper._routing_store == {}
    assert retry_helper.retry_with_tools_calls == [(["ddg_web_search"], routing_retry)]
    assert retry_helper.hfc_calls == [
        ([], routing_retry),
        (["ddg_web_search"], routing_retry),
    ]


@pytest.mark.asyncio
async def test_route_turn_tools_sends_split_to_subagents_only_when_agent_tools_allowed():
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(return_value={"answers": {}}),
    )

    # Included when agent_tools is in full_allowed_plugins (normal mode).
    await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "Compare Python, Rust, and Go for CLI tools"}],
        mode_key="assistant",
    )
    _, questions_with = gateway.decisions.call_args.args
    assert SPLIT_TO_SUBAGENTS_QUESTION_ID in questions_with
    assert questions_with[SPLIT_TO_SUBAGENTS_QUESTION_ID]["type"] == "noul"

    # Also included in skills_agent mode where agent_tools is pinned.
    gateway.decisions.reset_mock()
    await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "Research three competitors in parallel"}],
        mode_key="skills_agent",
    )
    _, questions_pinned = gateway.decisions.call_args.args
    assert SPLIT_TO_SUBAGENTS_QUESTION_ID in questions_pinned

    # Omitted when agent_tools is not in full_allowed_plugins.
    gateway.decisions.reset_mock()
    plugins_without_agent = [p for p in _all_mapped_plugins() if p != "agent_tools"]
    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=plugins_without_agent,
        messages=[{"role": "user", "content": "Compare A, B, and C"}],
        mode_key="assistant",
        min_plugins=10,
    )
    _, questions_without = gateway.decisions.call_args.args
    assert SPLIT_TO_SUBAGENTS_QUESTION_ID not in questions_without
    assert routing.suggest_subagents is False


@pytest.mark.asyncio
async def test_route_turn_tools_split_to_subagents_above_threshold_enables_agent_tools():
    answers = {
        domain_id: {"type": "noul", "noul": False, "probabilities": {"true": 0.05, "false": 0.95}}
        for domain_id in TOOL_DOMAINS
    }
    answers["web"] = {"type": "noul", "noul": True, "probabilities": {"true": 0.80, "false": 0.20}}
    answers[SPLIT_TO_SUBAGENTS_QUESTION_ID] = {
        "type": "noul",
        "noul": True,
        "probabilities": {"true": 0.72, "false": 0.28},
    }
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(return_value={"answers": answers}),
    )

    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "Compare pricing and features of 4 cloud providers"}],
        mode_key="assistant",
        threshold=0.35,
    )

    assert routing.routed is True
    assert routing.suggest_subagents is True
    assert "agent_tools" in routing.active_plugins
    assert "mcp_server" not in routing.active_plugins
    assert routing.remaining_domains.get("agent_skills") == ["mcp_server"]
    assert "agent_skills" not in routing.enabled_domains

    # If mcp_server is not allowed, agent_skills has no leftover plugins and is removed from remaining_domains.
    plugins_no_mcp = [p for p in _all_mapped_plugins() if p != "mcp_server"]
    routing_no_mcp = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=plugins_no_mcp,
        messages=[{"role": "user", "content": "Compare pricing and features of 4 cloud providers"}],
        mode_key="assistant",
        threshold=0.35,
        min_plugins=10,
    )
    assert routing_no_mcp.suggest_subagents is True
    assert "agent_tools" in routing_no_mcp.active_plugins
    assert "agent_skills" not in routing_no_mcp.remaining_domains
    assert "agent_skills" in routing_no_mcp.enabled_domains


@pytest.mark.asyncio
async def test_route_turn_tools_split_to_subagents_below_threshold_keeps_false():
    answers = {
        domain_id: {"type": "noul", "noul": False, "probabilities": {"true": 0.05, "false": 0.95}}
        for domain_id in TOOL_DOMAINS
    }
    answers[SPLIT_TO_SUBAGENTS_QUESTION_ID] = {
        "type": "noul",
        "noul": False,
        "probabilities": {"true": 0.20, "false": 0.80},
    }
    gateway = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(return_value={"answers": answers}),
    )

    routing = await route_turn_tools(
        gateway_client=gateway,
        full_allowed_plugins=_all_mapped_plugins(),
        messages=[{"role": "user", "content": "What time is it in Tokyo?"}],
        mode_key="assistant",
        threshold=0.35,
    )

    assert routing.routed is True
    assert routing.suggest_subagents is False
    assert "agent_tools" not in routing.active_plugins
    assert "agent_tools" in routing.remaining_domains.get("agent_skills", [])


def test_inject_subagent_split_hint_is_idempotent_and_non_mutating():
    routing_off = ToolRoutingState(
        routed=True,
        active_plugins=["agent_tools"],
        full_allowed_plugins=["agent_tools"],
        suggest_subagents=False,
    )
    assert build_subagent_split_hint(None) is None
    assert build_subagent_split_hint(routing_off) is None

    original = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Compare A and B"},
    ]
    assert inject_subagent_split_hint(original, routing_off) == original

    routing_on = ToolRoutingState(
        routed=True,
        active_plugins=["agent_tools"],
        full_allowed_plugins=["agent_tools"],
        suggest_subagents=True,
    )
    hint = build_subagent_split_hint(routing_on)
    assert hint == SUBAGENT_SPLIT_HINT

    injected = inject_subagent_split_hint(original, routing_on)
    assert len(original) == 2  # original list not mutated
    assert len(injected) == 3
    assert injected[0] == original[0]
    assert injected[1] == late_system_message(SUBAGENT_SPLIT_HINT)
    assert injected[2] == original[1]

    # Idempotent when applied again to already-injected messages.
    injected_twice = inject_subagent_split_hint(injected, routing_on)
    assert injected_twice == injected

    # Works when there is no leading system message.
    no_system = [{"role": "user", "content": "Compare A and B"}]
    injected_no_sys = inject_subagent_split_hint(no_system, routing_on)
    assert injected_no_sys[0] == late_system_message(SUBAGENT_SPLIT_HINT)
    assert injected_no_sys[1] == no_system[0]


@pytest.mark.asyncio
async def test_openai_helper_injects_subagent_split_hint_without_mutating_history():
    from bot.openai_helper import OpenAIHelper

    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper.config = {
        "model": "gpt-test",
        "max_history_size": 10,
        "max_conversation_age_minutes": 60,
        "bot_language": "en",
        "auto_chat_modes": False,
        "big_model_to_use": "",
        "n_choices": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "enable_functions": True,
        "tool_router_enabled": True,
        "tool_router_threshold": 0.35,
        "tool_router_min_plugins": 15,
    }
    helper.chat_modes_registry = SimpleNamespace(
        get_mode_by_system_prompt=lambda _p: None,
        get_mode=lambda _k: None,
    )
    helper.session_logger = None
    helper.gateway_client = SimpleNamespace(
        base_url="https://gateway.example/v1",
        decisions=AsyncMock(
            return_value={
                "answers": {
                    **{
                        domain_id: {"type": "noul", "noul": False, "probabilities": {"true": 0.05, "false": 0.95}}
                        for domain_id in TOOL_DOMAINS
                    },
                    SPLIT_TO_SUBAGENTS_QUESTION_ID: {
                        "type": "noul",
                        "noul": True,
                        "probabilities": {"true": 0.85, "false": 0.15},
                    },
                }
            }
        ),
    )
    helper.plugin_manager = SimpleNamespace(
        get_functions_specs=lambda _h, _m, active: [
            {"type": "function", "function": {"name": f"{p}.run", "parameters": {"type": "object"}}}
            for p in active
        ],
    )

    chat_id = 42
    initial_history = [
        {"role": "system", "content": "Base mode prompt"},
        {"role": "user", "content": "Compare 3 frameworks in parallel"},
    ]
    helper.conversations[chat_id] = list(initial_history)
    helper.loaded_conversation_sessions[chat_id] = "sess-1"
    helper.db = SimpleNamespace(
        get_conversation_context_async=AsyncMock(
            return_value=({"messages": list(initial_history)}, None, 0.7, 70, "sess-1")
        ),
    )

    helper._chat_state_key = lambda cid: cid
    helper._max_age_reached = lambda _cid: False
    helper._restore_saved_response_images = AsyncMock()
    helper._add_to_history = AsyncMock()
    helper.get_current_model_async = AsyncMock(return_value="gpt-test")
    helper._count_history_tokens = lambda _msgs, _model: 100
    helper._context_window = lambda _model: 128000
    helper.get_max_tokens = lambda _model, _pct, _cid: 1000
    helper.resolve_allowed_plugins = AsyncMock(return_value=_all_mapped_plugins())
    helper._apply_before_chat_request_mutators = AsyncMock(
        side_effect=lambda **_kw: list(helper.conversations[chat_id])
    )

    seen_budget_messages = []
    seen_completion_messages = []

    def _fake_budget(msgs, _tools, _model, max_tokens):
        seen_budget_messages.append(list(msgs))
        return max_tokens

    async def _fake_completion(**kwargs):
        seen_completion_messages.append(list(kwargs["messages"]))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done", tool_calls=None))],
        )

    helper.check_chat_request_budget = _fake_budget
    helper._create_chat_response_completion = _fake_completion

    await helper._common_get_chat_response(
        chat_id=chat_id,
        query="Compare 3 frameworks in parallel",
        stream=False,
        session_id="sess-1",
        user_id=chat_id,
    )

    assert len(seen_budget_messages) == 1
    assert len(seen_completion_messages) == 1
    hint_msg = late_system_message(SUBAGENT_SPLIT_HINT)
    assert hint_msg in seen_budget_messages[0]
    assert hint_msg in seen_completion_messages[0]
    # Persisted conversation history must remain untouched.
    assert hint_msg not in helper.conversations[chat_id]
    assert len(helper.conversations[chat_id]) == 2


def test_memory_tasks_question_covers_things_worth_rechecking():
    # Без этого при разговоре о ценах или поездке инструмент предложения задачи не подгрузится
    instruction = TOOL_DOMAINS["memory_tasks"].instruction
    for word in ("price", "deadline", "trip"):
        assert word in instruction
