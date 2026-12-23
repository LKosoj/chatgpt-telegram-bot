from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.openai_tool_handler import (
    DELIVERY_TOOL_NAME,
    MANAGE_PLAN_TOOL_NAME,
    ToolLoopState,
    handle_function_call,
)
from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.codeinterpreter import CodeInterpreterPlugin
from bot.plugins.mcp_server import MCPServerPlugin
from bot.plugins.plugin import Plugin
from bot.plugins.terminal import TerminalPlugin
from bot.tool_loop_policies import (
    DEFAULT_TOOL_LOOP_POLICY,
    DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT,
    DELIVERY_REPAIR_PROMPT,
    REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION,
    ToolLoopPolicy,
    is_dangerous_tool,
)
from bot.tool_router import ENABLE_DOMAIN_TOOL_NAME, ToolRoutingState


class _CustomDangerousPlugin(Plugin):
    plugin_id = "custom"
    dangerous_tools = frozenset({"nuke"})

    def get_source_name(self) -> str:
        return "Custom"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {}


class _SafePlugin(Plugin):
    plugin_id = "safe"

    def get_source_name(self) -> str:
        return "Safe"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {}


class _BatchObserverPlugin(Plugin):
    plugin_id = "observer"

    def __init__(self):
        self.events: list[tuple] = []

    def get_source_name(self) -> str:
        return "Observer"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {}

    async def on_tool_batch_start(self, *, chat_id, user_id, session_id):
        self.events.append(("start", chat_id, user_id, session_id))
        return {"token": f"{chat_id}:{user_id}"}

    async def on_tool_batch_end(self, context, tool_outcomes):
        self.events.append(("end", context, list(tool_outcomes)))


class _FailingStartPlugin(Plugin):
    plugin_id = "failing_start"

    def get_source_name(self) -> str:
        return "FailingStart"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {}

    async def on_tool_batch_start(self, *, chat_id, user_id, session_id):
        raise RuntimeError("boom-start")


class _FailingEndPlugin(Plugin):
    plugin_id = "failing_end"

    def get_source_name(self) -> str:
        return "FailingEnd"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {}

    async def on_tool_batch_start(self, *, chat_id, user_id, session_id):
        return "ctx"

    async def on_tool_batch_end(self, context, tool_outcomes):
        raise RuntimeError("boom-end")


# --- dangerous_tools discovery -----------------------------------------------


def test_concrete_plugins_declare_dangerous_tools():
    assert "terminal" in TerminalPlugin.dangerous_tools
    assert "deep_analysis" in CodeInterpreterPlugin.dangerous_tools
    assert "register_mcp_server" in MCPServerPlugin.dangerous_tools
    assert "create_cron_job" in AgentCronPlugin.dangerous_tools
    assert {
        "create_skill",
        "run_skill_script",
        "run_skill_agent",
        "deliver_to_user",
        "run_subagents",
    }.issubset(AgentToolsPlugin.dangerous_tools)


def test_is_dangerous_tool_reads_plugin_class_attribute():
    plugins = {
        "custom": _CustomDangerousPlugin(),
        "safe": _SafePlugin(),
    }
    pm = SimpleNamespace(get_plugin=lambda name: plugins.get(name))
    helper = SimpleNamespace(plugin_manager=pm)

    assert is_dangerous_tool(helper, "custom.nuke") is True
    assert is_dangerous_tool(helper, "custom.read") is False
    assert is_dangerous_tool(helper, "safe.anything") is False


def test_is_dangerous_tool_falls_back_when_plugin_missing():
    pm = SimpleNamespace(get_plugin=lambda _name: None)
    helper = SimpleNamespace(plugin_manager=pm)

    expected_dangerous = {
        "terminal.terminal",
        "codeinterpreter.deep_analysis",
        "mcp_server.register_mcp_server",
        "agent_cron.create_cron_job",
        "agent_tools.create_skill",
        "agent_tools.run_skill_script",
        "agent_tools.run_skill_agent",
        DELIVERY_TOOL_NAME,
    }
    assert len(expected_dangerous) == 8
    for tool_name in expected_dangerous:
        assert is_dangerous_tool(helper, tool_name) is True
    assert is_dangerous_tool(helper, "weather.get_weather") is False


def test_is_dangerous_tool_resolves_unqualified_and_custom_prefix():
    custom_plugin = _CustomDangerousPlugin()
    pm_by_fn = SimpleNamespace(
        get_plugin=lambda _name: None,
        get_plugin_by_function_name=lambda fn: (
            custom_plugin if fn in {"nuke", "alias.nuke", "alias.read"} else None
        ),
    )
    helper_by_fn = SimpleNamespace(plugin_manager=pm_by_fn)

    assert is_dangerous_tool(helper_by_fn, "nuke") is True
    assert is_dangerous_tool(helper_by_fn, "alias.nuke") is True
    assert is_dangerous_tool(helper_by_fn, "alias.read") is False

    # Real PluginManager exposes get_plugin_name_by_function_name + get_plugin.
    pm_by_name = SimpleNamespace(
        get_plugin=lambda name: custom_plugin if name == "custom" else None,
        get_plugin_name_by_function_name=lambda fn: (
            "custom" if fn in {"nuke", "alias.nuke"} else None
        ),
    )
    helper_by_name = SimpleNamespace(plugin_manager=pm_by_name)
    assert is_dangerous_tool(helper_by_name, "nuke") is True
    assert is_dangerous_tool(helper_by_name, "alias.nuke") is True


# --- ToolLoopPolicy unit methods ---------------------------------------------


def test_order_execution_phases_runs_delivery_last():
    prepared = [
        (DELIVERY_TOOL_NAME, DELIVERY_TOOL_NAME, "{}", "{}", "c1"),
        ("demo.echo", "demo.echo", "{}", "{}", "c2"),
    ]
    phases = DEFAULT_TOOL_LOOP_POLICY.order_execution_phases(prepared)
    assert len(phases) == 2
    assert [item[0] for _idx, item in phases[0]] == ["demo.echo"]
    assert [item[0] for _idx, item in phases[1]] == [DELIVERY_TOOL_NAME]


def test_build_delivery_repair_prompt_initial_and_escalated():
    policy = ToolLoopPolicy()
    assert policy.build_delivery_repair_prompt(0) == DELIVERY_REPAIR_PROMPT
    assert "Undelivered assistant text: hello" in policy.build_delivery_repair_prompt(0, "hello")
    assert "«hello»" in policy.build_delivery_repair_prompt(1, "hello")
    assert policy.build_delivery_repair_prompt(1, "") == DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT


def test_should_defer_tool_direct_result():
    policy = ToolLoopPolicy()
    file_dr = {"direct_result": {"kind": "file", "value": "/tmp/a.pdf"}}
    final_dr = {"direct_result": {"kind": "final", "text": "done"}}

    assert policy.should_defer_tool_direct_result(file_dr, False, "demo.pdf") is False
    assert policy.should_defer_tool_direct_result(file_dr, True, "demo.pdf") is True
    assert policy.should_defer_tool_direct_result(final_dr, True, DELIVERY_TOOL_NAME) is False
    assert policy.should_defer_tool_direct_result(
        file_dr, True, policy.ask_user_tool_name
    ) is False


def test_prepare_reentry_tools_filters_suppressed_and_forces_planner():
    policy = ToolLoopPolicy()
    pm = SimpleNamespace()
    helper = SimpleNamespace(plugin_manager=pm)
    specs = [
        {"type": "function", "function": {"name": "demo.echo"}},
        {"type": "function", "function": {"name": MANAGE_PLAN_TOOL_NAME}},
        {"type": "function", "function": {"name": DELIVERY_TOOL_NAME}},
    ]
    state = ToolLoopState(
        chat_id=1,
        times=0,
        suppressed_reentry_tools={"demo.echo"},
    )
    tools, tool_choice = policy.prepare_reentry_tools(
        helper, state, tools=specs, max_consecutive_calls=3, force_planner_tool=True
    )
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == MANAGE_PLAN_TOOL_NAME
    assert tool_choice == {"type": "function", "function": {"name": MANAGE_PLAN_TOOL_NAME}}

    # Past max_consecutive_calls with final_delivery_required -> narrow to delivery tool
    state_grace = ToolLoopState(chat_id=1, times=3, final_delivery_required=True)
    tools2, tool_choice2 = policy.prepare_reentry_tools(
        helper, state_grace, tools=specs, max_consecutive_calls=3
    )
    assert [t["function"]["name"] for t in tools2] == [DELIVERY_TOOL_NAME]
    assert tool_choice2 == "auto"

    # Exhausted grace rounds -> tools=None, tool_choice="none"
    state_done = ToolLoopState(
        chat_id=1,
        times=3 + policy.delivery_grace_rounds,
        final_delivery_required=True,
    )
    tools3, tool_choice3 = policy.prepare_reentry_tools(
        helper, state_done, tools=specs, max_consecutive_calls=3
    )
    assert tools3 is None
    assert tool_choice3 == "none"


def test_handle_synthetic_tool_call_handles_enable_domain_and_ignores_others():
    policy = ToolLoopPolicy()
    helper = SimpleNamespace(
        plugin_manager=SimpleNamespace(filter_allowed_plugins=lambda plugins: list(plugins))
    )
    state = ToolLoopState(chat_id=1)

    assert policy.handle_synthetic_tool_call(
        helper,
        state,
        tool_name="demo.echo",
        arguments="{}",
        tool_call_id="c1",
        canonical_arguments="{}",
    ) is None

    kind, entry = policy.handle_synthetic_tool_call(
        helper,
        state,
        tool_name=ENABLE_DOMAIN_TOOL_NAME,
        arguments='{"domains": ["weather"]}',
        tool_call_id="c2",
        canonical_arguments='{"domains":["weather"]}',
    )
    assert kind == "synthetic"
    assert entry[0] == ENABLE_DOMAIN_TOOL_NAME
    assert "Dynamic tool routing is not active" in entry[2]

    kind_err, entry_err = policy.handle_synthetic_tool_call(
        helper,
        state,
        tool_name=ENABLE_DOMAIN_TOOL_NAME,
        arguments="{bad-json",
        tool_call_id="c3",
        canonical_arguments="{bad-json",
    )
    assert kind_err == "error"
    assert "Invalid arguments" in entry_err[3]


def test_repeated_failure_escalation_respects_skills_agent_mode():
    policy = ToolLoopPolicy()
    skills_helper = SimpleNamespace(
        conversations={1: [{"role": "system", "content": "sys", "mode_key": "skills_agent"}]},
        _mode_from_system_message=lambda msg: {"key": msg.get("mode_key")},
    )
    normal_helper = SimpleNamespace(
        conversations={1: [{"role": "system", "content": "sys", "mode_key": "assistant"}]},
        _mode_from_system_message=lambda msg: {"key": msg.get("mode_key")},
    )
    state = ToolLoopState(chat_id=1)

    extra, req = policy.repeated_failure_escalation(skills_helper, state)
    assert extra == REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION
    assert req is True

    extra2, req2 = policy.repeated_failure_escalation(normal_helper, state)
    assert extra2 == ""
    assert req2 is False


# --- Plugin batch lifecycle hooks --------------------------------------------


@pytest.mark.asyncio
async def test_batch_hooks_dispatch_across_class_map_and_isolate_exceptions(caplog):
    observer = _BatchObserverPlugin()
    instantiated: list[str] = []

    def get_plugin(name: str):
        instantiated.append(name)
        if name == "observer":
            return observer
        if name == "failing_start":
            return _FailingStartPlugin()
        if name == "failing_end":
            return _FailingEndPlugin()
        return _SafePlugin()

    pm = SimpleNamespace(
        plugins={
            "safe": _SafePlugin,
            "observer": _BatchObserverPlugin,
            "failing_start": _FailingStartPlugin,
            "failing_end": _FailingEndPlugin,
        },
        get_plugin=get_plugin,
    )
    helper = SimpleNamespace(plugin_manager=pm)
    state = ToolLoopState(chat_id=10, user_id=42)
    policy = ToolLoopPolicy()

    caplog.set_level(logging.DEBUG, logger="bot.tool_loop_policies")
    contexts = await policy.on_tool_batch_start(helper, state)
    # _SafePlugin does not override batch hooks so it must not be instantiated.
    assert "safe" not in instantiated
    assert [name for name, _p, _c in contexts] == ["failing_end", "observer"]

    await policy.on_tool_batch_end(contexts, [("demo.echo", True)])
    assert observer.events == [
        ("start", 10, 42, None),
        ("end", {"token": "10:42"}, [("demo.echo", True)]),
    ]
    assert "failing_start on_tool_batch_start failed" in caplog.text
    assert "failing_end on_tool_batch_end failed" in caplog.text


@pytest.mark.asyncio
async def test_batch_hooks_skip_disabled_plugin_for_user_without_instantiating():
    observer = _BatchObserverPlugin()
    instantiated: list[str] = []

    def get_plugin(name: str):
        instantiated.append(name)
        return observer

    pm = SimpleNamespace(
        plugins={"observer": _BatchObserverPlugin},
        get_plugin=get_plugin,
        disabled_plugins_for_user=lambda uid: {"observer"} if uid == 42 else set(),
    )
    helper = SimpleNamespace(plugin_manager=pm)
    policy = ToolLoopPolicy()

    contexts_disabled = await policy.on_tool_batch_start(
        helper, ToolLoopState(chat_id=10, user_id=42)
    )
    assert contexts_disabled == []
    assert instantiated == []
    await policy.on_tool_batch_end(contexts_disabled, [("demo.echo", True)])
    assert observer.events == []

    # Different user still runs the hook.
    contexts_enabled = await policy.on_tool_batch_start(
        helper, ToolLoopState(chat_id=10, user_id=99)
    )
    assert len(contexts_enabled) == 1
    assert instantiated == ["observer"]
    await policy.on_tool_batch_end(contexts_enabled, [("demo.echo", True)])
    assert observer.events == [
        ("start", 10, 99, None),
        ("end", {"token": "10:99"}, [("demo.echo", True)]),
    ]


@pytest.mark.asyncio
async def test_batch_hooks_support_duck_typed_end_only_and_start_only_plugins():
    end_events: list[tuple] = []
    start_events: list[tuple] = []

    class _EndOnlyDuckPlugin:
        async def on_tool_batch_end(self, context, tool_outcomes):
            end_events.append((context, list(tool_outcomes)))

    class _StartOnlyDuckPlugin:
        async def on_tool_batch_start(self, *, chat_id, user_id, session_id):
            start_events.append((chat_id, user_id, session_id))
            return "start-only-ctx"

    pm = SimpleNamespace(
        plugins={
            "end_only": _EndOnlyDuckPlugin(),
            "start_only": _StartOnlyDuckPlugin(),
        },
    )
    helper = SimpleNamespace(plugin_manager=pm)
    state = ToolLoopState(chat_id=5, user_id=7)
    policy = ToolLoopPolicy()

    contexts = await policy.on_tool_batch_start(helper, state)
    assert [name for name, _p, _c in contexts] == ["end_only", "start_only"]
    assert contexts[0][2] is None
    assert contexts[1][2] == "start-only-ctx"

    outcomes = [("demo.echo", True)]
    await policy.on_tool_batch_end(contexts, outcomes)
    assert start_events == [(5, 7, None)]
    assert end_events == [(None, outcomes)]


def test_overrides_batch_hooks_ignores_missing_partner_hook():
    from bot.tool_loop_policies import _overrides_batch_hooks

    class _OnlyDefaultStart:
        on_tool_batch_start = Plugin.on_tool_batch_start

    class _OnlyDefaultEnd:
        on_tool_batch_end = Plugin.on_tool_batch_end

    assert _overrides_batch_hooks(_OnlyDefaultStart) is False
    assert _overrides_batch_hooks(_OnlyDefaultEnd) is False
    assert _overrides_batch_hooks(_OnlyDefaultStart()) is False
    assert _overrides_batch_hooks(_OnlyDefaultEnd()) is False


@pytest.mark.asyncio
async def test_agent_tools_batch_hooks_collapse_outcomes_and_ignore_planner():
    plugin = AgentToolsPlugin()
    plugin._current_in_progress_task_id = lambda _scope: "T1"

    ctx = await plugin.on_tool_batch_start(chat_id=7, user_id=9, session_id=None)
    assert ctx is not None
    scope, task_id = ctx
    assert task_id == "T1"

    # Planner-only batch should not touch streaks.
    await plugin.on_tool_batch_end(ctx, [(MANAGE_PLAN_TOOL_NAME, False)])
    assert scope not in plugin._tool_error_streaks

    # Two failing exec batches trigger replan.
    await plugin.on_tool_batch_end(ctx, [("demo.a", False), ("demo.b", False)])
    assert plugin._tool_error_streaks[scope] == {"task_id": "T1", "count": 1}
    await plugin.on_tool_batch_end(ctx, [("demo.a", False)])
    assert scope not in plugin._tool_error_streaks
    assert plugin._pending_replan[scope] == {"reason": "errors", "task_id": "T1"}


# --- Custom policy injection into handle_function_call -----------------------


@pytest.mark.asyncio
async def test_custom_policy_injected_into_handle_function_call():
    events: list[str] = []

    class _CustomPolicy(ToolLoopPolicy):
        def check_pre_execution(self, helper, state, *, tool_name, args, log=None):
            events.append(f"pre:{tool_name}")
            if tool_name == "demo.blocked":
                return {"error": "blocked by custom policy"}
            return None

        async def on_tool_batch_start(self, helper, state, *, log=None):
            events.append("batch_start")
            return []

        async def on_tool_batch_end(self, contexts, tool_outcomes, *, log=None):
            events.append(f"batch_end:{tool_outcomes}")

    pm = SimpleNamespace(
        plugins={},
        filter_allowed_plugins=lambda allowed: allowed,
        is_function_allowed=lambda name, allowed: True,
        get_functions_specs=lambda helper, model, allowed: [],
        call_function=AsyncMock(return_value='{"ok": true}'),
    )
    history: list[dict] = []
    final_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content="done"), finish_reason="stop")],
        usage=SimpleNamespace(total_tokens=5),
    )
    helper = SimpleNamespace(
        plugin_manager=pm,
        config={"functions_max_consecutive_calls": 3},
        db=SimpleNamespace(
            list_user_sessions_async=AsyncMock(return_value=[]),
        ),
        get_current_model_async=AsyncMock(return_value="gpt-test"),
        get_max_tokens=lambda model, pct, chat_id: 1000,
        _mutable_history=lambda chat_id: history,
        _add_function_call_to_history=lambda **kwargs: history.append(kwargs),
        _apply_before_chat_request_mutators=AsyncMock(return_value=[]),
        chat_completion=AsyncMock(return_value=final_response),
    )
    initial_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="c1",
                            function=SimpleNamespace(name="demo.blocked", arguments="{}"),
                        ),
                        SimpleNamespace(
                            id="c2",
                            function=SimpleNamespace(name="demo.allowed", arguments="{}"),
                        ),
                    ],
                    content=None,
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(total_tokens=10),
    )

    resp, tools_used = await handle_function_call(
        helper,
        chat_id=1,
        response=initial_response,
        policy=_CustomPolicy(),
    )

    assert resp is final_response
    assert set(tools_used) == {"demo.blocked", "demo.allowed"}
    assert pm.call_function.await_count == 1
    assert pm.call_function.await_args.args[0] == "demo.allowed"
    assert events == [
        "pre:demo.blocked",
        "pre:demo.allowed",
        "batch_start",
        "batch_end:[('demo.allowed', True), ('demo.blocked', False)]",
    ]


# --- Промежуточная картинка в многошаговой задаче -----------------------------


def _routed(active_plugins):
    return ToolRoutingState(
        routed=True, active_plugins=list(active_plugins), full_allowed_plugins=list(active_plugins)
    )


def test_routed_task_defers_direct_results_only_with_delivery_plugin():
    pm = SimpleNamespace(
        is_function_allowed=lambda name, allowed: name.split(".")[0] in allowed or "All" in allowed
    )
    helper = SimpleNamespace(plugin_manager=pm)

    def deferred(routing):
        return DEFAULT_TOOL_LOOP_POLICY.should_defer_direct_results(
            helper,
            mode_defers_direct_results=False,
            tool_calls=[{"name": "stable_diffusion.stable_diffusion"}],
            tools_used=(),
            allowed_plugins=["All"],
            tool_routing=routing,
        )

    assert deferred(_routed(["stable_diffusion", "agent_tools"])) is True
    # Простая просьба «нарисуй»: картинка уходит сразу, как раньше
    assert deferred(_routed(["stable_diffusion"])) is False
    assert deferred(None) is False
