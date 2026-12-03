from __future__ import annotations

from types import SimpleNamespace

import pytest

from bot.plugins.agent_tools import AgentToolsPlugin
from bot.tool_loop_policies import (
    DELIVERY_TOOL_NAME,
    MANAGE_PLAN_TOOL_NAME,
    SKILL_TOOL_NAMES,
    ToolLoopPolicy,
)


@pytest.mark.parametrize("name", sorted(SKILL_TOOL_NAMES))
def test_skill_tool_does_not_activate_agent_delivery_workflow(name):
    policy = ToolLoopPolicy()
    assert policy.agent_delivery_workflow_active([{"name": name}], ()) is False
    assert policy.agent_delivery_workflow_active([], (name,)) is False


@pytest.mark.parametrize(
    "name",
    [
        "manage_plan_tasks",
        "ask_telegram_user",
        "run_subagents",
        "manage_goal_runs",
        "update_working_checkpoint",
    ],
)
def test_agent_tool_activates_agent_delivery_workflow(name):
    policy = ToolLoopPolicy()
    full = f"agent_tools.{name}"
    assert policy.agent_delivery_workflow_active([{"name": full}], ()) is True
    assert policy.agent_delivery_workflow_active([], (full,)) is True


def test_delivery_and_foreign_tools_do_not_activate_agent_delivery_workflow():
    policy = ToolLoopPolicy()
    assert policy.agent_delivery_workflow_active([{"name": DELIVERY_TOOL_NAME}], ()) is False
    assert policy.agent_delivery_workflow_active([{"name": "demo.echo"}], ()) is False


def test_mixed_skill_and_plan_tool_activates_agent_delivery_workflow():
    policy = ToolLoopPolicy()
    skill = sorted(SKILL_TOOL_NAMES)[0]
    assert policy.agent_delivery_workflow_active(
        [{"name": skill}], (MANAGE_PLAN_TOOL_NAME,)
    ) is True


def test_should_defer_direct_results_ignores_skill_tools():
    policy = ToolLoopPolicy()
    helper = SimpleNamespace(
        plugin_manager=SimpleNamespace(is_function_allowed=lambda name, allowed: True)
    )
    skill = "agent_tools.get_skill"

    def defer(name, mode_defers=False):
        return policy.should_defer_direct_results(
            helper,
            mode_defers_direct_results=mode_defers,
            tool_calls=[{"name": name}],
            tools_used=(),
            allowed_plugins=["All"],
        )

    assert defer(skill) is False
    assert defer(MANAGE_PLAN_TOOL_NAME) is True
    assert defer(skill, mode_defers=True) is True


def test_skill_tool_names_match_agent_tools_spec():
    from bot.plugins.agent_tools.skills_mixin import SKILL_TOOL_NAMES as MIXIN_NAMES

    plugin = AgentToolsPlugin()
    skill_specs = {s["name"] for s in plugin._get_skill_specs()}
    agent_specs = {s["name"] for s in plugin._get_agent_specs()}
    assert all(n.startswith("agent_tools.") for n in SKILL_TOOL_NAMES)
    full = {n.split(".", 1)[1] for n in SKILL_TOOL_NAMES}
    assert full == skill_specs == set(MIXIN_NAMES)
    assert not (full & agent_specs)
    assert {s["name"] for s in plugin.get_spec()} == skill_specs | agent_specs
