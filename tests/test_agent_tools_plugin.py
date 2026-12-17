import asyncio
import importlib.util
import importlib.machinery
import json
import logging
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

if importlib.util.find_spec("markdown2") is None:
    _markdown2 = types.ModuleType("markdown2")
    _markdown2.__spec__ = importlib.machinery.ModuleSpec("markdown2", loader=None)
    _markdown2.markdown = lambda text, *args, **kwargs: text
    sys.modules["markdown2"] = _markdown2

from bot.ai_events import AIToolCall
from bot.plugin_manager import PluginManager
from bot.i18n import localized_text
from bot.model_constants import MAX_OUTPUT_TOKENS
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.request_context import RequestContext


PLAN_CONTRACT = {
    "goal": "Complete the plan",
    "success_criteria": ["Tasks are closed"],
    "verification": ["Checked final state"],
}


class FakeBot:
    def __init__(self):
        self.messages = []
        self.markup_edits = []
        self.posts = []

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)
        return SimpleNamespace(message_id=len(self.messages))

    async def _post(self, endpoint, data=None, **kwargs):
        self.posts.append((endpoint, data, kwargs))
        return SimpleNamespace(message_id=len(self.posts))

    async def edit_message_reply_markup(self, **kwargs):
        self.markup_edits.append(kwargs)


class FakeCompletions:
    def __init__(self, tool_calls=None):
        self.calls = []
        if tool_calls is None:
            tool_calls = [
                SimpleNamespace(
                    id="tool_1",
                    function=SimpleNamespace(
                        name="agent_tools.list_skills",
                        arguments="{}",
                    ),
                )
            ]
        self.tool_calls = tool_calls

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("tools") and not any(message.get("role") == "tool" for message in kwargs["messages"]):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=self.tool_calls,
                        )
                    )
                ]
            )
        content = kwargs["messages"][-1]["content"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=f"done: {content.splitlines()[0]}", tool_calls=None)
                )
            ]
        )


class FakePluginManager:
    def __init__(self):
        self.calls = []

    def get_functions_specs(self, helper, model_to_use, allowed_plugins):
        return [
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.list_skills",
                    "description": "list skills",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.get_skill",
                    "description": "get skill",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.find_installable_skills",
                    "description": "find installable skills",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.install_skill",
                    "description": "install skill",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.create_skill",
                    "description": "create skill",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.update_skill_progress",
                    "description": "update skill progress",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.deactivate_skill",
                    "description": "deactivate skill",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.deliver_to_user",
                    "description": "final delivery",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.manage_plan_tasks",
                    "description": "manage parent plan",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.run_subagents",
                    "description": "nested subagents",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.run_skill_agent",
                    "description": "nested skill agent",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.calls.append((function_name, json.loads(arguments)))
        return json.dumps({"success": True, "skills": ["demo"]}, ensure_ascii=False)

    def get_subagent_function_specs(
        self,
        helper,
        model_to_use,
        parent_allowed_plugins=None,
        blocked_function_names=None,
    ):
        blocked = set(blocked_function_names or ())
        allowed = parent_allowed_plugins or []
        specs = self.get_functions_specs(helper, model_to_use, allowed) if allowed else []
        filtered = []
        names = set()
        for tool in specs or []:
            name = (tool.get("function") or {}).get("name")
            if not name or name in blocked or (allowed != ["All"] and name.split(".")[0] not in allowed):
                continue
            filtered.append(tool)
            names.add(name)
        return filtered, names


class FakeSkillsPlugin:
    def __init__(self):
        self.available_skills = {
            "powerpoint": {
                "name": "PowerPoint",
                "description": "Create, read, edit, and visually QA PowerPoint presentations.",
            }
        }
        self.active_skills = {
            "chat:10": {
                "powerpoint": {
                    "current_step": 2,
                    "context": {"stage": "planning", "deck": "quarterly review"},
                }
            }
        }

    def _disabled_skills_for_user(self, helper, user_id):
        return set()


class SkillAwarePluginManager(FakePluginManager):
    def __init__(self, skills_plugin):
        super().__init__()
        self.skills_plugin = skills_plugin

    def get_plugin(self, plugin_name):
        if plugin_name == "skills":
            return self.skills_plugin
        raise KeyError(plugin_name)


class FakeLLMHelper:
    def __init__(
        self,
        completions=None,
        plugin_manager=None,
        model_name="llmgateway/high",
        model_choices=None,
    ):
        self.completions = completions or FakeCompletions()
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=self.completions))
        self.plugin_manager = plugin_manager or FakePluginManager()
        self.model_name = model_name
        self.config = {
            "model": model_name,
            "model_choices": list(model_choices or [model_name]),
        }

    def get_current_model(self, user_id, session_id=None):
        return self.model_name

    def get_model_choices(self):
        return list(self.config["model_choices"])

    def get_output_max_tokens(self):
        return MAX_OUTPUT_TOKENS

    async def chat_completion(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)

    async def resolve_allowed_plugins(self, chat_id, session_id=None, user_id=None):
        return ["All"]


class FakeBackgroundHelper(FakeLLMHelper):
    def __init__(self):
        super().__init__()
        self.requests = []

    async def get_chat_response(self, **kwargs):
        self.requests.append(kwargs)
        return "background done", 11


class FakeGoalRunHelper:
    def __init__(self, db, response):
        self.db = db
        self.user_id = 42
        self.response = response
        self.requests = []

    async def get_chat_response(self, **kwargs):
        self.requests.append(kwargs)
        return self.response, 7


class ParallelToolPluginManager(FakePluginManager):
    def __init__(self):
        super().__init__()
        self.running = 0
        self.overlapped = False

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.running += 1
        if self.running > 1:
            self.overlapped = True
        try:
            await asyncio.sleep(0.01)
            self.calls.append((function_name, json.loads(arguments)))
            return json.dumps({"success": True}, ensure_ascii=False)
        finally:
            self.running -= 1


class TerminalOnlyPluginManager(FakePluginManager):
    def get_functions_specs(self, helper, model_to_use, allowed_plugins):
        return [
            {
                "type": "function",
                "function": {
                    "name": "terminal.terminal",
                    "description": "execute shell command",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.calls.append((function_name, json.loads(arguments)))
        return json.dumps({"success": True, "output": "/tmp/pptx-work-XXXXXX"}, ensure_ascii=False)


class CancellingPluginManager(FakePluginManager):
    async def call_function(self, function_name, helper, arguments, request_context=None):
        raise asyncio.CancelledError()


class SlowFakeCompletions(FakeCompletions):
    async def create(self, **kwargs):
        await asyncio.sleep(0.01)
        return await super().create(**kwargs)


class RepeatingToolCompletions:
    def __init__(self):
        self.calls = []
        self.tool_call = SimpleNamespace(
            id="repeat_tool",
            function=SimpleNamespace(
                name="terminal.terminal",
                arguments=json.dumps({
                    "cmd": "mkdir -p /tmp/pptx-work-XXXXXX && ls -d /tmp/pptx-work-* | head -1"
                }),
            ),
        )

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, tool_calls=[self.tool_call])
                )
            ]
        )


class SequencedToolCompletions:
    """Returns one tool_call per round from ``stages``, then a final text answer."""

    def __init__(self, stages):
        self.calls = []
        self.stages = stages

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        round_index = sum(1 for message in kwargs["messages"] if message.get("role") == "tool")
        if round_index < len(self.stages):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=None, tool_calls=[self.stages[round_index]])
                    )
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="final answer", tool_calls=None))]
        )


class DangerousAfterUntrustedPluginManager(FakePluginManager):
    def get_functions_specs(self, helper, model_to_use, allowed_plugins):
        return [
            {
                "type": "function",
                "function": {
                    "name": "agent_tools.list_skills",
                    "description": "list skills",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "terminal.terminal",
                    "description": "execute shell command",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    def get_plugin(self, plugin_name):
        if plugin_name == "agent_tools":
            return SimpleNamespace(returns_untrusted_content=True)
        if plugin_name == "terminal":
            return SimpleNamespace(returns_untrusted_content=False)
        raise KeyError(plugin_name)

    async def call_function(self, function_name, helper, arguments, request_context=None):
        self.calls.append((function_name, json.loads(arguments)))
        return json.dumps({"success": True}, ensure_ascii=False)


class FakeMessage:
    def __init__(self, chat_id: int, text: str, user_id: int = 42):
        self.chat = SimpleNamespace(id=chat_id)
        self.from_user = SimpleNamespace(id=user_id)
        self.text = text
        self.replies = []

    async def reply_text(self, text: str):
        self.replies.append(text)


def _db_backed_agent_plugin(tmp_path, db):
    from bot.plugins.db_handle import DbHandle
    helper = SimpleNamespace(user_id=42, db=db)
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(db))
    return plugin, helper


def test_agent_tools_registers_specs_and_handlers():
    pm = PluginManager(config={"plugins": ["agent_tools"]})

    specs = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["agent_tools"])
    names = {spec["function"]["name"] for spec in specs}
    assert names == {
        "agent_tools_manage_plan_tasks",
        "agent_tools_update_working_checkpoint",
        "agent_tools_ask_telegram_user",
        "agent_tools_cancel_pending_question",
        "agent_tools_run_subagents",
        "agent_tools_manage_subagents",
        "agent_tools_deliver_to_user",
        "agent_tools_manage_goal_runs",
        "agent_tools_report_environment_issue",
        "agent_tools_list_skills",
        "agent_tools_get_skill",
        "agent_tools_get_skill_reference",
        "agent_tools_get_skill_resource",
        "agent_tools_activate_skill",
        "agent_tools_update_skill_progress",
        "agent_tools_deactivate_skill",
        "agent_tools_get_skill_status",
        "agent_tools_list_active_skills",
        "agent_tools_find_installable_skills",
        "agent_tools_install_skill",
        "agent_tools_create_skill",
        "agent_tools_run_skill_agent",
        "agent_tools_record_skill_reflection",
    }
    assert pm.to_canonical_function_name("agent_tools_manage_plan_tasks") == "agent_tools.manage_plan_tasks"
    ask_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_ask_telegram_user")
    assert ask_spec["parameters"]["required"] == ["question"]
    assert "minItems" not in ask_spec["parameters"]["properties"]["options"]
    assert ask_spec["parameters"]["properties"]["options"]["maxItems"] == 6
    assert "timeout_seconds" not in ask_spec["parameters"]["properties"]
    run_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_run_subagents")
    subagent_model = run_spec["parameters"]["properties"]["subagents"]["items"]["properties"]["model"]
    assert "enum" not in subagent_model
    plan_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_manage_plan_tasks")
    assert "more than two steps" in plan_spec["description"]
    task_props = plan_spec["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert "depends_on" in task_props
    definition_spec = plan_spec["parameters"]["properties"]["definition_of_done"]
    assert definition_spec["required"] == ["goal", "success_criteria", "verification"]
    assert definition_spec["properties"]["success_criteria"]["minItems"] == 1
    assert definition_spec["properties"]["verification"]["minItems"] == 1
    deliver_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_deliver_to_user")
    deliver_props = deliver_spec["parameters"]["properties"]
    assert deliver_props["status"]["enum"] == ["completed", "blocked"]
    assert "verification_summary" in deliver_props
    assert "blocked_reason" in deliver_props
    checkpoint_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_update_working_checkpoint")
    assert checkpoint_spec["parameters"]["properties"]["action"]["enum"] == ["update", "list", "clear"]
    goal_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_manage_goal_runs")
    assert goal_spec["parameters"]["properties"]["action"]["enum"] == ["start", "list", "status", "cancel", "clear"]
    limit_props = goal_spec["parameters"]["properties"]["limits"]["properties"]
    assert set(limit_props) == {"max_runtime_seconds", "token_budget"}
    run_subagents_spec = next(spec["function"] for spec in specs if spec["function"]["name"] == "agent_tools_run_subagents")
    assert "map_reduce" in run_subagents_spec["parameters"]["properties"]
    worker_props = run_subagents_spec["parameters"]["properties"]["subagents"]["items"]["properties"]
    assert "map_key" in worker_props
    assert "expected_output" in worker_props

    commands = pm.get_plugin_commands()
    assert any(command.get("command") == "background" for command in commands)
    assert any(command.get("callback_pattern") == "^agentask:" for command in commands)
    assert pm.get_message_handlers() == []


def test_agent_tools_preserves_full_option_text():
    plugin = AgentToolsPlugin()
    long_option = "A" * 120

    assert plugin._normalize_options([long_option]) == [long_option]


def test_agent_tools_has_no_repo_local_runtime_files_by_default():
    plugin = AgentToolsPlugin()

    assert plugin.background_jobs_file is None
    assert not Path("bot/plugins/agent_pending_questions.json").exists()
    assert not Path("bot/plugins/agent_background_jobs.json").exists()


@pytest.mark.asyncio
async def test_agent_tools_plan_scope_locks_are_bounded():
    plugin = AgentToolsPlugin()
    plugin.PLAN_SCOPE_LOCKS_MAX = 3

    for index in range(10):
        plugin._get_plan_scope_lock(f"chat:{index}")

    assert len(plugin._plan_scope_locks) <= 3
    assert list(plugin._plan_scope_locks) == ["chat:7", "chat:8", "chat:9"]


@pytest.mark.asyncio
async def test_agent_tools_plan_scope_lock_eviction_preserves_locked_scope():
    plugin = AgentToolsPlugin()
    plugin.PLAN_SCOPE_LOCKS_MAX = 2
    locked = plugin._get_plan_scope_lock("chat:locked")
    await locked.acquire()

    try:
        for index in range(3):
            plugin._get_plan_scope_lock(f"chat:{index}")

        assert "chat:locked" in plugin._plan_scope_locks
        assert len(plugin._plan_scope_locks) <= 2
    finally:
        locked.release()

    plugin._get_plan_scope_lock("chat:after-release")

    assert "chat:locked" not in plugin._plan_scope_locks
    assert len(plugin._plan_scope_locks) <= 2


def test_subagent_prompt_declares_local_skill_flow():
    prompt = Path("bot/prompts/subagent_system.md").read_text(encoding="utf-8")

    assert "agent_tools.list_skills" in prompt
    assert "agent_tools.get_skill" in prompt
    assert "agent_tools.activate_skill" in prompt
    assert "Do not search installable skills" in prompt


@pytest.mark.asyncio
async def test_manage_plan_tasks_tracks_progress(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done={
            "goal": "Improve agent planning",
            "success_criteria": ["Plan persists"],
            "verification": ["Run focused tests"],
            "constraints": ["Keep tool names stable"],
        },
        tasks=[
            {"id": "T1", "content": "Inspect implementation", "status": "completed"},
            {"id": "T2", "content": "Add Telegram ask tool", "status": "in_progress", "depends_on": ["T1"]},
        ],
    )

    assert added["success"] is True
    assert added["plan_tasks"]["progress"] == {"total": 2, "closed": 1, "open": 1}
    assert added["plan_tasks"]["definition_of_done"]["goal"] == "Improve agent planning"
    assert added["plan_tasks"]["tasks"][1]["depends_on"] == ["T1"]

    updated = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="update",
        tasks=[{"id": "T2", "status": "completed"}],
    )

    assert updated["success"] is True
    assert updated["plan_tasks"]["progress"] == {"total": 2, "closed": 2, "open": 0}

    cleared = await plugin.execute("manage_plan_tasks", helper, chat_id=10, action="clear")
    assert cleared["success"] is True
    assert cleared["plan_tasks"]["tasks"] == []


@pytest.mark.asyncio
async def test_manage_plan_tasks_trusts_request_context_over_model_args(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    request_context = RequestContext(
        chat_id=10,
        user_id=42,
        message_id=1,
        request_id="10_1",
    )

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        request_context=request_context,
        chat_id=999,
        user_id=999,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[{"id": "T1", "content": "Use trusted scope", "status": "pending"}],
    )

    assert result["success"] is True
    trusted = await plugin.execute(
        "manage_plan_tasks", helper, chat_id=10, user_id=42, action="list"
    )
    spoofed = await plugin.execute(
        "manage_plan_tasks", helper, chat_id=999, user_id=999, action="list"
    )
    assert [task["id"] for task in trusted["plan_tasks"]["tasks"]] == ["T1"]
    assert spoofed["plan_tasks"]["tasks"] == []


@pytest.mark.asyncio
async def test_manage_plan_tasks_clear_removes_contract_checkpoint_and_runtime(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[{"id": "T1", "content": "Do work", "status": "completed"}],
    )
    await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="update",
        summary="halfway",
    )
    scope = "chat:10"
    plugin._pending_verify[scope] = {"task_id": "T1"}
    plugin._pending_replan[scope] = {"reason": "blocked", "task_id": "T1"}
    plugin._tool_error_streaks[scope] = {"task_id": "T1", "count": 2}

    cleared = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="clear",
    )
    listed = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="list",
    )
    checkpoint = await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="list",
    )

    assert cleared["success"] is True
    assert cleared["plan_tasks"]["changed"] is True
    assert listed["plan_tasks"]["tasks"] == []
    assert listed["plan_tasks"]["definition_of_done"] is None
    assert checkpoint["working_checkpoint"]["checkpoint"] is None
    assert scope not in plugin._pending_verify
    assert scope not in plugin._pending_replan
    assert scope not in plugin._tool_error_streaks


@pytest.mark.asyncio
async def test_update_working_checkpoint_persists_lists_and_clears(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    updated = await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="update",
        summary="Inspected implementation",
        current_task_id="T1",
        next_step="Run focused tests",
        evidence=["bot/plugins/agent_tools.py:1"],
        blockers=["none"],
        files_touched=["bot/plugins/agent_tools.py"],
        verification_status="pending pytest",
    )

    assert updated["success"] is True
    checkpoint = updated["working_checkpoint"]["checkpoint"]
    assert checkpoint["summary"] == "Inspected implementation"
    assert checkpoint["evidence"] == ["bot/plugins/agent_tools.py:1"]

    listed = await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="list",
    )
    assert listed["working_checkpoint"]["checkpoint"]["next_step"] == "Run focused tests"

    cleared = await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="clear",
    )
    assert cleared["working_checkpoint"]["changed"] is True
    assert cleared["working_checkpoint"]["checkpoint"] is None


@pytest.mark.asyncio
async def test_update_working_checkpoint_rejects_empty_update(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    result = await plugin.execute(
        "update_working_checkpoint",
        helper,
        chat_id=10,
        user_id=42,
        action="update",
    )

    assert result["success"] is False
    assert "requires at least one content field" in result["error"]


@pytest.mark.asyncio
async def test_manage_goal_runs_starts_lists_and_cancels(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    started = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="start",
        prompt="Investigate a long task",
        definition_of_done={
            "goal": "Investigate",
            "success_criteria": ["Result is recorded"],
            "verification": ["Status can be listed"],
        },
        limits={"max_runtime_seconds": 120, "token_budget": 1000},
    )

    assert started["success"] is True
    run_id = started["goal_run"]["run_id"]
    assert started["goal_run"]["limits"]["max_runtime_seconds"] == 120

    listed = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="list",
    )
    assert listed["goal_runs"][0]["run_id"] == run_id

    cancelled = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="cancel",
        run_id=run_id,
    )
    assert cancelled["success"] is True
    status = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="status",
        run_id=run_id,
    )
    assert status["goal_run"]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_goal_run_preserves_blocked_direct_result_status(tmp_path, agent_db):
    plugin, _helper = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(
        agent_db,
        {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "status": "blocked",
                "value": "Blocked on missing input.",
            }
        },
    )
    plugin.openai = helper
    started = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="start",
        prompt="Investigate a long task",
        definition_of_done={
            "goal": "Investigate",
            "success_criteria": ["Result is recorded"],
            "verification": ["Status can be listed"],
        },
    )

    await plugin._run_goal_run(SimpleNamespace(bot=None), started["goal_run"]["run_id"])

    status = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="status",
        run_id=started["goal_run"]["run_id"],
    )
    assert status["goal_run"]["status"] == "blocked"


@pytest.mark.asyncio
async def test_goal_run_is_claimed_once_under_concurrent_workers(tmp_path, agent_db):
    plugin, _helper = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "goal done")
    plugin.openai = helper
    started = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="start",
        prompt="Investigate a long task",
        definition_of_done={
            "goal": "Investigate",
            "success_criteria": ["Result is recorded"],
            "verification": ["Status can be listed"],
        },
    )

    await asyncio.gather(
        plugin._run_goal_run(SimpleNamespace(bot=None), started["goal_run"]["run_id"]),
        plugin._run_goal_run(SimpleNamespace(bot=None), started["goal_run"]["run_id"]),
    )

    assert len(helper.requests) == 1


@pytest.mark.asyncio
async def test_goal_run_cancel_running_does_not_report_queued_cancelled(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    started = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="start",
        prompt="Investigate a long task",
        definition_of_done={
            "goal": "Investigate",
            "success_criteria": ["Result is recorded"],
            "verification": ["Status can be listed"],
        },
    )
    run_id = started["goal_run"]["run_id"]
    await plugin.db_handle.execute(
        "UPDATE agent_goal_runs SET status = 'running' WHERE run_id = ?",
        (run_id,),
    )

    cancelled = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="cancel",
        run_id=run_id,
    )

    status = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="status",
        run_id=run_id,
    )
    assert cancelled["success"] is True
    assert "cancellation requested" in cancelled["output"]
    assert status["goal_run"]["status"] == "cancelling"


@pytest.mark.asyncio
async def test_goal_runs_tick_marks_orphaned_running_runs_interrupted(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    started = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="start",
        prompt="Investigate a long task",
        definition_of_done={
            "goal": "Investigate",
            "success_criteria": ["Result is recorded"],
            "verification": ["Status can be listed"],
        },
    )
    run_id = started["goal_run"]["run_id"]
    await plugin.db_handle.execute(
        "UPDATE agent_goal_runs SET status = 'running' WHERE run_id = ?",
        (run_id,),
    )

    await plugin._goal_runs_tick(application=None)

    status = await plugin.execute(
        "manage_goal_runs",
        helper,
        chat_id=10,
        user_id=42,
        action="status",
        run_id=run_id,
    )
    assert status["goal_run"]["status"] == "interrupted"


@pytest.mark.asyncio
async def test_manage_plan_tasks_requires_complete_definition_of_done(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        tasks=[{"id": "T1", "content": "Do work"}],
    )

    assert result["success"] is False
    assert "definition_of_done" in result["error"]
    assert result["retryable"] is True
    assert result["required_definition_of_done"]["goal"]
    assert result["tasks_to_retry"] == [{"id": "T1", "content": "Do work"}]


@pytest.mark.asyncio
async def test_manage_plan_tasks_persists_dag_and_contract_in_database(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done={
            "goal": "Ship SQLite planning",
            "success_criteria": ["DAG is persisted"],
            "verification": ["Reload plugin and list plan"],
        },
        tasks=[
            {"id": "T1", "content": "Add schema", "status": "completed"},
            {"id": "T2", "content": "Wire plugin", "status": "pending", "depends_on": ["T1"]},
        ],
    )
    assert added["success"] is True

    reloaded = AgentToolsPlugin()
    reloaded.initialize(openai=helper, storage_root=str(tmp_path))
    listed = await reloaded.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="list",
    )

    assert listed["plan_tasks"]["definition_of_done"]["goal"] == "Ship SQLite planning"
    assert listed["plan_tasks"]["tasks"][1]["depends_on"] == ["T1"]


@pytest.mark.asyncio
async def test_deliver_to_user_requires_closed_plan_and_verification(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done={
            "goal": "Ship result",
            "success_criteria": ["Task complete"],
            "verification": ["Checked output"],
        },
        tasks=[{"id": "T1", "content": "Do work", "status": "pending"}],
    )

    open_result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        text="done",
        status="completed",
    )
    assert open_result["success"] is False
    assert "still open" in open_result["error"]

    await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="update",
        tasks=[{"id": "T1", "status": "completed"}],
    )
    missing_verification = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        text="done",
        status="completed",
    )
    assert missing_verification["success"] is False
    assert "verification_summary" in missing_verification["error"]

    delivered = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        text="done",
        status="completed",
        verification_summary="Checked output",
    )
    assert delivered["success"] is True
    assert delivered["direct_result"]["status"] == "completed"


@pytest.mark.asyncio
async def test_manage_plan_tasks_requires_database(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace(user_id=42)

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="list",
    )

    assert result["success"] is False
    assert "requires database" in result["error"]


@pytest.mark.asyncio
async def test_manage_plan_tasks_rejects_open_dependency(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "Inspect", "status": "pending"},
            {"id": "T2", "content": "Implement", "status": "in_progress", "depends_on": ["T1"]},
        ],
    )

    assert result["success"] is False
    assert "dependencies are still open" in result["error"]


@pytest.mark.asyncio
async def test_manage_plan_tasks_rejects_dependency_cycle(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "One", "status": "pending", "depends_on": ["T2"]},
            {"id": "T2", "content": "Two", "status": "pending", "depends_on": ["T1"]},
        ],
    )

    assert result["success"] is False
    assert "dependency cycle" in result["error"]


@pytest.mark.asyncio
async def test_clear_plan_tasks_removes_open_plan(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[{"id": "T1", "content": "Create presentation", "status": "in_progress"}],
    )
    assert added["success"] is True

    assert plugin.clear_plan_tasks(chat_id=10, user_id=42) is True
    assert plugin.get_plan_tasks(chat_id=10, user_id=42) == []
    assert plugin.clear_plan_tasks(chat_id=10, user_id=42) is False


@pytest.mark.asyncio
async def test_clear_terminal_plan_tasks_preserves_open_plan(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[{"id": "T1", "content": "Create presentation", "status": "in_progress"}],
    )
    assert added["success"] is True

    assert plugin.clear_terminal_plan_tasks(chat_id=10, user_id=42) is False
    assert plugin.get_plan_tasks(chat_id=10, user_id=42) == [
        {"id": "T1", "content": "Create presentation", "status": "in_progress", "depends_on": []}
    ]


@pytest.mark.asyncio
async def test_clear_terminal_plan_tasks_removes_closed_plan(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[{"id": "T1", "content": "Create presentation", "status": "completed"}],
    )
    assert added["success"] is True

    assert plugin.clear_terminal_plan_tasks(chat_id=10, user_id=42) is True
    assert plugin.get_plan_tasks(chat_id=10, user_id=42) == []


@pytest.mark.asyncio
async def test_get_plan_tasks_matches_tasks_response_snapshot(tmp_path, agent_db):
    """T12d D2: get_plan_tasks() and manage_plan_tasks(action="list")'s
    plan_tasks.tasks both build their snapshot via _task_public_view, so for
    the same stored task set they must produce the same list of dicts."""
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "Collect recipes", "status": "completed"},
            {"id": "T2", "content": "Create presentation", "status": "in_progress", "depends_on": ["T1"]},
        ],
    )
    assert added["success"] is True

    listed = await plugin.execute("manage_plan_tasks", helper, chat_id=10, user_id=42, action="list")
    assert listed["plan_tasks"]["tasks"] == plugin.get_plan_tasks(chat_id=10, user_id=42)


@pytest.mark.asyncio
async def test_manage_plan_tasks_rejects_multiple_in_progress(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "Collect recipes", "status": "in_progress"},
            {"id": "T2", "content": "Create presentation", "status": "in_progress"},
        ],
    )

    assert result["success"] is False
    assert "Only one plan task may be in_progress" in result["error"]
    assert plugin.get_plan_tasks(chat_id=10) == []


@pytest.mark.asyncio
async def test_manage_plan_tasks_rejects_in_progress_when_earlier_tasks_are_open(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "Collect recipes", "status": "completed"},
            {"id": "T2", "content": "Generate images", "status": "pending"},
            {"id": "T3", "content": "Create presentation", "status": "pending"},
        ],
    )
    assert added["success"] is True

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        tasks=[{"id": "T4", "content": "Send file to user", "status": "in_progress"}],
    )

    assert result["success"] is False
    assert "earlier tasks are still open" in result["error"]
    assert [task["id"] for task in plugin.get_plan_tasks(chat_id=10)] == ["T1", "T2", "T3"]


@pytest.mark.asyncio
async def test_manage_plan_tasks_rejects_duplicate_delivery_task(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "Collect recipes", "status": "completed"},
            {"id": "T2", "content": "Create presentation", "status": "completed"},
            {"id": "T3", "content": "Check and deliver presentation to user", "status": "pending"},
        ],
    )
    assert added["success"] is True

    result = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        action="add",
        tasks=[{"id": "T4", "content": "Send file to user", "status": "pending"}],
    )

    assert result["success"] is False
    assert "duplicate delivery task" in result["error"]
    assert [task["id"] for task in plugin.get_plan_tasks(chat_id=10)] == ["T1", "T2", "T3"]


@pytest.mark.asyncio
async def test_run_subagents_runs_tool_capable_workers(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        shared_context="Shared facts",
        subagents=[
            {"id": "a1", "role": "reviewer", "task": "Check assumptions"},
            {"id": "a2", "role": "tester", "task": "Find test cases", "context": "Focus on files"},
        ],
    )

    assert result["success"] is True
    assert [item["id"] for item in result["subagents"]] == ["a1", "a2"]
    assert [item["status"] for item in result["subagents"]] == ["completed", "completed"]
    assert len(helper.completions.calls) == 4
    assert all(call["model"] == "llmgateway/high" for call in helper.completions.calls)
    assert all(call["max_tokens"] == MAX_OUTPUT_TOKENS for call in helper.completions.calls)
    tool_names = {
        tool["function"]["name"]
        for call in helper.completions.calls
        for tool in call.get("tools", [])
    }
    assert "agent_tools.list_skills" in tool_names
    assert "agent_tools.manage_plan_tasks" not in tool_names
    assert "agent_tools.deliver_to_user" not in tool_names
    assert "agent_tools.run_subagents" not in tool_names
    assert "agent_tools.find_installable_skills" not in tool_names
    assert "agent_tools.install_skill" not in tool_names
    assert "agent_tools.create_skill" not in tool_names
    assert "agent_tools.run_skill_agent" not in tool_names
    assert "agent_tools.update_skill_progress" not in tool_names
    assert "agent_tools.deactivate_skill" not in tool_names
    assert [call[0] for call in helper.plugin_manager.calls] == ["agent_tools.list_skills", "agent_tools.list_skills"]
    assert any(
        "Shared facts" in message["content"]
        for message in helper.completions.calls[0]["messages"]
        if message.get("role") == "user"
    )


@pytest.mark.asyncio
async def test_run_subagents_handles_normalized_tool_calls(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=FakeCompletions([
            AIToolCall(
                id="tool_1",
                name="agent_tools.list_skills",
                model_name="agent_tools.list_skills",
                arguments="{}",
            )
        ])
    )

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    assert len(helper.completions.calls) == 2
    assert [name for name, _args in helper.plugin_manager.calls] == ["agent_tools.list_skills"]


@pytest.mark.asyncio
async def test_run_subagents_rejects_empty_result(tmp_path):
    class EmptyCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="", tool_calls=None)
                    )
                ]
            )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=EmptyCompletions())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    subagent = result["subagents"][0]
    assert subagent["id"] == "a1"
    assert subagent["role"] == "reviewer"
    assert subagent["status"] == "error"
    assert subagent["error"] == "Subagent returned no result or published artifacts"
    assert subagent["published"] == []
    assert subagent["model"] == helper.get_current_model(42)
    assert subagent["rounds_used"] == 1
    assert isinstance(subagent["duration_ms"], int) and subagent["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_run_subagents_drop_reasoning_traces_from_history(tmp_path):
    class ReasoningCompletions(FakeCompletions):
        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("tools") and not any(
                message.get("role") == "tool" for message in kwargs["messages"]
            ):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Long intermediate reasoning trace",
                                tool_calls=self.tool_calls,
                            )
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="final answer", tool_calls=None)
                    )
                ]
            )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=ReasoningCompletions())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    reentry_messages = helper.completions.calls[1]["messages"]
    assistant_messages = [
        message for message in reentry_messages if message.get("role") == "assistant"
    ]
    assert len(assistant_messages) == 1
    assert assistant_messages[0]["content"] is None
    assert assistant_messages[0]["tool_calls"]
    assert not any(
        "Long intermediate reasoning trace" in str(message.get("content") or "")
        for message in reentry_messages
    )


@pytest.mark.asyncio
async def test_run_subagents_wraps_untrusted_plugin_tool_result(tmp_path):
    class UntrustedPluginManager(FakePluginManager):
        def get_plugin(self, plugin_name):
            if plugin_name == "agent_tools":
                return SimpleNamespace(returns_untrusted_content=True)
            raise KeyError(plugin_name)

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(plugin_manager=UntrustedPluginManager())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    reentry_messages = helper.completions.calls[1]["messages"]
    tool_messages = [message for message in reentry_messages if message.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"].startswith('<untrusted_tool_output source="agent_tools">')
    assert tool_messages[0]["content"].rstrip().endswith("</untrusted_tool_output>")


@pytest.mark.asyncio
async def test_run_subagents_logs_dangerous_tool_warning_after_untrusted_content(tmp_path, caplog):
    untrusted_call = SimpleNamespace(
        id="t1",
        function=SimpleNamespace(name="agent_tools.list_skills", arguments="{}"),
    )
    dangerous_call = SimpleNamespace(
        id="t2",
        function=SimpleNamespace(
            name="terminal.terminal",
            arguments=json.dumps({"cmd": "ls"}),
        ),
    )
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=SequencedToolCompletions([untrusted_call, dangerous_call]),
        plugin_manager=DangerousAfterUntrustedPluginManager(),
    )

    caplog.set_level(logging.WARNING)
    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    assert [name for name, _args in helper.plugin_manager.calls] == [
        "agent_tools.list_skills",
        "terminal.terminal",
    ]
    assert "Dangerous tool terminal.terminal called (subagent)" in caplog.text
    assert "chat_id=10" in caplog.text
    assert "user_id=42" in caplog.text
    assert "plugins=['agent_tools']" in caplog.text


@pytest.mark.asyncio
async def test_run_subagents_no_dangerous_tool_warning_without_untrusted_content(tmp_path, caplog):
    dangerous_call = SimpleNamespace(
        id="t1",
        function=SimpleNamespace(
            name="terminal.terminal",
            arguments=json.dumps({"cmd": "ls"}),
        ),
    )
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=SequencedToolCompletions([dangerous_call]),
        plugin_manager=DangerousAfterUntrustedPluginManager(),
    )

    caplog.set_level(logging.WARNING)
    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    assert [name for name, _args in helper.plugin_manager.calls] == ["terminal.terminal"]
    assert "Dangerous tool" not in caplog.text


@pytest.mark.asyncio
async def test_run_subagents_uses_async_current_model_when_available(tmp_path):
    class AsyncModelHelper(FakeLLMHelper):
        def get_current_model(self, user_id, session_id=None):
            raise AssertionError("sync get_current_model should not be used")

        async def get_current_model_async(self, user_id, session_id=None):
            return "llmgateway/async"

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = AsyncModelHelper(
        model_name="llmgateway/high",
        model_choices=["llmgateway/high", "llmgateway/async"],
    )

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["success"] is True
    assert helper.completions.calls
    assert all(call["model"] == "llmgateway/async" for call in helper.completions.calls)


@pytest.mark.asyncio
async def test_run_subagents_overwrites_model_supplied_framework_args(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    completions = FakeCompletions(tool_calls=[
        SimpleNamespace(
            id="tool_1",
            function=SimpleNamespace(
                name="agent_tools.list_skills",
                arguments=json.dumps({
                    "chat_id": 999,
                    "user_id": 999,
                    "message_id": 999,
                    "request_context": {"user_id": 999},
                }),
            ),
        )
    ])
    helper = FakeLLMHelper(completions=completions)

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
    )

    assert result["success"] is True
    sent_args = helper.plugin_manager.calls[0][1]
    assert sent_args["chat_id"] == 10
    assert sent_args["user_id"] == 42
    assert "message_id" not in sent_args
    assert "request_context" not in sent_args


@pytest.mark.asyncio
async def test_run_subagents_propagates_cancelled_error(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(plugin_manager=CancellingPluginManager())

    with pytest.raises(asyncio.CancelledError):
        await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
        )


@pytest.mark.asyncio
async def test_run_subagents_inherits_active_skill_context(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    fake_skills = FakeSkillsPlugin()
    plugin.available_skills = fake_skills.available_skills
    plugin.active_skills = fake_skills.active_skills
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "worker", "task": "Review the deck plan"}],
    )

    assert result["success"] is True
    user_messages = [
        message["content"]
        for message in helper.completions.calls[0]["messages"]
        if message.get("role") == "user"
    ]
    assert user_messages
    assert "Active skills inherited from the parent agent" in user_messages[0]
    assert "powerpoint (PowerPoint)" in user_messages[0]
    assert "current_step=2" in user_messages[0]
    assert "quarterly review" in user_messages[0]


@pytest.mark.asyncio
async def test_run_subagents_passes_map_reduce_contract_to_workers(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        map_reduce={
            "reduce_goal": "Compare implementation risks",
            "merge_strategy": "compare",
            "worker_output_contract": {
                "summary": "Risk slice",
                "required_sections": ["evidence", "risks"],
                "evidence_required": True,
            },
        },
        subagents=[
            {
                "id": "security",
                "role": "reviewer",
                "task": "Review security risk",
                "map_key": "security",
                "expected_output": "Return top risks with evidence.",
            }
        ],
    )

    assert result["success"] is True
    assert result["map_reduce"]["worker_count"] == 1
    assert result["map_reduce"]["completed"] == 1
    assert result["subagents"][0]["map_key"] == "security"
    user_message = next(
        message["content"]
        for message in helper.completions.calls[0]["messages"]
        if message.get("role") == "user"
    )
    assert "Map-reduce contract:" in user_message
    assert "Reduce goal: Compare implementation risks" in user_message
    assert "Worker-specific expected output: Return top risks with evidence." in user_message


@pytest.mark.asyncio
async def test_run_subagents_rejects_invalid_map_reduce_contract(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        map_reduce={"enabled": True},
        subagents=[{"id": "a1", "role": "worker", "task": "Do work"}],
    )

    assert result["success"] is False
    assert "map_reduce.reduce_goal" in result["error"]


@pytest.mark.asyncio
async def test_run_subagents_fails_when_identical_tool_call_continues_after_warning(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    plugin_manager = TerminalOnlyPluginManager()
    helper = FakeLLMHelper(
        completions=RepeatingToolCompletions(),
        plugin_manager=plugin_manager,
    )

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "worker", "task": "make a workdir"}],
    )

    assert result["success"] is True
    subagent = result["subagents"][0]
    assert subagent["status"] == "error"
    assert "Repeated identical tool call detected" in subagent["error"]
    assert [name for name, _args in plugin_manager.calls] == [
        "terminal.terminal",
        "terminal.terminal",
    ]
    tool_messages = [
        message
        for message in helper.completions.calls[-1]["messages"]
        if message.get("role") == "tool"
    ]
    assert any('"stuck_loop": true' in message["content"] for message in tool_messages)


@pytest.mark.asyncio
async def test_run_subagents_applies_per_subagent_overrides(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        max_rounds=4,
        subagents=[
            {"id": "a1", "role": "r", "task": "t", "temperature": 0.7, "max_rounds": 25},
        ],
    )

    assert helper.completions.calls
    assert helper.completions.calls[0]["temperature"] == 0.7


@pytest.mark.asyncio
async def test_run_subagents_applies_per_subagent_model_override(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        model_name="model-main",
        model_choices=["model-main", "model-light"],
    )

    await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[
            {"id": "a1", "role": "r", "task": "t", "model": "model-light"},
        ],
    )

    assert helper.completions.calls
    assert helper.completions.calls[0]["model"] == "model-light"


@pytest.mark.asyncio
async def test_run_subagents_ignores_unsupported_model_override(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(model_name="llmgateway/high")

    await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[
            {"id": "a1", "role": "r", "task": "t", "model": "openai/gpt-4o"},
        ],
    )

    assert helper.completions.calls
    assert helper.completions.calls[0]["model"] == "llmgateway/high"


@pytest.mark.asyncio
async def test_run_subagents_executes_same_round_tool_calls_in_parallel(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=FakeCompletions([
            SimpleNamespace(
                id="tool_a",
                function=SimpleNamespace(name="agent_tools.list_skills", arguments="{}"),
            ),
            SimpleNamespace(
                id="tool_b",
                function=SimpleNamespace(
                    name="agent_tools.get_skill",
                    arguments='{"skill_name":"demo"}',
                ),
            ),
        ]),
        plugin_manager=ParallelToolPluginManager(),
    )

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "worker", "task": "use two tools"}],
    )

    assert result["success"] is True
    assert helper.plugin_manager.overlapped is True
    assert {name for name, _args in helper.plugin_manager.calls} == {
        "agent_tools.list_skills",
        "agent_tools.get_skill",
    }
    tool_messages = [
        message for message in helper.completions.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert [message["tool_call_id"] for message in tool_messages] == ["tool_a", "tool_b"]


@pytest.mark.asyncio
async def test_run_subagents_can_schedule_background_workers(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=SlowFakeCompletions(),
        model_name="llmgateway/env-main",
    )

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        background=True,
        subagents=[{"id": "reflect", "role": "skill_reflector", "task": "record reflection"}],
    )

    assert result["success"] is True
    assert result["background"] is True
    assert result["scheduled"] == 1
    assert result["subagents"] == ["reflect"]
    assert "runs" in result
    assert len(result["runs"]) == 1
    assert result["runs"][0]["id"] == "reflect"
    assert result["runs"][0]["run_id"]
    tasks = list(plugin._background_subagent_tasks)
    assert len(tasks) == 1
    await asyncio.gather(*tasks)
    assert plugin._background_subagent_tasks == set()
    assert helper.completions.calls[0]["model"] == "llmgateway/env-main"
    assert [call[0] for call in helper.plugin_manager.calls] == ["agent_tools.list_skills"]


@pytest.mark.asyncio
async def test_background_job_runs_and_delivers_to_chat(tmp_path):
    plugin = AgentToolsPlugin()
    helper = FakeBackgroundHelper()
    plugin.initialize(openai=helper, storage_root=str(tmp_path))
    bot = FakeBot()

    job = plugin._create_background_job(
        chat_id=100,
        user_id=42,
        prompt="do background work",
        reply_to_message_id=555,
        message_thread_id=None,
    )
    await plugin._run_background_job(bot, job["scope"], job["id"])

    stored = plugin.background_jobs[job["scope"]][job["id"]]
    assert stored["status"] == "completed"
    assert stored["tokens"] == 11
    assert helper.requests[0]["chat_id"] == 100
    assert helper.requests[0]["user_id"] == 42
    assert bot.messages[0]["chat_id"] == 100
    assert "Background job" in bot.messages[0]["text"]
    assert "background done" in bot.messages[0]["text"]


@pytest.mark.asyncio
async def test_background_job_failure_uses_rich_config(tmp_path):
    class FailingBackgroundHelper(FakeBackgroundHelper):
        def __init__(self):
            super().__init__()
            self.config["telegram_rich_messages"] = "auto"

        async def get_chat_response(self, **kwargs):
            self.requests.append(kwargs)
            raise RuntimeError("background failed")

    plugin = AgentToolsPlugin()
    helper = FailingBackgroundHelper()
    plugin.initialize(openai=helper, storage_root=str(tmp_path))
    bot = FakeBot()

    job = plugin._create_background_job(
        chat_id=100,
        user_id=42,
        prompt="do background work",
        reply_to_message_id=555,
        message_thread_id=None,
    )
    await plugin._run_background_job(bot, job["scope"], job["id"])

    stored = plugin.background_jobs[job["scope"]][job["id"]]
    assert stored["status"] == "failed"
    assert bot.messages == []
    assert bot.posts == [
        (
            "sendRichMessage",
            {
                "chat_id": 100,
                "rich_message": {
                    "markdown": f"Background job `{job['id']}` failed: {plugin.t('generic_error_try_again')}"
                },
                "reply_parameters": {"message_id": 555, "allow_sending_without_reply": True},
            },
            {"api_kwargs": None},
        )
    ]


@pytest.mark.asyncio
async def test_run_subagents_floors_max_rounds_to_minimum(tmp_path):
    from bot.plugins.agent_tools import (
        MIN_SUBAGENT_TOOL_ROUNDS,
        SUBAGENT_DEFAULT_TOOL_ROUNDS,
        AgentToolsPlugin as _Plugin,
    )

    assert _Plugin._normalize_max_rounds(1) == MIN_SUBAGENT_TOOL_ROUNDS
    assert _Plugin._normalize_max_rounds(None) == SUBAGENT_DEFAULT_TOOL_ROUNDS
    assert _Plugin._normalize_max_rounds("garbage") == SUBAGENT_DEFAULT_TOOL_ROUNDS
    assert _Plugin._normalize_max_rounds(MIN_SUBAGENT_TOOL_ROUNDS + 5) == MIN_SUBAGENT_TOOL_ROUNDS + 5
    assert _Plugin._normalize_max_rounds(None, default=15) == 15
    assert _Plugin._normalize_max_rounds(5, default=15) == MIN_SUBAGENT_TOOL_ROUNDS
    assert _Plugin._normalize_max_rounds(20, default=15) == 20


def test_subagent_default_tool_rounds_reads_env(monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")

    monkeypatch.setenv("SUBAGENT_DEFAULT_TOOL_ROUNDS", "25")
    reloaded = importlib.reload(agent_tools)
    try:
        assert reloaded.SUBAGENT_DEFAULT_TOOL_ROUNDS == 25
        assert reloaded.AgentToolsPlugin._normalize_max_rounds(None) == 25
        assert reloaded.AgentToolsPlugin._normalize_max_rounds("garbage") == 25
        assert reloaded.AgentToolsPlugin._normalize_max_rounds(5) == reloaded.MIN_SUBAGENT_TOOL_ROUNDS
    finally:
        monkeypatch.delenv("SUBAGENT_DEFAULT_TOOL_ROUNDS", raising=False)
        importlib.reload(agent_tools)


@pytest.mark.asyncio
async def test_run_subagents_rejects_too_many_workers(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        subagents=[
            {"id": f"a{i}", "role": "worker", "task": "work"}
            for i in range(6)
        ],
    )

    assert result["success"] is False
    assert "At most" in result["error"]


@pytest.mark.asyncio
async def test_ask_telegram_user_resolves_from_text_reply_on_next_turn(tmp_path, agent_db):
    from bot.plugins.hooks import BeforeChatRequestPayload, SessionResetPayload

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(
        user_id=42,
        bot=bot,
        resolve_allowed_plugins=AsyncMock(return_value=["All"]),
    )
    plugin.openai = helper

    # Create a plan first so we can verify text reply preserves plan tasks.
    plan_res = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        request_context=SimpleNamespace(chat_id=10, plugin_chat_id=10, user_id=42, session_id="s1"),
        action="add",
        tasks=[{"id": "T1", "content": "Wait for clarification", "status": "in_progress"}],
        definition_of_done={
            "goal": "Clarify and proceed",
            "success_criteria": ["Answered"],
            "verification": ["Checked"],
        },
    )
    assert plan_res["success"] is True

    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        request_context=SimpleNamespace(chat_id=10, plugin_chat_id=10, user_id=42, session_id="s1"),
        question="Pick an approach",
        options=["Minimal", "Full port"],
    )
    assert result["success"] is True
    assert result["pending"] is True
    assert result["direct_result"]["kind"] == "already_delivered"
    question_id = result["question_id"]
    assert bot.messages

    # Next turn starts: on_session_reset(reason="request_start") must preserve plan!
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, reason="request_start", terminal_only=False, session_id="s1")
    )
    assert plugin.get_plan_tasks(chat_id=10, user_id=42, session_id="s1")

    # on_before_chat_request marks waiting question answered and clears inline markup.
    await plugin.on_before_chat_request(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "Minimal"}],
        BeforeChatRequestPayload(chat_id=10, user_id=42, request_id="r1", session_id="s1"),
    )
    record = await plugin._pq_get(question_id)
    assert record["status"] == "answered"
    assert any(edit.get("reply_markup") is None for edit in bot.markup_edits)


class FakeSkillsAwarePluginManager(FakePluginManager):
    def __init__(self):
        super().__init__()
        self._skills_plugin = SimpleNamespace(
            active_skills={"chat:10": {"pptx": {}}},
            available_skills={"pptx": {"scripts": ["build.py"]}},
        )

    def get_plugin(self, name: str):
        return self._skills_plugin if name == "agent_tools" else None

    def get_functions_specs(self, helper, model_to_use, allowed_plugins):
        specs = super().get_functions_specs(helper, model_to_use, allowed_plugins)
        return specs + [
            {
                "type": "function",
                "function": {
                    "name": "codeinterpreter.deep_analysis",
                    "description": "run code",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]


class _DeepAnalysisCompletions(FakeCompletions):
    def __init__(self, code_prompt: str):
        super().__init__()
        self._code_prompt = code_prompt

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("tools") and not any(message.get("role") == "tool" for message in kwargs["messages"]):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="ci_call",
                    function=SimpleNamespace(
                        name="codeinterpreter.deep_analysis",
                        arguments=json.dumps({"code_prompt": self._code_prompt}),
                    ),
                )],
            ))])
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="acknowledged", tool_calls=None),
        )])


class _DeepAnalysisHelper:
    def __init__(self, code_prompt: str):
        self.completions = _DeepAnalysisCompletions(code_prompt)
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=self.completions))
        self.plugin_manager = FakeSkillsAwarePluginManager()

    def get_current_model(self, user_id, session_id=None):
        return "llmgateway/high"

    def get_output_max_tokens(self):
        return MAX_OUTPUT_TOKENS

    async def resolve_allowed_plugins(self, chat_id, session_id=None, user_id=None):
        return ["All"]

    async def chat_completion(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)


@pytest.mark.asyncio
async def test_subagent_routing_guard_blocks_active_skill_script_via_codeinterpreter(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = _DeepAnalysisHelper("import subprocess; subprocess.run(['python3', 'build.py'])")

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "worker", "task": "do work"}],
    )

    assert result["success"] is True
    called = [name for name, _args in helper.plugin_manager.calls]
    assert "codeinterpreter.deep_analysis" not in called
    tool_messages = [
        message["content"]
        for message in helper.completions.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert tool_messages
    assert any("agent_tools.run_skill_script" in content for content in tool_messages)
    assert any("terminal.terminal" in content for content in tool_messages)
    assert any('"script_name": "build.py"' in content for content in tool_messages)


@pytest.mark.asyncio
async def test_subagent_routing_guard_allows_unrelated_codeinterpreter_call(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = _DeepAnalysisHelper("print(6 * 7)")

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "worker", "task": "do work"}],
    )

    assert result["success"] is True
    called = [name for name, _args in helper.plugin_manager.calls]
    assert "codeinterpreter.deep_analysis" in called


@pytest.mark.asyncio
async def test_ask_telegram_user_is_non_blocking_without_timeout(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    # timeout_seconds is ignored; returns immediately as already_delivered direct_result.
    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Pick an approach",
        options=["Yes", "No"],
        allow_free_text=False,
        timeout_seconds=1,
    )

    assert result["success"] is True
    assert result["pending"] is True
    assert result["direct_result"]["kind"] == "already_delivered"
    assert result["direct_result"]["history_result"]["status"] == "waiting_for_user_answer"
    record = await plugin._pq_get(result["question_id"])
    assert record["status"] == "waiting"
    assert bot.markup_edits == []


@pytest.mark.asyncio
async def test_close_preserves_pending_questions_and_markup(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Pick an approach",
        options=["Yes", "No"],
    )
    question_id = result["question_id"]

    plugin.close()
    await asyncio.sleep(0)

    # Buttons and SQLite row must survive shutdown/restart.
    assert bot.markup_edits == []
    record = await plugin._pq_get(question_id)
    assert record is not None
    assert record["status"] == "waiting"


@pytest.mark.asyncio
async def test_ask_telegram_user_allows_open_ended_without_options(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Какой именно файл нужно обработать?",
        allow_free_text=True,
    )

    assert result["success"] is True
    assert result["pending"] is True
    assert result["direct_result"]["kind"] == "already_delivered"
    assert len(bot.messages) == 1
    assert bot.messages[0]["reply_markup"] is None
    record = await plugin._pq_get(result["question_id"])
    assert record["options"] == []
    assert record["multi_select"] is False


@pytest.mark.asyncio
async def test_cancel_pending_question_clears_markup_and_cancels_row(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    ask_result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Pick",
        options=["A", "B"],
    )
    question_id = ask_result["question_id"]

    cancel_result = await plugin.execute(
        "cancel_pending_question",
        helper,
        chat_id=10,
        user_id=42,
        reason="Решили иначе",
    )
    assert cancel_result["success"] is True
    record = await plugin._pq_get(question_id)
    assert record["status"] == "cancelled"

    cancel_text = localized_text(
        "agent_tools_question_cancelled",
        "en",
    ).format(reason="Решили иначе")
    cancel_notice = next(
        (m for m in bot.messages if cancel_text == m.get("text")),
        None,
    )
    assert cancel_notice is not None
    assert any(edit.get("reply_markup") is None for edit in bot.markup_edits)


@pytest.mark.asyncio
async def test_cancel_pending_question_without_pending_returns_error(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    result = await plugin.execute(
        "cancel_pending_question",
        helper,
        chat_id=10,
        user_id=42,
    )
    assert result["success"] is False
    assert "No pending question" in result["error"]


@pytest.mark.asyncio
async def test_ask_telegram_user_multi_select_force_disables_free_text(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Pick all that apply",
        options=["A", "B", "C"],
        multi_select=True,
        allow_free_text=True,
    )
    assert result["success"] is True
    record = await plugin._pq_get(result["question_id"])
    assert record["multi_select"] is True
    assert record["allow_free_text"] is False

    markup = bot.messages[0]["reply_markup"]
    button_labels = [btn.text for row in markup.inline_keyboard for btn in row]
    assert any(label.startswith("☐ ") for label in button_labels)
    assert "Confirm" in button_labels


def test_subagent_internal_publish_collects_items_for_parent():
    plugin = AgentToolsPlugin()
    published: list = []

    response = plugin._handle_internal_publish(
        {"kind": "text", "value": "found something"},
        published,
    )
    assert "stored" in response
    response2 = plugin._handle_internal_publish(
        {"kind": "file", "value": "/tmp/result.csv", "caption": "csv"},
        published,
    )
    assert "stored" in response2

    assert len(published) == 2
    assert published[0] == {"kind": "text", "value": "found something"}
    assert published[1] == {"kind": "file", "value": "/tmp/result.csv", "caption": "csv"}


def test_internal_publish_outside_subagent_returns_error():
    plugin = AgentToolsPlugin()
    response = plugin._handle_internal_publish(
        {"kind": "text", "value": "hi"},
        None,
    )
    assert "only available inside a subagent" in response


def test_internal_publish_validates_kind():
    plugin = AgentToolsPlugin()
    published: list = []
    response = plugin._handle_internal_publish(
        {"kind": "weird", "value": "x"},
        published,
    )
    assert "kind must be one of" in response
    assert published == []


@pytest.mark.asyncio
async def test_deliver_to_user_returns_final_direct_result(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    artifact_path = tmp_path / "report.txt"
    artifact_path.write_text("hello", encoding="utf-8")

    result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        text="Готово",
        status="completed",
        verification_summary="Validated report contents.",
        artifacts=[{"file_path": str(artifact_path), "caption": "summary"}],
    )

    assert result["success"] is True
    direct_result = result["direct_result"]
    assert direct_result["kind"] == "final"
    assert direct_result["format"] == "mixed"
    assert direct_result["defer"] is False
    assert direct_result["status"] == "completed"
    assert direct_result["text"] == "Готово"
    assert direct_result["verification_summary"] == "Validated report contents."
    assert direct_result["artifacts"] == [
        {
            "kind": "file",
            "format": "path",
            "value": str(artifact_path),
            "file_size": len("hello"),
            "caption": "summary",
        }
    ]


@pytest.mark.asyncio
async def test_deliver_to_user_records_blocked_status(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        status="blocked",
        blocked_reason="officecli is unavailable",
    )

    assert result["success"] is True
    direct_result = result["direct_result"]
    assert direct_result["status"] == "blocked"
    assert direct_result["text"] == "officecli is unavailable"
    assert direct_result["blocked_reason"] == "officecli is unavailable"


@pytest.mark.asyncio
async def test_deliver_to_user_rejects_blocked_without_reason(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        text="Не могу продолжить",
        status="blocked",
    )

    assert result["success"] is False
    assert "blocked_reason" in result["error"]


@pytest.mark.asyncio
async def test_deliver_to_user_deduplicates_only_within_same_request(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    first_context = RequestContext(chat_id=10, user_id=42, message_id=1, request_id="10_1")
    second_context = RequestContext(chat_id=10, user_id=42, message_id=2, request_id="10_2")

    first = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        text="first",
        request_context=first_context,
    )
    duplicate = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        text="duplicate",
        request_context=first_context,
    )
    second = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        text="second",
        request_context=second_context,
    )

    assert first["success"] is True
    assert duplicate["success"] is True
    assert duplicate["skipped"] is True
    assert second["success"] is True
    assert "skipped" not in second


@pytest.mark.asyncio
async def test_deliver_to_user_requires_text_or_artifacts(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    result = await plugin.execute("deliver_to_user", helper, chat_id=10, user_id=42)
    assert result["success"] is False
    assert "text or artifacts" in result["error"]


@pytest.mark.asyncio
async def test_deliver_to_user_rejects_missing_or_empty_files(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    missing = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        artifacts=[{"file_path": str(tmp_path / "missing.txt")}],
    )
    assert missing["success"] is False
    assert "does not exist" in missing["error"]

    empty_path = tmp_path / "empty.bin"
    empty_path.write_bytes(b"")
    empty = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        artifacts=[{"file_path": str(empty_path)}],
    )
    assert empty["success"] is False
    assert "is empty" in empty["error"]


@pytest.mark.asyncio
async def test_deliver_to_user_rejects_artifact_outside_storage_root_and_temp(
    tmp_path, monkeypatch, tmp_path_factory
):
    plugin = AgentToolsPlugin()
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    plugin.initialize(storage_root=str(storage_root))
    helper = SimpleNamespace()

    fake_tempdir = tmp_path / "faketemp"
    fake_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tempdir))

    outside_dir = tmp_path_factory.mktemp("outside")
    artifact_path = outside_dir / "report.txt"
    artifact_path.write_text("hello", encoding="utf-8")

    result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        artifacts=[{"file_path": str(artifact_path)}],
    )

    assert result["success"] is False
    assert "outside allowed delivery locations" in result["error"]


@pytest.mark.asyncio
async def test_deliver_to_user_rejects_db_path_artifact(tmp_path, monkeypatch):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = SimpleNamespace()

    db_path = tmp_path / "user_data.db"
    db_path.write_bytes(b"sqlite")
    monkeypatch.setenv("DB_PATH", str(db_path))

    result = await plugin.execute(
        "deliver_to_user",
        helper,
        chat_id=10,
        user_id=42,
        artifacts=[{"file_path": str(db_path)}],
    )

    assert result["success"] is False
    assert "database file" in result["error"]


def test_deliver_to_user_blocked_for_subagents():
    from bot.plugins.agent_tools import SUBAGENT_BLOCKED_FUNCTIONS

    assert "agent_tools.manage_plan_tasks" in SUBAGENT_BLOCKED_FUNCTIONS
    assert "agent_tools.update_working_checkpoint" in SUBAGENT_BLOCKED_FUNCTIONS
    assert "agent_tools.ask_telegram_user" in SUBAGENT_BLOCKED_FUNCTIONS
    assert "agent_tools.deliver_to_user" in SUBAGENT_BLOCKED_FUNCTIONS
    assert "agent_tools.run_subagents" in SUBAGENT_BLOCKED_FUNCTIONS
    assert "agent_tools.manage_goal_runs" in SUBAGENT_BLOCKED_FUNCTIONS


def test_question_markup_renders_selected_marks(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    markup = plugin._question_markup(
        "qid",
        ["A", "B", "C"],
        allow_free_text=False,
        multi_select=True,
        selected_indices={0, 2},
    )
    labels = [btn.text for row in markup.inline_keyboard for btn in row]
    assert labels == ["✅ A", "☐ B", "✅ C", "Confirm"]


@pytest.mark.asyncio
async def test_pending_question_survives_restart_in_sqlite_for_multi_select_and_skill_confirm(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    # 1. Multi-select question created before restart.
    ask_res = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        request_context=SimpleNamespace(chat_id=10, plugin_chat_id=10, user_id=42, session_id="s-restart"),
        question="Pick options",
        options=["A", "B", "C"],
        multi_select=True,
    )
    qid = ask_res["question_id"]

    # 2. skill_confirm created before restart.
    confirm_res = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-restart",
        question="Approve skill?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "agent_tools", "function_name": "create_skill", "kwargs": {"skill_name": "demo", "user_id": 42}},
    )
    confirm_qid = confirm_res["question_id"]

    # Simulate shutdown + fresh plugin instance against the same SQLite DB.
    plugin.close()
    restarted, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    await restarted.on_startup(SimpleNamespace(bot=bot))

    dispatched = []
    confirmed_ops = []

    async def _dispatch(update, context, text, *, session_id=None):
        dispatched.append({"text": text, "session_id": session_id})

    class FakeSkillsPlugin:
        async def execute_confirmed_operation(self, fn_name, op_kwargs, *, helper=None):
            confirmed_ops.append((fn_name, op_kwargs))
            return {"success": True, "skill": op_kwargs["skill_name"]}

    restarted.openai = SimpleNamespace(
        bot=bot,
        dispatch_callback_turn=_dispatch,
        plugin_manager=SimpleNamespace(get_plugin=lambda name: FakeSkillsPlugin() if name == "agent_tools" else None),
    )

    class Query:
        def __init__(self, data, user_id=42):
            self.data = data
            self.from_user = SimpleNamespace(id=user_id)
            self.answers = []
            self.markup_edits = []

        async def answer(self, text=None, show_alert=False):
            self.answers.append((text, show_alert))

        async def edit_message_reply_markup(self, reply_markup=None):
            self.markup_edits.append(reply_markup)

    # Toggle option 0, simulate another restart, toggle option 2, then confirm!
    q_toggle1 = Query(f"agentask:{qid}:0")
    await restarted.handle_ask_callback(SimpleNamespace(callback_query=q_toggle1), SimpleNamespace())

    restarted2, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    restarted2.openai = restarted.openai

    q_toggle2 = Query(f"agentask:{qid}:2")
    await restarted2.handle_ask_callback(SimpleNamespace(callback_query=q_toggle2), SimpleNamespace())

    q_confirm = Query(f"agentask:{qid}:confirm")
    await restarted2.handle_ask_callback(SimpleNamespace(callback_query=q_confirm), SimpleNamespace())

    assert dispatched[0] == {"text": "A, C", "session_id": "s-restart"}

    # Approve skill_confirm after restart.
    q_skill = Query(f"agentask:{confirm_qid}:0")
    await restarted2.handle_ask_callback(SimpleNamespace(callback_query=q_skill), SimpleNamespace())
    assert confirmed_ops == [("create_skill", {"skill_name": "demo", "user_id": 42})]
    assert len(dispatched) == 2
    assert "create_skill" in dispatched[1]["text"]


@pytest.mark.asyncio
async def test_skill_confirm_with_legacy_plugin_payload_executes_on_agent_tools(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)
    confirm_res = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-legacy",
        question="Approve skill?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "skills", "function_name": "create_skill", "kwargs": {"skill_name": "demo", "user_id": 42}},
    )
    confirmed_ops = []
    asked = []

    async def _dispatch(update, context, text, *, session_id=None):
        asked.append(text)

    class FakeSkillsPlugin:
        async def execute_confirmed_operation(self, fn_name, op_kwargs, *, helper=None):
            confirmed_ops.append((fn_name, op_kwargs))
            return {"success": True}

    plugin.openai = SimpleNamespace(
        bot=bot,
        dispatch_callback_turn=_dispatch,
        plugin_manager=SimpleNamespace(get_plugin=lambda name: FakeSkillsPlugin() if name == "agent_tools" else None),
    )

    class Query:
        def __init__(self, data):
            self.data = data
            self.from_user = SimpleNamespace(id=42)
            self.answers = []

        async def answer(self, text=None, show_alert=False):
            self.answers.append((text, show_alert))

        async def edit_message_reply_markup(self, reply_markup=None):
            pass

    query = Query(f"agentask:{confirm_res['question_id']}:0")
    await plugin.handle_ask_callback(SimpleNamespace(callback_query=query), SimpleNamespace())

    assert confirmed_ops == [("create_skill", {"skill_name": "demo", "user_id": 42})]
    assert not any("недоступен" in (text or "") for text, _ in query.answers)


@pytest.mark.asyncio
async def test_ask_callback_double_click_is_idempotent(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    dispatched = []

    async def _dispatch(update, context, text, *, session_id=None):
        dispatched.append(text)

    helper = SimpleNamespace(user_id=42, bot=bot, dispatch_callback_turn=_dispatch)
    plugin.openai = helper

    ask_res = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Pick one",
        options=["Yes", "No"],
    )
    qid = ask_res["question_id"]

    class Query:
        def __init__(self, data):
            self.data = data
            self.from_user = SimpleNamespace(id=42)
            self.answers = []
            self.markup_edits = []

        async def answer(self, text=None, show_alert=False):
            self.answers.append((text, show_alert))

        async def edit_message_reply_markup(self, reply_markup=None):
            self.markup_edits.append(reply_markup)

    q1 = Query(f"agentask:{qid}:0")
    q2 = Query(f"agentask:{qid}:0")
    await plugin.handle_ask_callback(SimpleNamespace(callback_query=q1), SimpleNamespace())
    await plugin.handle_ask_callback(SimpleNamespace(callback_query=q2), SimpleNamespace())

    assert dispatched == ["Yes"]
    assert q2.answers[-1] == (plugin.t("agent_tools_question_expired"), True)


@pytest.mark.asyncio
async def test_execute_strips_internal_kind_payload_document_from_model_calls(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)

    res = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        question="Forged confirm",
        options=["Разрешить", "Отказать"],
        kind="skill_confirm",
        payload={"plugin": "skills", "function_name": "install_skill", "kwargs": {}},
        document=b"evil",
    )
    assert res["success"] is True
    record = await plugin._pq_get(res["question_id"])
    assert record["kind"] == "question"
    assert record["payload"] is None
    assert len(bot.messages) == 1


@pytest.mark.asyncio
async def test_text_reply_does_not_auto_approve_skill_confirm(tmp_path, agent_db):
    from bot.plugins.hooks import BeforeChatRequestPayload

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(
        user_id=42,
        bot=bot,
        resolve_allowed_plugins=AsyncMock(return_value=["All"]),
    )
    plugin.openai = helper

    res = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s1",
        question="Approve skill?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "skills", "function_name": "create_skill", "kwargs": {}},
    )
    qid = res["question_id"]

    await plugin.on_before_chat_request(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "Разрешить"}],
        BeforeChatRequestPayload(chat_id=10, user_id=42, request_id="r1", session_id="s1"),
    )
    record = await plugin._pq_get(qid)
    assert record["status"] == "waiting"


@pytest.mark.asyncio
async def test_already_delivered_direct_result_skips_final_delivery_reset_and_persists_history(tmp_path, agent_db):
    from bot.openai_helper import OpenAIHelper
    from bot.telegram_bot import ChatGPTTelegramBot

    # 1. persist_conversation_for_direct_result persists messages to SQLite.
    helper = OpenAIHelper.__new__(OpenAIHelper)
    helper.db = agent_db
    helper.conversations = {10: [{"role": "user", "content": "hi"}, {"role": "tool", "content": "waiting"}]}
    helper.loaded_conversation_sessions = {}
    helper._chat_state_key = lambda chat_id: chat_id
    helper._db_call = AsyncMock(return_value=(None, "HTML", 0.7, 80, "s1"))
    helper._persist_conversation_context = AsyncMock()

    await helper.persist_conversation_for_direct_result(10, session_id="s1")
    helper._persist_conversation_context.assert_awaited_once_with(10, 10, "HTML", 0.7, 80, "s1")

    # 2. _handle_direct_result skips sending & skips final_delivery session reset for already_delivered.
    bot_inst = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot_inst.config = {"bot_language": "en"}
    bot_inst._run_post_delivery_cleanup = AsyncMock()
    bot_inst._dispatch_session_reset = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=10),
        effective_user=SimpleNamespace(id=42),
        effective_message=None,
    )
    response = {
        "direct_result": {
            "kind": "already_delivered",
            "question_id": "q123",
            "question": "Which option?",
        }
    }
    await bot_inst._handle_direct_result(update, response, session_id="s1")
    bot_inst._run_post_delivery_cleanup.assert_awaited_once_with(response)
    bot_inst._dispatch_session_reset.assert_not_called()


# ---------------------------------------------------------------------------
# 4d+4e: _db_prune_plans correctness
# ---------------------------------------------------------------------------

def test_db_prune_plans_deletes_scope_only_when_all_tasks_stale(tmp_path, agent_db):
    """4e: a scope with a recent task must not be pruned even if another task is old."""
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    old_ts = 1_000_000        # epoch far in the past
    recent_ts = int(__import__("time").time())
    cutoff = recent_ts - 10   # 10 s ago

    # Scope A: both tasks old → should be deleted
    with agent_db.get_connection() as conn:
        for tid in ("A1", "A2"):
            conn.execute(
                "INSERT INTO agent_plan_tasks "
                "(scope, task_id, position, content, status, depends_on, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("scope_A", tid, 0, "x", "pending", "[]", old_ts, old_ts),
            )

    # Scope B: T1 old, T2 recent, T2 depends_on T1 → must NOT be pruned
    with agent_db.get_connection() as conn:
        conn.execute(
            "INSERT INTO agent_plan_tasks "
            "(scope, task_id, position, content, status, depends_on, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("scope_B", "B1", 0, "x", "completed", "[]", old_ts, old_ts),
        )
        conn.execute(
            "INSERT INTO agent_plan_tasks "
            "(scope, task_id, position, content, status, depends_on, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("scope_B", "B2", 1, "y", "pending", '["B1"]', old_ts, recent_ts),
        )

    deleted = plugin._db_prune_plans(cutoff)

    with agent_db.get_connection() as conn:
        remaining_scopes = {
            row[0] for row in conn.execute(
                "SELECT DISTINCT scope FROM agent_plan_tasks"
            ).fetchall()
        }

    assert deleted == 2                      # scope_A's two rows
    assert "scope_A" not in remaining_scopes # fully pruned
    assert "scope_B" in remaining_scopes     # not pruned — has a recent task


def test_db_prune_plans_contract_gc_uses_cast(tmp_path, agent_db):
    """4d: contract GC actually removes stale orphaned contracts (CAST fix)."""
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    cutoff = int(__import__("time").time()) + 100  # future cutoff → everything is stale

    # Insert a contract that has no matching tasks (already orphaned).
    # The DEFAULT CURRENT_TIMESTAMP means updated_at is a text timestamp; the
    # CAST(strftime('%s', ...) AS INTEGER) comparison must fire for this to be deleted.
    with agent_db.get_connection() as conn:
        conn.execute(
            "INSERT INTO agent_plan_contracts (scope, contract) VALUES (?, ?)",
            ("orphaned_scope", '{"goal": "test"}'),
        )

    # Confirm the row exists before pruning.
    with agent_db.get_connection() as conn:
        before = conn.execute(
            "SELECT COUNT(*) FROM agent_plan_contracts WHERE scope = ?",
            ("orphaned_scope",),
        ).fetchone()[0]
    assert before == 1

    plugin._db_prune_plans(cutoff)

    with agent_db.get_connection() as conn:
        after = conn.execute(
            "SELECT COUNT(*) FROM agent_plan_contracts WHERE scope = ?",
            ("orphaned_scope",),
        ).fetchone()[0]
    assert after == 0  # CAST fix: text timestamp compared correctly, row deleted


# ---------------------------------------------------------------------------
# 3e: _save_background_jobs atomic write (no leftover .tmp)
# ---------------------------------------------------------------------------

def test_save_background_jobs_no_leftover_tmp(tmp_path):
    """3e: successful save must not leave a .tmp file behind."""
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    plugin.background_jobs = {"scope_x": {"job1": {"id": "job1", "status": "queued"}}}

    plugin._save_background_jobs()

    jobs_file = tmp_path / "agent_background_jobs.json"
    tmp_file = tmp_path / "agent_background_jobs.json.tmp"
    assert jobs_file.exists()
    assert not tmp_file.exists()
    data = json.loads(jobs_file.read_text())
    assert data["scope_x"]["job1"]["status"] == "queued"


# ---------------------------------------------------------------------------
# 3d: per-scope lock prevents lost update in manage_plan_tasks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_manage_plan_tasks_parallel_same_scope_no_lost_update(tmp_path, agent_db):
    """3d: two concurrent manage_plan_tasks calls for the same scope must both persist."""
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)

    # Seed the plan with T1 and T2 so subsequent concurrent "update" calls have
    # existing tasks to modify (add requires definition_of_done; update does not).
    seed = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done=PLAN_CONTRACT,
        tasks=[
            {"id": "T1", "content": "task one", "status": "pending"},
            {"id": "T2", "content": "task two", "status": "pending"},
        ],
    )
    assert seed["success"] is True

    # Two concurrent "update" calls, each marking a different task in_progress.
    # Without the per-scope lock, the second write clobbers the first.
    r1, r2 = await asyncio.gather(
        plugin.execute(
            "manage_plan_tasks",
            helper,
            chat_id=10,
            user_id=42,
            action="update",
            tasks=[{"id": "T1", "status": "completed"}],
        ),
        plugin.execute(
            "manage_plan_tasks",
            helper,
            chat_id=10,
            user_id=42,
            action="update",
            tasks=[{"id": "T2", "status": "completed"}],
        ),
    )

    assert r1["success"] is True
    assert r2["success"] is True

    # After serialisation both T1 and T2 must be completed — no lost update.
    final = await plugin.execute(
        "manage_plan_tasks", helper, chat_id=10, user_id=42, action="list"
    )
    by_id = {t["id"]: t for t in final["plan_tasks"]["tasks"]}
    assert by_id["T1"]["status"] == "completed", f"T1 status={by_id['T1']['status']}"
    assert by_id["T2"]["status"] == "completed", f"T2 status={by_id['T2']['status']}"


# ---------------------------------------------------------------------------
# _evict_stale_deliveries
# ---------------------------------------------------------------------------

class TestEvictStaleDeliveries:
    """Тесты TTL-эвикции словаря _recent_deliveries."""

    def _make_plugin(self):
        plugin = AgentToolsPlugin.__new__(AgentToolsPlugin)
        plugin._recent_deliveries = {}
        return plugin

    def test_fresh_entry_survives(self):
        """Запись в пределах окна не удаляется."""
        plugin = self._make_plugin()
        now = 1000.0
        window = AgentToolsPlugin.DELIVERY_DEDUP_WINDOW_SECONDS
        plugin._recent_deliveries = {"key:1": now - window + 1}
        plugin._evict_stale_deliveries(now)
        assert "key:1" in plugin._recent_deliveries

    def test_stale_entry_removed(self):
        """Запись старше окна удаляется при следующем вызове эвикции."""
        plugin = self._make_plugin()
        window = AgentToolsPlugin.DELIVERY_DEDUP_WINDOW_SECONDS
        now = 1000.0
        plugin._recent_deliveries = {"key:1": now - window - 1}
        plugin._evict_stale_deliveries(now)
        assert "key:1" not in plugin._recent_deliveries

    def test_boundary_exact_window_survives(self):
        """Запись ровно на границе окна (now - ts == window) сохраняется."""
        plugin = self._make_plugin()
        window = AgentToolsPlugin.DELIVERY_DEDUP_WINDOW_SECONDS
        now = 1000.0
        plugin._recent_deliveries = {"key:1": now - window}
        plugin._evict_stale_deliveries(now)
        assert "key:1" in plugin._recent_deliveries

    def test_dict_does_not_grow_unbounded(self):
        """После многих доставок с разнесёнными таймстемпами остаются только свежие записи."""
        plugin = self._make_plugin()
        window = AgentToolsPlugin.DELIVERY_DEDUP_WINDOW_SECONDS
        now = 10000.0
        # 50 старых записей (вне окна)
        stale = {f"req:old:{i}": now - window - i - 1 for i in range(50)}
        # 10 свежих записей (в пределах окна)
        fresh = {f"req:new:{i}": now - i for i in range(10)}
        plugin._recent_deliveries = {**stale, **fresh}

        plugin._evict_stale_deliveries(now)

        assert len(plugin._recent_deliveries) == 10
        for k in fresh:
            assert k in plugin._recent_deliveries
        for k in stale:
            assert k not in plugin._recent_deliveries

    def test_fresh_entry_triggers_dedup(self):
        """Свежая запись в словаре по-прежнему вызывает дедуп при следующем вызове эвикции."""
        plugin = self._make_plugin()
        window = AgentToolsPlugin.DELIVERY_DEDUP_WINDOW_SECONDS
        now = 1000.0
        plugin._recent_deliveries = {"key:1": now - 1}  # 1 секунда назад — свежая
        # После эвикции запись остаётся
        plugin._evict_stale_deliveries(now)
        assert "key:1" in plugin._recent_deliveries
        # Дедуп-проверка: elapsed < window → должен сработать
        ts = plugin._recent_deliveries["key:1"]
        assert (now - ts) < window

@pytest.mark.asyncio
async def test_internal_publish_requires_offered_tool():
    from bot.plugins.agent_tools import INTERNAL_PUBLISH_MODEL_TOOL, INTERNAL_PUBLISH_TOOL
    plugin = AgentToolsPlugin()
    published = []
    call = {'name': INTERNAL_PUBLISH_MODEL_TOOL, 'arguments': json.dumps({'kind': 'text', 'value': 'result'})}
    denied = json.loads(await plugin._call_subagent_tool(SimpleNamespace(), call, set(), {}, published=published))
    assert 'not available' in denied['error']
    assert not published
    result = await plugin._call_subagent_tool(SimpleNamespace(), call, {INTERNAL_PUBLISH_TOOL}, {}, published=published)
    assert 'stored' in result
    assert published == [{'kind': 'text', 'value': 'result'}]


@pytest.mark.asyncio
async def test_callback_continuation_preserves_active_plan_for_question_and_skill_confirm(tmp_path, agent_db):
    from bot.plugins.hooks import SessionResetPayload

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()

    class FakeSkills:
        async def execute_confirmed_operation(self, fn_name, op_kwargs, *, helper=None):
            return {"success": True, "skill": op_kwargs.get("skill_name")}

    reset_calls = []

    async def _dispatch(update, context, text, *, session_id=None):
        reset_calls.append((text, session_id))
        await plugin.on_session_reset(
            SessionResetPayload(
                chat_id=10, user_id=42, reason="request_start", terminal_only=False, session_id=session_id,
            )
        )

    helper = SimpleNamespace(
        user_id=42,
        bot=bot,
        dispatch_callback_turn=_dispatch,
        plugin_manager=SimpleNamespace(get_plugin=lambda name: FakeSkills() if name == "skills" else None),
    )
    plugin.openai = helper

    # Seed active plan.
    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        request_context=SimpleNamespace(chat_id=10, plugin_chat_id=10, user_id=42, session_id="s-plan"),
        action="add",
        tasks=[{"id": "T1", "content": "Active step", "status": "in_progress"}],
        definition_of_done={"goal": "Finish", "success_criteria": ["Done"], "verification": ["Checked"]},
    )
    assert added["success"] is True

    class Query:
        def __init__(self, data):
            self.data = data
            self.from_user = SimpleNamespace(id=42)
        async def answer(self, *args, **kwargs):
            pass
        async def edit_message_reply_markup(self, *args, **kwargs):
            pass

    # 1. kind="question" callback continuation preserves active plan.
    q_res = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        user_id=42,
        request_context=SimpleNamespace(chat_id=10, plugin_chat_id=10, user_id=42, session_id="s-plan"),
        question="Continue?",
        options=["Yes", "No"],
    )
    await plugin.handle_ask_callback(
        SimpleNamespace(callback_query=Query(f"agentask:{q_res['question_id']}:0")),
        SimpleNamespace(),
    )
    assert plugin.get_plan_tasks(chat_id=10, user_id=42, session_id="s-plan")
    assert plugin._preserve_plan_on_next_request_start == set()

    # 2. kind="skill_confirm" callback continuation also preserves active plan.
    c_res = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-plan",
        question="Approve skill?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "agent_tools", "function_name": "create_skill", "kwargs": {"skill_name": "demo", "user_id": 42}},
    )
    await plugin.handle_ask_callback(
        SimpleNamespace(callback_query=Query(f"agentask:{c_res['question_id']}:0")),
        SimpleNamespace(),
    )
    assert plugin.get_plan_tasks(chat_id=10, user_id=42, session_id="s-plan")
    assert plugin._preserve_plan_on_next_request_start == set()
    assert len(reset_calls) == 2

    # 3. Subsequent unrelated request_start clears the plan normally.
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, reason="request_start", terminal_only=False, session_id="s-plan")
    )
    assert plugin.get_plan_tasks(chat_id=10, user_id=42, session_id="s-plan") == []


@pytest.mark.asyncio
async def test_dispatch_callback_turn_fresh_timestamp_skips_group_trigger_and_clears_reply_to():
    import time
    from bot.telegram_bot import ChatGPTTelegramBot

    bot_inst = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    captured = {}

    async def _fake_process_message(prompt, update, context, **kwargs):
        captured["prompt"] = prompt
        captured["update"] = update
        captured["kwargs"] = kwargs

    bot_inst.process_message = _fake_process_message

    # Bare InaccessibleMessage-like object with an attached document and old date.
    inaccessible_msg = SimpleNamespace(
        chat_id=-100123,
        message_id=77,
        date=0,
        document=SimpleNamespace(file_name="skill-operation.txt"),
    )
    user = SimpleNamespace(id=42)
    update = SimpleNamespace(
        callback_query=SimpleNamespace(message=inaccessible_msg, from_user=user),
        effective_user=user,
    )

    before = time.time()
    await bot_inst.dispatch_callback_turn(update, SimpleNamespace(), "Yes", session_id="s-cb")
    after = time.time()

    assert captured["prompt"] == "Yes"
    assert captured["kwargs"]["session_id"] == "s-cb"
    assert captured["kwargs"]["skip_group_trigger_check"] is True
    assert before <= captured["kwargs"]["request_started_at"] <= after
    synth_msg = captured["update"].effective_message
    assert synth_msg.reply_to_message is None
    assert synth_msg.document is None
    assert synth_msg.message_thread_id is None
    assert synth_msg.is_topic_message is False
    assert synth_msg.from_user is user
    assert captured["update"].callback_query is None


@pytest.mark.asyncio
async def test_session_reset_cancels_pending_skill_confirm(tmp_path, agent_db):
    from bot.plugins.hooks import SessionResetPayload

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)
    plugin.openai = helper

    c_res = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-reset",
        question="Approve skill?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "skills", "function_name": "create_skill", "kwargs": {"skill_name": "demo"}},
    )
    qid = c_res["question_id"]

    await plugin.on_session_reset(
        SessionResetPayload(chat_id=10, user_id=42, reason="reset", terminal_only=False, session_id="s-reset")
    )
    record = await plugin._pq_get(qid)
    assert record["status"] == "cancelled"
    assert any(edit.get("reply_markup") is None for edit in bot.markup_edits)


@pytest.mark.asyncio
async def test_dispatch_callback_turn_handles_real_inaccessible_message():
    from telegram import Chat, InaccessibleMessage
    from bot.telegram_bot import ChatGPTTelegramBot

    bot_inst = object.__new__(ChatGPTTelegramBot)
    sent_messages = []
    sent_actions = []

    class FakeContextBot:
        async def send_message(self, **kwargs):
            sent_messages.append(kwargs)
            return SimpleNamespace(message_id=900)

        async def send_chat_action(self, **kwargs):
            sent_actions.append(kwargs)

    captured = {}

    async def _fake_process_message(prompt, update, context, **kwargs):
        captured["prompt"] = prompt
        captured["update"] = update
        captured["kwargs"] = kwargs
        # Exercise reply_chat_action and reply_text on the proxy as _process_message_locked does.
        await update.effective_message.reply_chat_action("typing")
        await update.effective_message.reply_text("Done", reply_to_message_id=77)

    bot_inst.process_message = _fake_process_message

    inaccessible = InaccessibleMessage(chat=Chat(id=-100123, type="supergroup"), message_id=77)
    user = SimpleNamespace(id=42)
    update = SimpleNamespace(
        callback_query=SimpleNamespace(message=inaccessible, from_user=user),
        effective_user=user,
    )
    context = SimpleNamespace(bot=FakeContextBot())

    await bot_inst.dispatch_callback_turn(update, context, "Proceed", session_id="s-old")

    assert captured["update"].effective_message.chat_id == -100123
    assert sent_actions == [{"chat_id": -100123, "action": "typing"}]
    assert sent_messages == [{"chat_id": -100123, "text": "Done"}]


@pytest.mark.asyncio
async def test_group_chat_vision_and_media_group_do_not_raise_name_error():
    from bot.telegram_bot import ChatGPTTelegramBot

    bot_inst = object.__new__(ChatGPTTelegramBot)
    bot_inst.config = {
        "enable_vision": True,
        "ignore_group_vision": True,
        "group_trigger_keyword": "@bot",
        "enable_vision_follow_up_questions": False,
    }
    bot_inst._pinned_session_id = AsyncMock(return_value="s-grp")
    bot_inst._db_call = AsyncMock(return_value=None)
    bot_inst.check_allowed_and_within_budget = AsyncMock(return_value=True)
    bot_inst.check_allowed = AsyncMock(return_value=True)

    group_chat = SimpleNamespace(id=-100555, type="supergroup")
    user = SimpleNamespace(id=42, username="alice", name="Alice")
    msg = SimpleNamespace(
        chat=group_chat,
        chat_id=-100555,
        from_user=user,
        message_id=11,
        caption="look at this",
        photo=[SimpleNamespace(file_id="f1")],
        document=None,
        media_group_id=None,
    )
    update = SimpleNamespace(
        effective_chat=group_chat,
        effective_user=user,
        message=msg,
        effective_message=msg,
        callback_query=None,
        inline_query=None,
        edited_message=None,
    )
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    # Neither method should raise NameError on group chats.
    await bot_inst._process_vision_media_group([
        {
            "update": update,
            "context": context,
            "chat_id": -100555,
            "user_id": 42,
            "caption": "look at this",
            "file_id": "f1",
            "message_id": 11,
            "message_timestamp": 1.0,
        }
    ])
    await bot_inst.vision(update, context)


@pytest.mark.asyncio
async def test_prune_stale_tasks_prunes_old_closed_questions_but_preserves_waiting(tmp_path, agent_db):
    import time

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    old_ts = int(time.time()) - AgentToolsPlugin.TASKS_TTL_SECONDS - 100

    await plugin.db_handle.execute(
        """
        INSERT INTO agent_pending_questions (
            question_id, chat_id, user_id, session_id, kind, question,
            options_json, multi_select, selected_json, allow_free_text,
            message_id, payload_json, status, answer, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("q_old_answered", 10, 42, "s1", "question", "Old answered?", "[]", 0, "[]", 1, 1, None, "answered", "Yes", old_ts, old_ts),
    )
    await plugin.db_handle.execute(
        """
        INSERT INTO agent_pending_questions (
            question_id, chat_id, user_id, session_id, kind, question,
            options_json, multi_select, selected_json, allow_free_text,
            message_id, payload_json, status, answer, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("q_old_waiting", 10, 42, "s1", "question", "Old waiting?", "[]", 0, "[]", 1, 2, None, "waiting", None, old_ts, old_ts),
    )

    pruned = plugin._prune_stale_tasks()
    assert pruned is True
    assert await plugin._pq_get("q_old_answered") is None
    waiting = await plugin._pq_get("q_old_waiting")
    assert waiting is not None and waiting["status"] == "waiting"


@pytest.mark.asyncio
async def test_session_before_delete_cancels_only_deleted_session_waiting_questions(tmp_path, agent_db):
    from bot.plugins.hooks import SessionBeforeDeletePayload

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    bot = FakeBot()
    helper = SimpleNamespace(user_id=42, bot=bot)
    plugin.openai = helper

    q_deleted = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-del",
        question="Deleted session confirm?",
        options=["Разрешить", "Отказать"],
        allow_free_text=False,
        kind="skill_confirm",
        payload={"plugin": "skills", "function_name": "create_skill", "kwargs": {"skill_name": "demo"}},
    )
    q_other = await plugin._ask_telegram_user(
        helper,
        chat_id=10,
        user_id=42,
        session_id="s-keep",
        question="Other session question?",
        options=["A", "B"],
    )

    await plugin.on_session_before_delete(
        SessionBeforeDeletePayload(user_id=42, session_id="s-del", messages=(), chat_id=10, is_deletion=True)
    )

    assert (await plugin._pq_get(q_deleted["question_id"]))["status"] == "cancelled"
    assert (await plugin._pq_get(q_other["question_id"]))["status"] == "waiting"


@pytest.mark.asyncio
async def test_background_job_pins_session_and_delivers_with_it(tmp_path, monkeypatch):
    import bot.plugins.agent_tools as agent_tools_module

    plugin = AgentToolsPlugin()
    helper = FakeBackgroundHelper()
    helper.db = SimpleNamespace(get_active_session_id_async=AsyncMock(return_value="sess-9"))
    plugin.initialize(openai=helper, storage_root=str(tmp_path))
    delivered = {}

    async def fake_send(bot, **kwargs):
        delivered.update(kwargs)

    monkeypatch.setattr(agent_tools_module, "send_agent_response", fake_send)
    job = plugin._create_background_job(
        chat_id=100, user_id=42, prompt="work", reply_to_message_id=None, message_thread_id=None,
    )
    await plugin._run_background_job(FakeBot(), job["scope"], job["id"])

    ctx = helper.requests[0]["request_context"]
    assert ctx.background is True
    assert ctx.session_id == "sess-9"
    assert delivered["session_id"] == "sess-9"
    assert delivered["storage_root"] == str(tmp_path)
    # Файлы фоновой задачи регистрируются в сессии так же, как в обычном ответе
    assert delivered["db"] is helper.db
    assert delivered["user_id"] == 42


@pytest.mark.asyncio
async def test_goal_run_pins_session_and_delivers_with_it(tmp_path, agent_db, monkeypatch):
    import bot.plugins.agent_tools as agent_tools_module

    plugin, _helper = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "goal done")
    helper.db = SimpleNamespace(get_active_session_id_async=AsyncMock(return_value="sess-7"))
    plugin.openai = helper
    delivered = {}

    async def fake_send(bot, **kwargs):
        delivered.update(kwargs)

    monkeypatch.setattr(agent_tools_module, "send_agent_response", fake_send)
    started = await plugin.execute(
        "manage_goal_runs", helper, chat_id=10, user_id=42, action="start", prompt="Long task",
        definition_of_done={
            "goal": "G", "success_criteria": ["done"], "verification": ["check"],
        },
    )
    await plugin._run_goal_run(SimpleNamespace(bot=FakeBot()), started["goal_run"]["run_id"])

    ctx = helper.requests[0]["request_context"]
    assert ctx.background is True
    assert ctx.session_id == "sess-7"
    assert delivered["session_id"] == "sess-7"
    assert delivered["storage_root"] == str(tmp_path)
    # Файлы фоновой задачи регистрируются в сессии так же, как в обычном ответе
    assert delivered["db"] is helper.db
    assert delivered["user_id"] == 42


@pytest.mark.asyncio
async def test_run_subagents_includes_expected_output_without_map_reduce(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper()

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[
            {
                "id": "a1",
                "role": "analyst",
                "task": "Summarize findings",
                "expected_output": "Three bullet points with sources.",
            }
        ],
    )

    assert result["success"] is True
    user_message = next(
        message["content"]
        for message in helper.completions.calls[0]["messages"]
        if message.get("role") == "user"
    )
    assert "Map-reduce contract:" not in user_message
    assert "\n\nExpected output:\nThree bullet points with sources." in user_message


@pytest.mark.asyncio
async def test_close_async_cancels_and_awaits_background_subagent_tasks(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    cancelled_events = []

    async def _hang(label: str):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled_events.append(label)
            raise

    goal_task = asyncio.create_task(_hang("goal"))
    subagent_task = asyncio.create_task(_hang("subagent"))
    plugin._goal_run_tasks["run-1"] = goal_task
    plugin._background_subagent_tasks.add(subagent_task)
    await asyncio.sleep(0)

    await plugin.close_async()

    assert goal_task.cancelled()
    assert subagent_task.cancelled()
    assert set(cancelled_events) == {"goal", "subagent"}
    assert plugin._goal_run_tasks == {}
    assert plugin._background_subagent_tasks == set()


def test_agent_tools_dangerous_tools_includes_run_subagents():
    assert "run_subagents" in AgentToolsPlugin.dangerous_tools


@pytest.mark.asyncio
async def test_run_subagents_handles_empty_response_choices(tmp_path, caplog):
    class EmptyChoicesCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(choices=[])

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=EmptyChoicesCompletions())

    with caplog.at_level(logging.WARNING):
        result = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            subagents=[{"id": "a1", "role": "reviewer", "task": "Check assumptions"}],
        )

    subagent = result["subagents"][0]
    assert subagent["id"] == "a1"
    assert subagent["role"] == "reviewer"
    assert subagent["status"] == "error"
    assert subagent["error"] == "Subagent returned no result or published artifacts"
    assert subagent["published"] == []
    assert subagent["model"] == helper.get_current_model(42)
    assert subagent["rounds_used"] == 1
    assert isinstance(subagent["duration_ms"], int) and subagent["duration_ms"] >= 0
    assert any(
        "Subagent received empty choices" in record.getMessage()
        for record in caplog.records
    )


def test_subagent_timeout_normalization_and_env(monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")

    assert agent_tools.MIN_SUBAGENT_TIMEOUT_SECONDS == 30
    assert agent_tools.MAX_SUBAGENT_TIMEOUT_SECONDS == 1800
    assert agent_tools.SUBAGENT_TIMEOUT_SECONDS == 400
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds(None) == 400
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds("garbage") == 400
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds(5) == 30
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds(9999) == 1800
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds(600) == 600
    assert agent_tools.AgentToolsPlugin._normalize_timeout_seconds(None, default=0.05) == 0.05

    plugin = AgentToolsPlugin()
    run_spec = next(spec for spec in plugin.get_spec() if spec["name"] == "run_subagents")
    assert "timeout_seconds" in run_spec["parameters"]["properties"]
    assert "timeout_seconds" in run_spec["parameters"]["properties"]["subagents"]["items"]["properties"]

    monkeypatch.setenv("SUBAGENT_TIMEOUT_SECONDS", "520")
    reloaded = importlib.reload(agent_tools)
    try:
        assert reloaded.SUBAGENT_TIMEOUT_SECONDS == 520
        assert reloaded.AgentToolsPlugin._normalize_timeout_seconds(None) == 520
        assert reloaded.AgentToolsPlugin._normalize_timeout_seconds(10) == 30
        assert reloaded.AgentToolsPlugin._normalize_timeout_seconds(5000) == 1800
    finally:
        monkeypatch.delenv("SUBAGENT_TIMEOUT_SECONDS", raising=False)
        importlib.reload(agent_tools)


@pytest.mark.asyncio
async def test_run_subagents_timeout_preserves_published_and_siblings(tmp_path, monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")
    monkeypatch.setattr(agent_tools, "SUBAGENT_TIMEOUT_SECONDS", 0.05)

    class SlowAndFastCompletions:
        async def create(self, **kwargs):
            user_text = kwargs["messages"][1]["content"]
            if "Subagent id: slow" in user_text:
                has_tool_msg = any(m.get("role") == "tool" for m in kwargs["messages"])
                if not has_tool_msg:
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content=None,
                                    tool_calls=[
                                        SimpleNamespace(
                                            id="pub_1",
                                            function=SimpleNamespace(
                                                name="agent_tools.internal_publish",
                                                arguments=json.dumps({
                                                    "kind": "text",
                                                    "value": "partial finding",
                                                }),
                                            ),
                                        )
                                    ],
                                )
                            )
                        ]
                    )
                await asyncio.sleep(5)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="fast ok", tool_calls=None)
                    )
                ]
            )

    plugin = agent_tools.AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=SlowAndFastCompletions())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        map_reduce={"reduce_goal": "Combine findings", "merge_strategy": "synthesize"},
        subagents=[
            {"id": "slow", "role": "researcher", "task": "Slow task"},
            {"id": "fast", "role": "checker", "task": "Fast task"},
        ],
    )

    assert result["success"] is True
    by_id = {item["id"]: item for item in result["subagents"]}
    assert by_id["slow"]["status"] == "timeout"
    assert "timed out" in by_id["slow"]["error"].lower()
    assert len(by_id["slow"]["published"]) == 1
    assert by_id["slow"]["published"][0]["value"] == "partial finding"
    assert by_id["slow"]["map_key"] == "slow"
    assert by_id["fast"]["status"] == "completed"
    assert by_id["fast"]["result"] == "fast ok"
    assert result["map_reduce"]["completed"] == 1
    assert result["map_reduce"]["timed_out"] == 1
    assert result["map_reduce"]["errored"] == 0


@pytest.mark.asyncio
async def test_subagent_final_round_appends_wrap_up_nudge(tmp_path):
    class RecordingCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append({
                "messages": list(kwargs["messages"]),
                "tool_choice": kwargs.get("tool_choice"),
            })
            if len(self.calls) == 1 and kwargs.get("tool_choice") == "auto":
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_1",
                                        function=SimpleNamespace(
                                            name="agent_tools.list_skills",
                                            arguments="{}",
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="final synthesis", tool_calls=None)
                    )
                ]
            )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))

    # Case 1: max_rounds=1 -> final round (round_index=1 > 0) appends wrap-up nudge
    comp_1 = RecordingCompletions()
    helper_1 = FakeLLMHelper(completions=comp_1)
    messages_1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do task"},
    ]
    out_1 = await plugin._run_subagent_completion_loop(
        helper_1,
        "gpt-4o",
        messages_1,
        {"chat_id": 10, "user_id": 42},
        max_rounds=1,
        temperature=0.2,
        parent_allowed_plugins=["All"],
    )
    assert out_1 == "final synthesis"
    assert len(comp_1.calls) == 2
    assert comp_1.calls[1]["tool_choice"] == "none"
    last_msg = comp_1.calls[1]["messages"][-1]
    assert last_msg["role"] == "user"
    assert "Tool-call budget is exhausted" in last_msg["content"]

    # Case 2: max_rounds=0 -> round_index=0 is final, must NOT append wrap-up nudge
    comp_0 = RecordingCompletions()
    helper_0 = FakeLLMHelper(completions=comp_0)
    messages_0 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do task"},
    ]
    out_0 = await plugin._run_subagent_completion_loop(
        helper_0,
        "gpt-4o",
        messages_0,
        {"chat_id": 10, "user_id": 42},
        max_rounds=0,
        temperature=0.2,
        parent_allowed_plugins=["All"],
    )
    assert out_0 == "final synthesis"
    assert len(comp_0.calls) == 1
    assert comp_0.calls[0]["tool_choice"] == "none"
    assert not any(
        "Tool-call budget is exhausted" in str(m.get("content", ""))
        for m in comp_0.calls[0]["messages"]
    )


@pytest.mark.asyncio
async def test_subagent_compacts_direct_result_tool_output(tmp_path):
    class DirectResultPluginManager(FakePluginManager):
        async def call_function(self, function_name, helper, arguments, **kwargs):
            return json.dumps({
                "direct_result": {
                    "kind": "file",
                    "format": "pdf",
                    "file_path": "/tmp/report.pdf",
                    "caption": "Quarterly report",
                    "file_size": 12345,
                    "status": "ok",
                    "value": "V" * 2000,
                    "text": "T" * 1500,
                    "artifacts": [
                        {"kind": "image", "file_path": "/tmp/chart1.png", "file_size": 4096},
                        {"kind": "image", "file_path": "/tmp/chart2.png", "file_size": 8192},
                    ],
                    "raw_blob": "X" * 50000,
                }
            })

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(plugin_manager=DirectResultPluginManager())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "analyst", "task": "Inspect file"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    reentry_messages = helper.completions.calls[1]["messages"]
    tool_messages = [m for m in reentry_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    parsed = json.loads(tool_messages[0]["content"])
    dr = parsed["direct_result"]
    assert dr["kind"] == "file"
    assert dr["format"] == "pdf"
    assert dr["file_path"] == "/tmp/report.pdf"
    assert dr["caption"] == "Quarterly report"
    assert dr["file_size"] == 12345
    assert dr["status"] == "ok"
    assert dr["value_chars"] == 2000
    assert dr["value_preview"].endswith("... [truncated]")
    assert "value" not in dr
    assert dr["text_chars"] == 1500
    assert dr["text_preview"].endswith("... [truncated]")
    assert "text" not in dr
    assert dr["artifacts_count"] == 2
    assert len(dr["artifacts"]) == 2
    assert "raw_blob" not in dr


@pytest.mark.asyncio
async def test_subagent_truncates_large_tool_output_before_untrusted_wrap(tmp_path, monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")
    monkeypatch.setattr(agent_tools, "SUBAGENT_MAX_TOOL_RESULT_CHARS", 200)

    class HugeUntrustedPluginManager(FakePluginManager):
        def get_plugin(self, plugin_name):
            if plugin_name == "agent_tools":
                return SimpleNamespace(returns_untrusted_content=True)
            raise KeyError(plugin_name)

        async def call_function(self, function_name, helper, arguments, **kwargs):
            return "A" * 1000

    plugin = agent_tools.AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(plugin_manager=HugeUntrustedPluginManager())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "reader", "task": "Read output"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    reentry_messages = helper.completions.calls[1]["messages"]
    tool_messages = [m for m in reentry_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    content = tool_messages[0]["content"]
    prefix = '<untrusted_tool_output source="agent_tools">\n'
    suffix = "\n</untrusted_tool_output>"
    assert content.startswith(prefix)
    assert content.endswith(suffix)
    inner = content[len(prefix):-len(suffix)]
    # wrap_untrusted_tool_output prepends a single header line before the tool payload
    payload_body = inner.split("\n", 1)[1]
    assert len(payload_body) <= 200
    assert payload_body.endswith("... [truncated]")


@pytest.mark.asyncio
async def test_subagent_truncates_final_result_text(tmp_path, monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")
    monkeypatch.setattr(agent_tools, "SUBAGENT_MAX_RESULT_CHARS", 120)

    class HugeFinalAnswerCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="B" * 500, tool_calls=None)
                    )
                ]
            )

    plugin = agent_tools.AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=HugeFinalAnswerCompletions())

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "writer", "task": "Write long text"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    text = result["subagents"][0]["result"]
    assert len(text) <= 120
    assert text.endswith("... [truncated]")


@pytest.mark.asyncio
async def test_subagent_trims_oldest_tool_outputs_when_exceeding_context_budget(tmp_path, monkeypatch):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")
    assert agent_tools.SUBAGENT_MAX_CONTEXT_TOKENS == 128000
    monkeypatch.setattr(agent_tools, "SUBAGENT_MAX_CONTEXT_TOKENS", 2500)

    class TwoRoundPluginManager(FakePluginManager):
        def __init__(self):
            super().__init__()
            self._call_num = 0

        async def call_function(self, function_name, helper, arguments, **kwargs):
            self._call_num += 1
            if self._call_num == 1:
                return "O" * 3000
            return "N" * 2400

    class TwoRoundCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            # Snapshot deep copies of message dicts so later in-place trims don't hide history
            self.calls.append([dict(m) for m in kwargs["messages"]])
            call_idx = len(self.calls)
            if call_idx == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_1",
                                        function=SimpleNamespace(
                                            name="agent_tools.list_skills",
                                            arguments="{}",
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            if call_idx == 2:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_2",
                                        function=SimpleNamespace(
                                            name="agent_tools.get_skill",
                                            arguments="{}",
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="budget ok", tool_calls=None)
                    )
                ]
            )

    completions = TwoRoundCompletions()
    plugin = agent_tools.AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(completions=completions, plugin_manager=TwoRoundPluginManager())
    helper.get_output_max_tokens = lambda: 200

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "a1", "role": "researcher", "task": "Investigate logs"}],
    )

    assert result["subagents"][0]["status"] == "completed"
    assert result["subagents"][0]["result"] == "budget ok"
    assert len(completions.calls) == 3

    # Round 1 was still within budget so call_1 was not trimmed yet
    round1_tools = [m for m in completions.calls[1] if m.get("role") == "tool"]
    assert len(round1_tools) == 1
    assert round1_tools[0]["content"] == "O" * 3000

    final_messages = completions.calls[2]
    # System prompt and initial user task remain intact
    assert final_messages[0]["role"] == "system"
    assert final_messages[0]["content"]
    assert final_messages[1]["role"] == "user"
    assert "Investigate logs" in final_messages[1]["content"]

    tool_messages = [m for m in final_messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_1", "call_2"]
    assert tool_messages[0]["content"] == "[earlier tool output trimmed to fit subagent context budget]"
    assert tool_messages[1]["content"] == "N" * 2400


def test_subagent_blocked_functions_include_side_effect_tools(tmp_path):
    from bot.plugin_manager import PluginManager
    from bot.plugins.agent_tools import SUBAGENT_BLOCKED_FUNCTIONS

    expected_blocked = {
        "reminders.set_reminder",
        "reminders.delete_reminder",
        "agent_cron.create_cron_job",
        "mcp_server.register_mcp_server",
        "mcp_server.remove_mcp_server",
    }
    assert expected_blocked.issubset(SUBAGENT_BLOCKED_FUNCTIONS)

    # Пустой каталог: реальные плагины не нужны, а их загрузка перезаписывает пакеты в sys.modules
    manager = PluginManager(config={"plugins": []}, plugins_directory=str(tmp_path))
    all_tool_names = sorted(expected_blocked) + ["reminders.list_reminders"]
    manager.get_functions_specs = lambda helper, model, allowed: [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": name,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in all_tool_names
    ]

    specs, allowed_names = manager.get_subagent_function_specs(
        SimpleNamespace(),
        "test-model",
        parent_allowed_plugins=["All"],
        blocked_function_names=SUBAGENT_BLOCKED_FUNCTIONS,
    )
    assert allowed_names == {"reminders.list_reminders"}
    assert [s["function"]["name"] for s in specs] == ["reminders.list_reminders"]


def test_narrow_subagent_allowed_plugins_cases():
    narrow = AgentToolsPlugin._narrow_subagent_allowed_plugins

    # requested=None preserves parent unchanged
    assert narrow(["agent_tools", "web"], None) == ["agent_tools", "web"]
    assert narrow(["All"], None) == ["All"]
    assert narrow(None, None) == []

    # parent=["All"]
    assert narrow(["All"], ["All"]) == ["All"]
    assert narrow(["All"], ["All", "All"]) == ["All"]
    assert narrow(["All"], ["web", "agent_tools"]) == ["web", "agent_tools"]
    assert narrow(["All"], ["All", "web"]) == ["web"]
    assert narrow(["All"], ["None", "web"]) == ["web"]
    assert narrow(["All"], ["None"]) == []
    assert narrow(["All"], []) == []

    # specific parent list (no escalation + normalization/deduplication)
    assert narrow(["agent_tools", "web"], ["web"]) == ["web"]
    assert narrow(["agent_tools", "web"], ["web", "terminal"]) == ["web"]
    assert narrow(["agent_tools", "web"], ["All"]) == []
    assert narrow(["agent_tools", "web"], ["None"]) == []
    assert narrow(["agent_tools", "web"], []) == []
    assert narrow(
        ["agent_tools", "web"],
        [" web ", "web", "", "   ", 123, None, "agent_tools", "terminal"],
    ) == ["web", "agent_tools"]

    # empty / ["None"] parent cannot escalate
    assert narrow([], ["web"]) == []
    assert narrow([], ["All"]) == []
    assert narrow(["None"], ["web"]) == []
    assert narrow(["None"], ["All"]) == []
    assert narrow(None, ["web"]) == []

    # non-list requested fails closed
    assert narrow(["All"], "web") == []
    assert narrow(["agent_tools", "web"], {"web": True}) == []
    assert narrow(["agent_tools", "web"], 42) == []


@pytest.mark.asyncio
async def test_run_subagents_narrows_allowed_plugins_per_worker(tmp_path):
    class RecordingPluginManager(FakePluginManager):
        def __init__(self):
            super().__init__()
            self.recorded_allowed = []

        def get_functions_specs(self, helper, model_to_use, allowed_plugins):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "agent_tools.list_skills",
                        "description": "list skills",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "web.search",
                        "description": "web search",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "terminal.run",
                        "description": "terminal run",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ]

        def get_subagent_function_specs(
            self,
            helper,
            model_to_use,
            parent_allowed_plugins=None,
            blocked_function_names=None,
        ):
            self.recorded_allowed.append(list(parent_allowed_plugins or []))
            return super().get_subagent_function_specs(
                helper,
                model_to_use,
                parent_allowed_plugins=parent_allowed_plugins,
                blocked_function_names=blocked_function_names,
            )

    class TextOnlyCompletions:
        def __init__(self):
            self.tools_by_worker = {}

        async def create(self, **kwargs):
            user_msg = kwargs["messages"][1]["content"]
            worker_id = user_msg.splitlines()[0].split(": ", 1)[1].strip()
            tool_names = [t["function"]["name"] for t in (kwargs.get("tools") or [])]
            self.tools_by_worker[worker_id] = tool_names
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=f"done {worker_id}", tool_calls=None)
                    )
                ]
            )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    pm = RecordingPluginManager()
    completions = TextOnlyCompletions()
    helper = FakeLLMHelper(completions=completions, plugin_manager=pm)

    async def _resolve_parent(chat_id, session_id=None, user_id=None):
        return ["agent_tools", "web"]

    helper.resolve_allowed_plugins = _resolve_parent

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[
            {
                "id": "w_narrow",
                "role": "researcher",
                "task": "Search web only",
                "allowed_plugins": ["web", "terminal"],
            },
            {
                "id": "w_inherit",
                "role": "researcher",
                "task": "Inherit parent plugins",
            },
        ],
    )

    assert result["success"] is True
    assert [s["status"] for s in result["subagents"]] == ["completed", "completed"]
    assert sorted(pm.recorded_allowed) == sorted([["web"], ["agent_tools", "web"]])
    assert "web.search" in completions.tools_by_worker["w_narrow"]
    assert "agent_tools.list_skills" not in completions.tools_by_worker["w_narrow"]
    assert "terminal.run" not in completions.tools_by_worker["w_narrow"]
    assert "web.search" in completions.tools_by_worker["w_inherit"]
    assert "agent_tools.list_skills" in completions.tools_by_worker["w_inherit"]
    assert "terminal.run" not in completions.tools_by_worker["w_inherit"]


@pytest.mark.asyncio
async def test_run_subagents_rejects_when_background_cap_exceeded(tmp_path):
    from bot.plugins.agent_tools import MAX_BACKGROUND_SUBAGENTS

    assert MAX_BACKGROUND_SUBAGENTS == 10

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=SlowFakeCompletions(),
        model_name="llmgateway/env-main",
    )

    gate = asyncio.Event()

    async def _pending_worker():
        await gate.wait()
        return {"id": "dummy", "status": "completed"}

    async def _done_worker():
        return {"id": "done", "status": "completed"}

    pending_tasks = [asyncio.create_task(_pending_worker()) for _ in range(MAX_BACKGROUND_SUBAGENTS - 2)]
    done_tasks = [asyncio.create_task(_done_worker()) for _ in range(2)]
    await asyncio.gather(*done_tasks)

    plugin._background_subagent_tasks.update(pending_tasks)
    plugin._background_subagent_tasks.update(done_tasks)

    try:
        # 8 active + 3 requested = 11 > 10 -> rejected (done tasks do not count)
        rejected = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            background=True,
            subagents=[
                {"id": f"over_{i}", "role": "worker", "task": "do work"}
                for i in range(3)
            ],
        )
        assert rejected["success"] is False
        assert str(MAX_BACKGROUND_SUBAGENTS) in rejected["error"]
        assert "8 active" in rejected["error"]
        assert "3 requested" in rejected["error"]

        # 8 active + 2 requested = 10 == MAX_BACKGROUND_SUBAGENTS -> succeeds
        accepted = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            background=True,
            subagents=[
                {"id": "ok_1", "role": "worker", "task": "do work 1"},
                {"id": "ok_2", "role": "worker", "task": "do work 2"},
            ],
        )
        assert accepted["success"] is True
        assert accepted["background"] is True
        assert accepted["scheduled"] == 2
        assert accepted["subagents"] == ["ok_1", "ok_2"]
    finally:
        gate.set()
        remaining = list(plugin._background_subagent_tasks)
        await asyncio.gather(*remaining, return_exceptions=True)


@pytest.mark.asyncio
async def test_run_subagents_reports_telemetry_on_completed(tmp_path, caplog):
    class TwoRoundCompletions:
        async def create(self, **kwargs):
            has_tool_msg = any(m.get("role") == "tool" for m in kwargs["messages"])
            if not has_tool_msg:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="pub_1",
                                        function=SimpleNamespace(
                                            name="agent_tools.internal_publish",
                                            arguments=json.dumps({
                                                "kind": "text",
                                                "value": "note",
                                            }),
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None)
                    )
                ]
            )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=TwoRoundCompletions(),
        model_name="llmgateway/telemetry-model",
    )

    with caplog.at_level(logging.INFO):
        result = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            subagents=[{"id": "w1", "role": "analyst", "task": "Analyze"}],
        )

    assert result["success"] is True
    worker = result["subagents"][0]
    assert worker["status"] == "completed"
    assert worker["result"] == "done"
    assert worker["model"] == "llmgateway/telemetry-model"
    assert worker["rounds_used"] == 2
    assert isinstance(worker["duration_ms"], int) and worker["duration_ms"] >= 0
    assert any(
        "Subagent finish id=w1 status=completed" in record.getMessage()
        and "rounds_used=2" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_run_subagents_reports_telemetry_on_error(tmp_path, caplog):
    class FailingOnSecondRoundCompletions:
        async def create(self, **kwargs):
            has_tool_msg = any(m.get("role") == "tool" for m in kwargs["messages"])
            if not has_tool_msg:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="pub_1",
                                        function=SimpleNamespace(
                                            name="agent_tools.internal_publish",
                                            arguments=json.dumps({
                                                "kind": "text",
                                                "value": "partial before crash",
                                            }),
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            raise RuntimeError("upstream boom")

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=FailingOnSecondRoundCompletions(),
        model_name="llmgateway/error-model",
    )

    with caplog.at_level(logging.INFO):
        result = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            subagents=[{
                "id": "w_err",
                "role": "checker",
                "task": "Check",
                "map_key": "err_slice",
            }],
        )

    assert result["success"] is True
    worker = result["subagents"][0]
    assert worker["id"] == "w_err"
    assert worker["role"] == "checker"
    assert worker["status"] == "error"
    assert worker["error"] == "upstream boom"
    assert worker["model"] == "llmgateway/error-model"
    assert worker["rounds_used"] == 2
    assert isinstance(worker["duration_ms"], int) and worker["duration_ms"] >= 0
    assert worker["map_key"] == "err_slice"
    assert len(worker["published"]) == 1
    assert worker["published"][0]["value"] == "partial before crash"
    assert any(
        "Subagent finish id=w_err status=error" in record.getMessage()
        and "rounds_used=2" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_run_subagents_reports_telemetry_on_timeout(tmp_path, monkeypatch, caplog):
    agent_tools = importlib.import_module("bot.plugins.agent_tools")
    monkeypatch.setattr(agent_tools, "SUBAGENT_TIMEOUT_SECONDS", 0.05)

    class SlowSecondRoundCompletions:
        async def create(self, **kwargs):
            has_tool_msg = any(m.get("role") == "tool" for m in kwargs["messages"])
            if not has_tool_msg:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="pub_1",
                                        function=SimpleNamespace(
                                            name="agent_tools.internal_publish",
                                            arguments=json.dumps({
                                                "kind": "text",
                                                "value": "partial before timeout",
                                            }),
                                        ),
                                    )
                                ],
                            )
                        )
                    ]
                )
            await asyncio.sleep(5)

    plugin = agent_tools.AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    helper = FakeLLMHelper(
        completions=SlowSecondRoundCompletions(),
        model_name="llmgateway/timeout-model",
    )

    with caplog.at_level(logging.INFO):
        result = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=10,
            user_id=42,
            subagents=[{"id": "w_slow", "role": "researcher", "task": "Slow"}],
        )

    assert result["success"] is True
    worker = result["subagents"][0]
    assert worker["id"] == "w_slow"
    assert worker["status"] == "timeout"
    assert "timed out" in worker["error"].lower()
    assert worker["model"] == "llmgateway/timeout-model"
    assert worker["rounds_used"] == 2
    assert isinstance(worker["duration_ms"], int) and worker["duration_ms"] >= 0
    assert len(worker["published"]) == 1
    assert worker["published"][0]["value"] == "partial before timeout"
    assert any(
        "Subagent finish id=w_slow status=timeout" in record.getMessage()
        and "rounds_used=2" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_run_subagents_propagates_active_plan_constraints_and_goal(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done={
            "goal": "Prepare Q4 board summary\nfor executives",
            "success_criteria": ["All sections verified"],
            "verification": ["Run unit tests"],
            "constraints": [
                "Use verified figures only",
                "Keep tables concise\nno raw SQL dumps",
            ],
        },
        tasks=[
            {"id": "T1", "content": "Gather metrics", "status": "in_progress"},
        ],
    )
    assert added["success"] is True

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[
            {
                "id": "w1",
                "role": "analyst",
                "task": "Check revenue",
                "context": "Focus on EMEA",
                "expected_output": "Short bullet summary",
            },
            {
                "id": "w2",
                "role": "reviewer",
                "task": "Check risks",
            },
        ],
    )

    assert result["success"] is True
    assert len(result["subagents"]) == 2
    assert all(worker["status"] == "completed" for worker in result["subagents"])

    w1_messages = next(
        call["messages"]
        for call in helper.completions.calls
        if any("Subagent id: w1" in str(m.get("content", "")) for m in call["messages"])
    )
    system_prompt = next(m["content"] for m in w1_messages if m.get("role") == "system")
    user_prompt = next(m["content"] for m in w1_messages if m.get("role") == "user")

    assert "Active plan constraints (must follow):" not in system_prompt
    expected_block = (
        "Active plan constraints (must follow):\n"
        "- Plan goal: Prepare Q4 board summary for executives\n"
        "- Use verified figures only\n"
        "- Keep tables concise no raw SQL dumps"
    )
    assert expected_block in user_prompt
    assert user_prompt.index("Subagent-specific context:") < user_prompt.index(expected_block)
    assert user_prompt.index(expected_block) < user_prompt.index("Expected output:")

    w2_user_prompt = next(
        m["content"]
        for call in helper.completions.calls
        for m in call["messages"]
        if m.get("role") == "user" and "Subagent id: w2" in str(m.get("content", ""))
    )
    assert expected_block in w2_user_prompt


@pytest.mark.asyncio
async def test_run_subagents_propagates_plan_goal_when_constraints_empty(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done={
            "goal": "Ship billing patch safely",
            "success_criteria": ["Billing tests pass"],
            "verification": ["pytest tests/test_billing.py"],
            "constraints": [],
        },
        tasks=[
            {"id": "T1", "content": "Inspect billing code", "status": "pending"},
        ],
    )
    assert added["success"] is True

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "w1", "role": "researcher", "task": "Inspect invoices"}],
    )

    assert result["success"] is True
    user_prompt = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert (
        "Active plan constraints (must follow):\n- Plan goal: Ship billing patch safely"
        in user_prompt
    )
    assert user_prompt.endswith(
        "Active plan constraints (must follow):\n- Plan goal: Ship billing patch safely"
    )


@pytest.mark.asyncio
async def test_run_subagents_skips_completed_plan_constraints(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    for closed_status in ("completed", "cancelled"):
        helper = FakeLLMHelper()
        plugin = AgentToolsPlugin()
        plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

        chat_id = 10 if closed_status == "completed" else 11
        added = await plugin.execute(
            "manage_plan_tasks",
            helper,
            chat_id=chat_id,
            user_id=42,
            action="add",
            definition_of_done={
                "goal": f"Closed plan ({closed_status})",
                "success_criteria": ["Done"],
                "verification": ["Checked"],
                "constraints": ["Do not leak into later subagents"],
            },
            tasks=[{"id": "T1", "content": "Single step", "status": closed_status}],
        )
        assert added["success"] is True

        result = await plugin.execute(
            "run_subagents",
            helper,
            chat_id=chat_id,
            user_id=42,
            subagents=[{"id": "w1", "role": "worker", "task": "Follow-up check"}],
        )

        assert result["success"] is True
        user_prompt = next(
            m["content"]
            for m in helper.completions.calls[0]["messages"]
            if m.get("role") == "user"
        )
        assert "Active plan constraints (must follow):" not in user_prompt
        assert "Do not leak into later subagents" not in user_prompt


@pytest.mark.asyncio
async def test_run_subagents_isolates_plan_constraints_by_session_scope(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    ctx_session_a = RequestContext(
        chat_id=10, user_id=42, message_id=1, request_id="10_1", session_id=101
    )
    ctx_session_b = RequestContext(
        chat_id=10, user_id=42, message_id=2, request_id="10_2", session_id=202
    )

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        request_context=ctx_session_a,
        action="add",
        definition_of_done={
            "goal": "Session A goal",
            "success_criteria": ["Done"],
            "verification": ["Checked"],
            "constraints": ["Session A only constraint"],
        },
        tasks=[{"id": "T1", "content": "Active in A", "status": "in_progress"}],
    )
    assert added["success"] is True

    res_b = await plugin.execute(
        "run_subagents",
        helper,
        request_context=ctx_session_b,
        subagents=[{"id": "wb", "role": "worker", "task": "Work in session B"}],
    )
    assert res_b["success"] is True
    prompt_b = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert "Active plan constraints (must follow):" not in prompt_b
    assert "Session A only constraint" not in prompt_b

    res_a = await plugin.execute(
        "run_subagents",
        helper,
        request_context=ctx_session_a,
        subagents=[{"id": "wa", "role": "worker", "task": "Work in session A"}],
    )
    assert res_a["success"] is True
    prompt_a = next(
        m["content"]
        for call in helper.completions.calls
        for m in call["messages"]
        if m.get("role") == "user" and "Subagent id: wa" in str(m.get("content", ""))
    )
    assert "Active plan constraints (must follow):" in prompt_a
    assert "- Plan goal: Session A goal" in prompt_a
    assert "- Session A only constraint" in prompt_a


@pytest.mark.asyncio
async def test_run_subagents_background_snapshots_active_plan_constraints(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    release = asyncio.Event()

    class GatedCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            await release.wait()
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Background done", tool_calls=[])
                    )
                ]
            )

    helper = FakeLLMHelper(completions=GatedCompletions())
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done={
            "goal": "Snapshot before clear",
            "success_criteria": ["Captured"],
            "verification": ["Assert prompt"],
            "constraints": ["Preserve snapshot constraint"],
        },
        tasks=[{"id": "T1", "content": "Active step", "status": "in_progress"}],
    )
    assert added["success"] is True

    scheduled = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        background=True,
        subagents=[{"id": "bg1", "role": "worker", "task": "Run in background"}],
    )
    assert scheduled["success"] is True
    assert scheduled["background"] is True

    scope = plugin._resolve_subagent_scope(None, {"chat_id": 10, "user_id": 42})
    plugin._db_clear_plan(scope, clear_contract=True)
    assert plugin._get_active_plan_contract(scope) is None

    release.set()
    tasks = list(plugin._background_subagent_tasks)
    if tasks:
        await asyncio.gather(*tasks)

    assert len(helper.completions.calls) == 1
    user_prompt = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert "Active plan constraints (must follow):" in user_prompt
    assert "- Plan goal: Snapshot before clear" in user_prompt
    assert "- Preserve snapshot constraint" in user_prompt


@pytest.mark.asyncio
async def test_run_subagents_plan_read_error_fails_open(tmp_path, agent_db, monkeypatch):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    def _boom(_scope):
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(plugin, "_get_active_plan_contract", _boom)

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "w1", "role": "worker", "task": "Proceed anyway"}],
    )

    assert result["success"] is True
    assert result["subagents"][0]["status"] == "completed"
    user_prompt = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert "Active plan constraints (must follow):" not in user_prompt


def test_format_plan_constraints_for_subagent_truncates_at_2000_chars():
    contract = {
        "goal": "G" * 500,
        "constraints": [f"Constraint {idx}: " + ("C" * 300) for idx in range(10)],
    }
    formatted = AgentToolsPlugin._format_plan_constraints_for_subagent(contract)
    assert formatted.startswith("Active plan constraints (must follow):")
    assert len(formatted) <= 2000
    assert formatted.endswith("... [truncated]")


@pytest.mark.asyncio
async def test_run_subagents_skips_orphaned_contract_without_tasks(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    scope = plugin._resolve_subagent_scope(None, {"chat_id": 10, "user_id": 42})
    plugin._db_save_plan(
        scope,
        [],
        {
            "goal": "Orphaned goal",
            "success_criteria": ["Done"],
            "verification": ["Checked"],
            "constraints": ["Orphaned constraint"],
        },
    )
    assert plugin._get_active_plan_contract(scope) is None

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "w1", "role": "worker", "task": "Run without tasks"}],
    )
    assert result["success"] is True
    user_prompt = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert "Active plan constraints (must follow):" not in user_prompt
    assert "Orphaned constraint" not in user_prompt


@pytest.mark.asyncio
async def test_run_subagents_propagates_plan_constraints_when_task_is_blocked(tmp_path, agent_db):
    from bot.plugins.db_handle import DbHandle

    helper = FakeLLMHelper()
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    added = await plugin.execute(
        "manage_plan_tasks",
        helper,
        chat_id=10,
        user_id=42,
        action="add",
        definition_of_done={
            "goal": "Unblock deployment",
            "success_criteria": ["Fix blocker"],
            "verification": ["Tests pass"],
            "constraints": ["Keep rollout reversible"],
        },
        tasks=[{"id": "T1", "content": "Waiting on upstream fix", "status": "blocked"}],
    )
    assert added["success"] is True

    result = await plugin.execute(
        "run_subagents",
        helper,
        chat_id=10,
        user_id=42,
        subagents=[{"id": "w1", "role": "worker", "task": "Investigate blocker"}],
    )
    assert result["success"] is True
    user_prompt = next(
        m["content"]
        for m in helper.completions.calls[0]["messages"]
        if m.get("role") == "user"
    )
    assert "Active plan constraints (must follow):" in user_prompt
    assert "- Plan goal: Unblock deployment" in user_prompt
    assert "- Keep rollout reversible" in user_prompt

@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes, expected", [([True, True], "completed"), ([True, False], "delivery_partial"), ([False], "delivery_failed")])
async def test_background_records_delivery_outcomes(tmp_path, monkeypatch, outcomes, expected):
    import bot.plugins.agent_tools as agent_module
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=FakeBackgroundHelper(), storage_root=str(tmp_path))
    async def deliver(*args, **kwargs):
        kwargs["delivery_outcomes"].extend(outcomes)
    monkeypatch.setattr(agent_module, "send_agent_response", deliver)
    job = plugin._create_background_job(chat_id=100, user_id=42, prompt="work", reply_to_message_id=1, message_thread_id=None)
    await plugin._run_background_job(FakeBot(), job["scope"], job["id"])
    assert plugin.background_jobs[job["scope"]][job["id"]]["status"] == expected


@pytest.mark.asyncio
async def test_background_dashboard_waits_only_for_its_unanswered_question(tmp_path):
    from bot.plugins.hooks import TasksDashboardPayload
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    job = plugin._create_background_job(chat_id=100, user_id=42, prompt="work", reply_to_message_id=1, message_thread_id=None)
    job["status"] = "completed"
    job["question_id"] = "q1"
    plugin._mem_pending_questions["q1"] = {"question_id": "q1", "status": "waiting", "chat_id": 100, "user_id": 42}
    payload = TasksDashboardPayload(user_id=42, chat_id=100)
    items = await plugin.contribute_prompt_fragment("tasks_dashboard", payload)
    assert items[0].status == "waiting_for_input"
    plugin._mem_pending_questions["q1"]["status"] = "answered"
    items = await plugin.contribute_prompt_fragment("tasks_dashboard", payload)
    assert items[0].status == "completed"
    plugin._mem_pending_questions["q1"].update(status="waiting", user_id=43)
    items = await plugin.contribute_prompt_fragment("tasks_dashboard", payload)
    assert items[0].status == "completed"

@pytest.mark.asyncio
async def test_background_records_actual_question_id(tmp_path, monkeypatch):
    import bot.plugins.agent_tools as agent_module
    helper = FakeBackgroundHelper()
    helper.get_chat_response = AsyncMock(return_value=({"direct_result": {"kind": "already_delivered", "question_id": "q-actual"}}, 1))
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path))
    monkeypatch.setattr(agent_module, "send_agent_response", AsyncMock())
    job = plugin._create_background_job(chat_id=100, user_id=42, prompt="work", reply_to_message_id=1, message_thread_id=None)
    await plugin._run_background_job(FakeBot(), job["scope"], job["id"])
    assert plugin.background_jobs[job["scope"]][job["id"]]["question_id"] == "q-actual"

@pytest.mark.asyncio
async def test_background_group_owner_cannot_view_cancel_or_clear_other_jobs(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    first = plugin._create_background_job(chat_id=-100, user_id=1, prompt="private one", reply_to_message_id=1, message_thread_id=None)
    second = plugin._create_background_job(chat_id=-100, user_id=2, prompt="private two", reply_to_message_id=2, message_thread_id=None)
    second["status"] = "completed"
    listing = await plugin._format_background_jobs(-100, 1)
    assert "private one" in listing and "private two" not in listing
    assert "not found" in await plugin._format_background_job_status(-100, 1, second["id"])
    assert "not found" in await plugin._cancel_background_job(-100, 1, second["id"])
    plugin._clear_background_jobs(-100, 1)
    assert second["id"] in plugin.background_jobs[second["scope"]]

@pytest.mark.asyncio
async def test_background_card_displays_only_open_owned_question(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    job = plugin._create_background_job(chat_id=-100, user_id=1, prompt="work", reply_to_message_id=1, message_thread_id=None)
    job.update(status="completed", question_id="q")
    plugin._pq_get = AsyncMock(return_value={"status": "waiting", "chat_id": -100, "user_id": 1})
    assert "Waiting for reply" in await plugin._format_background_job_status(-100, 1, job["id"])
    assert "Waiting for reply" in await plugin._format_background_jobs(-100, 1)
    plugin._pq_get.return_value["status"] = "answered"
    assert "Completed" in await plugin._format_background_job_status(-100, 1, job["id"])

@pytest.mark.asyncio
async def test_goal_group_owner_cannot_manage_other_users_runs(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    contract = {"goal": "G", "success_criteria": ["done"], "verification": ["check"]}
    first = await plugin._manage_goal_runs(helper, chat_id=-100, user_id=1, action="start", prompt="one", definition_of_done=contract)
    second = await plugin._manage_goal_runs(helper, chat_id=-100, user_id=2, action="start", prompt="two", definition_of_done=contract)
    first_id, second_id = first["goal_run"]["run_id"], second["goal_run"]["run_id"]
    rows = await plugin._manage_goal_runs(helper, chat_id=-100, user_id=1, action="list")
    assert [row["run_id"] for row in rows["goal_runs"]] == [first_id]
    for action in ("status", "cancel"):
        result = await plugin._manage_goal_runs(helper, chat_id=-100, user_id=1, action=action, run_id=second_id)
        assert not result["success"]
    await plugin._finish_goal_run(second_id, "completed")
    result = await plugin._manage_goal_runs(helper, chat_id=-100, user_id=1, action="clear")
    assert result["cleared"] == 0
    assert await plugin._get_goal_run(plugin._background_scope(-100, 2), second_id, user_id=2)

@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes, failure, expected", [([True, True], None, "completed"), ([True, False], None, "delivery_partial"), ([False], None, "delivery_failed"), ([], TimeoutError("delivery timed out"), "delivery_failed"), ([True], RuntimeError("delivery failed"), "delivery_partial"), ([], asyncio.CancelledError(), "cancelled")])
async def test_goal_delivery_records_result_and_cost(tmp_path, agent_db, monkeypatch, outcomes, failure, expected):
    import bot.plugins.agent_tools as agent_module
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "goal done")
    helper.db = SimpleNamespace(get_active_session_id_async=AsyncMock(return_value="session"))
    plugin.openai = helper
    async def deliver(*args, **kwargs):
        kwargs["delivery_outcomes"].extend(outcomes)
        if failure:
            raise failure
        return [object()]
    monkeypatch.setattr(agent_module, "send_agent_response", deliver)
    started = await plugin._manage_goal_runs(helper, chat_id=10, user_id=42, action="start", prompt="work", definition_of_done={"goal": "G", "success_criteria": ["done"], "verification": ["check"]})
    run_id = started["goal_run"]["run_id"]
    run = plugin._run_goal_run(SimpleNamespace(bot=FakeBot()), run_id)
    if expected == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        await run
    row = await plugin._get_goal_run(plugin._background_scope(10, 42), run_id, user_id=42)
    assert row["status"] == expected
    assert row["final_result"] is not None
    assert row["tokens_used"] is not None

@pytest.mark.asyncio
async def test_goal_already_delivered_is_success_and_has_one_finish_event(tmp_path, agent_db, monkeypatch):
    import bot.plugins.agent_tools as agent_module
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, {"direct_result": {"kind": "already_delivered"}})
    helper.db = SimpleNamespace(get_active_session_id_async=AsyncMock(return_value="session"))
    plugin.openai = helper
    monkeypatch.setattr(agent_module, "send_agent_response", AsyncMock(return_value=[]))
    started = await plugin._manage_goal_runs(helper, chat_id=10, user_id=42, action="start", prompt="work", definition_of_done={"goal": "G", "success_criteria": ["done"], "verification": ["check"]})
    run_id = started["goal_run"]["run_id"]
    await plugin._run_goal_run(SimpleNamespace(bot=FakeBot()), run_id)
    row = await plugin._get_goal_run(plugin._background_scope(10, 42), run_id, user_id=42)
    assert row["status"] == "completed"
    events = await plugin.db_handle.fetch_all("SELECT event_type FROM agent_goal_run_events WHERE run_id = ?", (run_id,))
    assert [event["event_type"] for event in events] == ["queued", "started", "completed"]

@pytest.mark.asyncio
async def test_goal_list_without_user_is_rejected(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    result = await plugin._manage_goal_runs(helper, chat_id=-100, action="list")
    assert not result["success"]

@pytest.mark.asyncio
@pytest.mark.parametrize("language,expected", [("en", "Waiting for reply"), ("ru", "Ожидает ответа")])
async def test_background_open_question_status_in_both_languages(tmp_path, language, expected):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    plugin.get_bot_language = lambda: language
    job = plugin._create_background_job(chat_id=10, user_id=42, prompt="work", reply_to_message_id=1, message_thread_id=None)
    job.update(status="completed", question_id="q")
    plugin._pq_get = AsyncMock(return_value={"status": "waiting", "chat_id": 10, "user_id": 42})
    assert expected in await plugin._format_background_job_status(10, 42, job["id"])
    plugin._pq_get.return_value["status"] = "answered"
    assert expected not in await plugin._format_background_job_status(10, 42, job["id"])

@pytest.mark.asyncio
async def test_background_dashboard_details_and_cancel_return_to_page(tmp_path):
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    job = plugin._create_background_job(chat_id=10, user_id=42, prompt="work", reply_to_message_id=1, message_thread_id=None)
    marker = "tasks_ui:refresh:background:1"
    message = SimpleNamespace(chat_id=10, reply_to_message=None, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("refresh", callback_data=marker)]]))
    query = SimpleNamespace(message=message, data=f"bg_ui:status:{job['id']}", answer=AsyncMock(), edit_message_text=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    await plugin.handle_background_callback(update, None)
    markup = query.edit_message_text.call_args.kwargs["reply_markup"]
    assert markup.inline_keyboard[-1][0].callback_data == marker
    message.reply_markup = markup
    query.data = f"bg_ui:cancel:{job['id']}"
    query.edit_message_text.reset_mock()
    assert await plugin.handle_background_callback(update, None) is True
    query.edit_message_text.assert_not_awaited()
    assert job["status"] == "cancelled"
    # A second tap from a stale card must also return to the dashboard.
    assert await plugin.handle_background_callback(update, None) is True
    query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_goal_dashboard_cancel_reports_change(tmp_path, agent_db):
    plugin, helper = _db_backed_agent_plugin(tmp_path, agent_db)
    started = await plugin._manage_goal_runs(helper, chat_id=10, user_id=42, action="start", prompt="work", definition_of_done={"goal": "G", "success_criteria": ["done"], "verification": ["check"]})
    query = SimpleNamespace(message=SimpleNamespace(chat_id=10, reply_to_message=None), data=f"goal_ui:cancel:{started['goal_run']['run_id']}", answer=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42))
    assert await plugin.handle_background_callback(update, None) is True
    assert await plugin.handle_background_callback(update, None) is None

@pytest.mark.asyncio
async def test_goal_budget_exhaustion_preserves_actual_context_usage(tmp_path, agent_db):
    from bot.request_context import GoalTokenBudgetExceeded, RequestContext

    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "unused")
    async def exhausted(**kwargs):
        context = kwargs["request_context"]
        assert isinstance(context, RequestContext)
        assert context.token_budget == 100
        context.token_usage["used"] = 73
        raise GoalTokenBudgetExceeded("exhausted")
    helper.get_chat_response = exhausted
    plugin.openai = helper
    started = await plugin.execute("manage_goal_runs", helper, chat_id=10, user_id=42, action="start", prompt="test", limits={"token_budget": 100}, definition_of_done={"goal": "test", "success_criteria": ["done"], "verification": ["checked"]})
    run_id = started["goal_run"]["run_id"]
    await plugin._run_goal_run(SimpleNamespace(bot=None), run_id)
    row = await plugin.db_handle.fetch_one("SELECT status, tokens_used FROM agent_goal_runs WHERE run_id = ?", (run_id,))
    assert row["status"] == "budget_exhausted"
    assert row["tokens_used"] == 73


@pytest.mark.asyncio
async def test_goal_exact_limit_and_helper_returned_usage(tmp_path, agent_db):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "done")
    async def completed(**kwargs):
        assert kwargs["request_context"].token_budget == 100
        return "done", 100
    helper.get_chat_response = completed
    plugin.openai = helper
    started = await plugin.execute("manage_goal_runs", helper, chat_id=10, user_id=42, action="start", prompt="test", limits={"token_budget": 100}, definition_of_done={"goal": "test", "success_criteria": ["done"], "verification": ["checked"]})
    run_id = started["goal_run"]["run_id"]
    await plugin._run_goal_run(SimpleNamespace(bot=None), run_id)
    row = await plugin.db_handle.fetch_one("SELECT status, tokens_used FROM agent_goal_runs WHERE run_id = ?", (run_id,))
    assert row["status"] == "completed"
    assert row["tokens_used"] == 100

@pytest.mark.asyncio
@pytest.mark.parametrize("failure, expected", [(TimeoutError(), "budget_exhausted"), (RuntimeError("failure"), "failed"), (asyncio.CancelledError(), "cancelled")])
async def test_goal_failure_preserves_spent_tokens(tmp_path, agent_db, failure, expected):
    plugin, _ = _db_backed_agent_plugin(tmp_path, agent_db)
    helper = FakeGoalRunHelper(agent_db, "unused")
    async def failing(**kwargs):
        kwargs["request_context"].token_usage["used"] = 37
        raise failure
    helper.get_chat_response = failing
    plugin.openai = helper
    started = await plugin.execute("manage_goal_runs", helper, chat_id=10, user_id=42, action="start", prompt="test", limits={"token_budget": 100}, definition_of_done={"goal": "test", "success_criteria": ["done"], "verification": ["checked"]})
    run_id = started["goal_run"]["run_id"]
    if isinstance(failure, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await plugin._run_goal_run(SimpleNamespace(bot=None), run_id)
    else:
        await plugin._run_goal_run(SimpleNamespace(bot=None), run_id)
    row = await plugin.db_handle.fetch_one("SELECT status, tokens_used FROM agent_goal_runs WHERE run_id = ?", (run_id,))
    assert row["status"] == expected
    assert row["tokens_used"] == 37
