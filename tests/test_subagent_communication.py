import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot.plugins import agent_tools as agent_tools_pkg
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.agent_tools import subagents as subagents_mod
from bot.plugins.agent_tools.subagent_registry import SubagentRegistry
from bot.plugins.agent_tools.subagents import (
    ASK_PARENT_MODEL_TOOL,
    ASK_PARENT_TOOL,
    INTERNAL_PUBLISH_MODEL_TOOL,
    SUBAGENT_BLOCKED_FUNCTIONS,
    _SUBAGENT_TRIMMED_TOOL_PLACEHOLDER,
)
from bot.request_context import RequestContext


def _make_plugin(tmp_path: Path, monkeypatch, *, with_registry: bool = True) -> AgentToolsPlugin:
    storage_root = tmp_path / "storage"
    skills_dir = tmp_path / "skills"
    workdir_root = storage_root / "skill_workdir"
    storage_root.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)
    workdir_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SKILLS_DIR", str(skills_dir))
    monkeypatch.setenv("SKILLS_WORKDIR", str(workdir_root))
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(storage_root))
    if with_registry:
        plugin._subagent_registry = SubagentRegistry()
    elif hasattr(plugin, "_subagent_registry"):
        plugin._subagent_registry = None
    return plugin


def _tool_spec(name: str = "dummy_echo") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Dummy test tool",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
    }


def _text_response(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=[]))]
    )


def _tool_call_response(name: str, arguments: dict | str, call_id: str = "call_1"):
    raw_args = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    tc = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw_args),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
    )


class _FakePluginManager:
    def __init__(self, *, tool_handler=None, untrusted_plugins: set[str] | None = None):
        self._tool_handler = tool_handler
        self._untrusted_plugins = untrusted_plugins or set()

    def get_subagent_function_specs(self, helper, model, **kwargs):
        return [_tool_spec()], {"dummy.echo"}

    def to_canonical_function_name(self, name):
        return "dummy.echo" if name == "dummy_echo" else name

    async def call_function(self, name, helper, arguments, request_context=None):
        if self._tool_handler is not None:
            return await self._tool_handler(name, arguments)
        return json.dumps({"ok": True, "echo": json.loads(arguments or "{}")})

    def get_plugin(self, plugin_id):
        if plugin_id in self._untrusted_plugins:
            return SimpleNamespace(returns_untrusted_content=True)
        return None


class _FakeHelper:
    def __init__(self, chat_fn, *, plugin_manager=None, model: str = "test-model", output_tokens: int = 500):
        self._chat_fn = chat_fn
        self.plugin_manager = plugin_manager or _FakePluginManager()
        self.config = {"model": model, "model_choices": [model]}
        self._output_tokens = output_tokens

    def get_output_max_tokens(self):
        return self._output_tokens

    async def resolve_allowed_plugins(self, chat_id, session_id, user_id):
        return ["All"]

    async def chat_completion(self, **kwargs):
        return await self._chat_fn(**kwargs)


def test_blocked_functions_and_subagent_prompt():
    assert "agent_tools.manage_subagents" in SUBAGENT_BLOCKED_FUNCTIONS
    prompt_path = Path(__file__).resolve().parent.parent / "bot" / "prompts" / "subagent_system.md"
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "Parent communication:" in prompt_text
    assert ASK_PARENT_MODEL_TOOL in prompt_text
    assert "[Parent clarification]" in prompt_text


@pytest.mark.asyncio
async def test_sync_subagent_registers_and_marks_completed(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    seen_tool_names: list[list[str]] = []

    async def _chat(**kwargs):
        seen_tool_names.append([t["function"]["name"] for t in (kwargs.get("tools") or [])])
        return _text_response("done sync")

    helper = _FakeHelper(_chat)
    req_ctx = RequestContext(chat_id=10, user_id=20, session_id="sess-sync")
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=10,
        user_id=20,
        subagents=[{"id": "w1", "role": "researcher", "task": "check docs"}],
    )

    assert resp["success"] is True
    assert len(resp["subagents"]) == 1
    entry = resp["subagents"][0]
    assert entry["status"] == "completed"
    assert entry["result"] == "done sync"
    assert entry["run_id"].startswith("sub_")

    # ask_parent must NOT be exposed in sync runs
    assert ASK_PARENT_MODEL_TOOL not in seen_tool_names[0]

    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 10, "user_id": 20})
    record = plugin._subagent_registry.get_run(entry["run_id"], scope=scope)
    assert record is not None
    assert record.status == "completed"
    assert record.background is False
    assert record.result == "done sync"
    assert record.model == "test-model"
    assert record.rounds_used == 1
    assert record.duration_ms is not None


@pytest.mark.asyncio
async def test_sync_subagent_works_without_registry(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch, with_registry=False)

    async def _chat(**kwargs):
        return _text_response("no registry ok")

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        chat_id=1,
        user_id=2,
        subagents=[{"id": "w1", "role": "worker", "task": "simple"}],
    )
    assert resp["success"] is True
    assert resp["subagents"][0]["status"] == "completed"
    assert "run_id" not in resp["subagents"][0]


@pytest.mark.asyncio
async def test_background_subagent_registers_attaches_and_returns_runs_meta(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    started_evt = asyncio.Event()
    release_evt = asyncio.Event()
    seen_tool_names: list[list[str]] = []

    async def _chat(**kwargs):
        seen_tool_names.append([t["function"]["name"] for t in (kwargs.get("tools") or [])])
        started_evt.set()
        await release_evt.wait()
        return _text_response("bg finished")

    helper = _FakeHelper(_chat)
    req_ctx = RequestContext(chat_id=11, user_id=22, session_id="sess-bg")
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=11,
        user_id=22,
        background=True,
        subagents=[{"id": "bg1", "role": "analyst", "task": "analyze logs"}],
    )

    assert resp["success"] is True
    assert resp["background"] is True
    assert resp["scheduled"] == 1
    assert resp["subagents"] == ["bg1"]
    assert "runs" in resp and len(resp["runs"]) == 1
    run_meta = resp["runs"][0]
    run_id = run_meta["run_id"]
    assert run_meta["id"] == "bg1"
    assert run_meta["role"] == "analyst"
    assert run_meta["status"] == "running"

    await asyncio.wait_for(started_evt.wait(), timeout=2.0)
    record = plugin._subagent_registry.get_run(run_id)
    assert record is not None
    assert record.task_handle is not None
    assert ASK_PARENT_MODEL_TOOL in seen_tool_names[0]

    release_evt.set()
    waited = await plugin._subagent_registry.wait_for_run(
        run_id,
        scope=plugin._resolve_subagent_scope(req_ctx, {"chat_id": 11, "user_id": 22}),
        timeout_seconds=2.0,
    )
    assert waited["finished"] is True
    assert waited["run"]["status"] == "completed"
    assert waited["run"]["result"] == "bg finished"


@pytest.mark.asyncio
async def test_background_limit_exceeded_does_not_register_runs(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(subagents_mod, "MAX_BACKGROUND_SUBAGENTS", 1)

    blocker = asyncio.create_task(asyncio.sleep(10))
    plugin._background_subagent_tasks.add(blocker)
    try:
        helper = _FakeHelper(lambda **kwargs: asyncio.sleep(0))
        resp = await plugin._run_subagents(
            helper,
            chat_id=1,
            user_id=1,
            background=True,
            subagents=[{"id": "w1", "role": "r", "task": "t"}],
        )
        assert resp["success"] is False
        assert plugin._subagent_registry.active_count() == 0
    finally:
        blocker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await blocker


@pytest.mark.asyncio
async def test_live_progress_updates_during_rounds_and_tools(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 2)
    observed_actions: list[tuple[int, str, int]] = []
    call_idx = 0

    async def _chat(**kwargs):
        nonlocal call_idx
        call_idx += 1
        rec = plugin._subagent_registry.get_run(run_id_holder[0])
        assert rec is not None
        observed_actions.append((rec.rounds_used, rec.current_action, rec.published_count))
        if call_idx == 1:
            return _tool_call_response(
                INTERNAL_PUBLISH_MODEL_TOOL,
                {"kind": "note", "value": "finding 1"},
                call_id="c1",
            )
        if call_idx == 2:
            return _tool_call_response("dummy_echo", {"x": "hi"}, call_id="c2")
        return _text_response("final synthesis")

    run_id_holder: list[str] = []
    req_ctx = RequestContext(chat_id=30, user_id=40, session_id="sess-prog")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 30, "user_id": 40})
    rec = plugin._subagent_registry.create_run(
        scope=scope,
        chat_id=30,
        user_id=40,
        session_id="sess-prog",
        subagent_id="p1",
        role="worker",
        task="track progress",
        background=False,
        max_rounds=2,
    )
    run_id_holder.append(rec.run_id)

    helper = _FakeHelper(_chat)
    res = await plugin._run_one_subagent(
        helper,
        {"id": "p1", "role": "worker", "task": "track progress"},
        "",
        {"chat_id": 30, "user_id": 40, "session_id": "sess-prog"},
        2,
        request_context=req_ctx,
        parent_allowed_plugins=["All"],
        run_id=rec.run_id,
        allow_ask_parent=False,
    )

    assert res["status"] == "completed"
    # Round 1: thinking, Round 2: thinking (published_count updated to 1), Round 3 (final): synthesizing
    assert observed_actions[0] == (1, "thinking", 0)
    assert observed_actions[1] == (2, "thinking", 1)
    assert observed_actions[2] == (3, "synthesizing", 1)
    assert any("agent_tools.internal_publish" in step["note"] for step in rec.recent_steps)
    assert any("dummy.echo" in step["note"] for step in rec.recent_steps)
    assert rec.published_count == 1


@pytest.mark.asyncio
async def test_inbox_clarifications_injected_and_preserved_across_context_trimming(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(subagents_mod, "SUBAGENT_MAX_CONTEXT_TOKENS", 1200)
    monkeypatch.setattr(agent_tools_pkg, "SUBAGENT_MAX_CONTEXT_TOKENS", 1200, raising=False)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 3)

    req_ctx = RequestContext(chat_id=50, user_id=60, session_id="sess-inbox")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 50, "user_id": 60})
    rec = plugin._subagent_registry.create_run(
        scope=scope,
        chat_id=50,
        user_id=60,
        session_id="sess-inbox",
        subagent_id="in1",
        role="worker",
        task="read huge output",
        background=True,
        max_rounds=3,
    )

    async def _tool_handler(name, arguments):
        return json.dumps({"payload": "X" * 8000})

    round_num = 0
    captured_round2_messages: list[dict] = []

    async def _chat(**kwargs):
        nonlocal round_num
        round_num += 1
        msgs = kwargs["messages"]
        if round_num == 1:
            # Enqueue two parent clarifications while round 1 tool executes
            plugin._subagent_registry.enqueue_message(rec.run_id, "Focus on Q3 metrics", scope=scope)
            plugin._subagent_registry.enqueue_message(rec.run_id, "Ignore legacy tables", scope=scope)
            return _tool_call_response("dummy_echo", {"x": "big"}, call_id="c1")
        captured_round2_messages.extend(msgs)
        return _text_response("used clarification")

    helper = _FakeHelper(_chat, plugin_manager=_FakePluginManager(tool_handler=_tool_handler), output_tokens=200)
    res = await plugin._run_one_subagent(
        helper,
        {"id": "in1", "role": "worker", "task": "read huge output"},
        "",
        {"chat_id": 50, "user_id": 60, "session_id": "sess-inbox"},
        3,
        request_context=req_ctx,
        parent_allowed_plugins=["All"],
        run_id=rec.run_id,
        allow_ask_parent=True,
    )

    assert res["status"] == "completed"
    # Tool output was trimmed to fit budget
    tool_msgs = [m for m in captured_round2_messages if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[0]["content"] == _SUBAGENT_TRIMMED_TOOL_PLACEHOLDER

    # Clarification user message survived trimming and came before [meter]
    clarification_idx = next(
        i for i, m in enumerate(captured_round2_messages)
        if m.get("role") == "user" and str(m.get("content", "")).startswith("[Parent clarification]\n")
    )
    meter_idx = next(
        i for i, m in enumerate(captured_round2_messages)
        if m.get("role") == "user" and str(m.get("content", "")).startswith("[meter]")
    )
    assert clarification_idx < meter_idx
    clarification_text = captured_round2_messages[clarification_idx]["content"]
    assert "Focus on Q3 metrics" in clarification_text
    assert "Ignore legacy tables" in clarification_text


@pytest.mark.asyncio
async def test_ask_parent_answer_flow(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    req_ctx = RequestContext(chat_id=70, user_id=80, session_id="sess-ask")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 70, "user_id": 80})

    call_idx = 0
    seen_tool_result: list[str] = []

    async def _chat(**kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _tool_call_response(
                ASK_PARENT_MODEL_TOOL,
                {
                    "question": "Which format should I output?",
                    "context": "Both CSV and JSON are mentioned",
                    "options": ["CSV", "JSON"],
                },
                call_id="ask_1",
            )
        tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
        seen_tool_result.append(tool_msgs[-1]["content"])
        return _text_response("Generated JSON report")

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=70,
        user_id=80,
        background=True,
        subagents=[{"id": "ask_w", "role": "reporter", "task": "export data"}],
    )
    run_id = resp["runs"][0]["run_id"]

    # Wait until subagent pauses waiting for input
    waited = await plugin._subagent_registry.wait_for_run(run_id, scope=scope, timeout_seconds=2.0)
    assert waited["waiting_input"] is True
    assert waited["run"]["pending_question"]["question"] == "Which format should I output?"
    assert waited["run"]["pending_question"]["options"] == ["CSV", "JSON"]

    # Parent sends answer
    delivered = plugin._subagent_registry.enqueue_message(run_id, "Use JSON", scope=scope)
    assert delivered["success"] is True
    assert delivered["delivered"] == "answer"

    finished = await plugin._subagent_registry.wait_for_run(run_id, scope=scope, timeout_seconds=2.0)
    assert finished["finished"] is True
    assert finished["run"]["status"] == "completed"
    assert finished["run"]["result"] == "Generated JSON report"
    parsed_tool = json.loads(seen_tool_result[0])
    assert parsed_tool["answered"] is True
    assert parsed_tool["answer"] == "Use JSON"


@pytest.mark.asyncio
async def test_ask_parent_timeout_and_remaining_timeout_guard(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(subagents_mod, "SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS", 0.05)

    req_ctx = RequestContext(chat_id=71, user_id=81, session_id="sess-ask-to")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 71, "user_id": 81})

    call_idx = 0
    seen_tool_result: list[str] = []

    async def _chat(**kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _tool_call_response(
                ASK_PARENT_MODEL_TOOL,
                {"question": "Need confirmation?"},
                call_id="ask_to",
            )
        tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
        seen_tool_result.append(tool_msgs[-1]["content"])
        return _text_response("Proceeded with defaults")

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=71,
        user_id=81,
        background=True,
        subagents=[{"id": "ask_t", "role": "worker", "task": "do work"}],
    )
    run_id = resp["runs"][0]["run_id"]
    rec_t = plugin._subagent_registry.get_run(run_id, scope=scope)
    assert rec_t is not None
    await asyncio.wait_for(rec_t.finished_event.wait(), timeout=2.0)
    assert rec_t.status == "completed"
    parsed = json.loads(seen_tool_result[0])
    assert parsed["answered"] is False
    assert parsed["timed_out"] is True

    # Direct check for remaining_timeout <= 1.0 guard (does not block)
    rec = plugin._subagent_registry.create_run(
        scope=scope, subagent_id="g1", role="r", task="t", background=True
    )
    raw = await plugin._handle_ask_parent(
        {"question": "Quick?"},
        run_id=rec.run_id,
        remaining_timeout=0.8,
    )
    guard_parsed = json.loads(raw)
    assert guard_parsed["answered"] is False
    assert guard_parsed["timed_out"] is True
    assert rec.pending_question is None


@pytest.mark.asyncio
async def test_ask_parent_limit_soft_refusal_and_bypasses_repeat_detector(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(subagents_mod, "SUBAGENT_MAX_PARENT_QUESTIONS", 2)
    monkeypatch.setattr(subagents_mod, "SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 5)

    req_ctx = RequestContext(chat_id=72, user_id=82, session_id="sess-lim")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 72, "user_id": 82})

    call_idx = 0
    tool_outputs: list[dict] = []

    async def _chat(**kwargs):
        nonlocal call_idx
        call_idx += 1
        tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
        if tool_msgs:
            tool_outputs.append(json.loads(tool_msgs[-1]["content"]))
        # Identical question 4 times: must NOT trip repeat-call RuntimeError; 3rd+4th hit soft limit
        if call_idx <= 4:
            return _tool_call_response(
                ASK_PARENT_MODEL_TOOL,
                {"question": "Same question"},
                call_id=f"ask_{call_idx}",
            )
        return _text_response("Finished after soft limit")

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=72,
        user_id=82,
        background=True,
        subagents=[{"id": "lim_w", "role": "worker", "task": "ask too much"}],
    )
    run_id = resp["runs"][0]["run_id"]
    rec_lim = plugin._subagent_registry.get_run(run_id, scope=scope)
    assert rec_lim is not None
    await asyncio.wait_for(rec_lim.finished_event.wait(), timeout=3.0)
    assert rec_lim.status == "completed"
    assert rec_lim.result == "Finished after soft limit"
    assert len(tool_outputs) == 4
    assert tool_outputs[0]["timed_out"] is True
    assert tool_outputs[1]["timed_out"] is True
    assert tool_outputs[2]["limit_reached"] is True
    assert tool_outputs[3]["limit_reached"] is True


@pytest.mark.asyncio
async def test_ask_parent_skips_untrusted_wrap_and_observed_paths(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    req_ctx = RequestContext(chat_id=73, user_id=83, session_id="sess-untrust")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 73, "user_id": 83})
    rec = plugin._subagent_registry.create_run(
        scope=scope, subagent_id="u1", role="r", task="t", background=True, max_rounds=3
    )

    seen_tool_content: list[str] = []
    call_idx = 0

    async def _chat(**kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _tool_call_response(
                ASK_PARENT_MODEL_TOOL,
                {"question": "Path?"},
                call_id="ask_u",
            )
        tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
        seen_tool_content.append(tool_msgs[-1]["content"])
        return _text_response("ok")

    # Mark agent_tools as untrusted to verify ask_parent output is NOT wrapped
    pm = _FakePluginManager(untrusted_plugins={"agent_tools"})
    helper = _FakeHelper(_chat, plugin_manager=pm)
    observed: set[str] = set()

    task = asyncio.create_task(
        plugin._run_subagent_completion_loop(
            helper,
            "test-model",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}],
            {"chat_id": 73, "user_id": 83},
            3,
            0.2,
            request_context=req_ctx,
            parent_allowed_plugins=["All"],
            observed_paths=observed,
            run_id=rec.run_id,
            allow_ask_parent=True,
        )
    )
    waited = await plugin._subagent_registry.wait_for_run(rec.run_id, scope=scope, timeout_seconds=2.0)
    assert waited["waiting_input"] is True
    plugin._subagent_registry.enqueue_message(rec.run_id, '{"path": "/tmp/should_not_observe.txt"}', scope=scope)
    result_text = await task
    assert result_text == "ok"
    # Raw JSON (not wrapped with untrusted delimiters)
    parsed = json.loads(seen_tool_content[0])
    assert parsed["answered"] is True
    assert observed == set()


@pytest.mark.asyncio
async def test_cancel_during_ask_parent_marks_cancelled(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    req_ctx = RequestContext(chat_id=74, user_id=84, session_id="sess-cancel")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 74, "user_id": 84})

    async def _chat(**kwargs):
        return _tool_call_response(
            ASK_PARENT_MODEL_TOOL,
            {"question": "Will I be cancelled?"},
            call_id="ask_c",
        )

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=74,
        user_id=84,
        background=True,
        subagents=[{"id": "c_w", "role": "worker", "task": "wait forever"}],
    )
    run_id = resp["runs"][0]["run_id"]
    waited = await plugin._subagent_registry.wait_for_run(run_id, scope=scope, timeout_seconds=2.0)
    assert waited["waiting_input"] is True

    record = plugin._subagent_registry.get_run(run_id, scope=scope)
    assert record is not None
    task_handle = record.task_handle
    assert task_handle is not None

    cancel_res = plugin._subagent_registry.cancel_run(run_id, scope=scope, reason="No longer needed")
    assert cancel_res["cancelled"] is True
    with pytest.raises(asyncio.CancelledError):
        await task_handle

    assert record.status == "cancelled"
    assert record.error == "No longer needed"
    assert record.pending_question is None


@pytest.mark.asyncio
async def test_timeout_and_error_mark_registry_finished(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(plugin, "_normalize_timeout_seconds", lambda v, default=None: 0.05)

    # Timeout case
    async def _slow_chat(**kwargs):
        await asyncio.sleep(5.0)
        return _text_response("too late")

    req_ctx = RequestContext(chat_id=75, user_id=85, session_id="sess-err")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 75, "user_id": 85})
    resp_to = await plugin._run_subagents(
        _FakeHelper(_slow_chat),
        request_context=req_ctx,
        chat_id=75,
        user_id=85,
        subagents=[{"id": "to1", "role": "worker", "task": "slow"}],
    )
    to_entry = resp_to["subagents"][0]
    assert to_entry["status"] == "timeout"
    rec_to = plugin._subagent_registry.get_run(to_entry["run_id"], scope=scope)
    assert rec_to is not None
    assert rec_to.status == "timeout"
    assert "timed out" in (rec_to.error or "")

    # Error case (LLM raises)
    async def _failing_chat(**kwargs):
        raise RuntimeError("boom llm")

    resp_err = await plugin._run_subagents(
        _FakeHelper(_failing_chat),
        request_context=req_ctx,
        chat_id=75,
        user_id=85,
        subagents=[{"id": "err1", "role": "worker", "task": "fail"}],
    )
    err_entry = resp_err["subagents"][0]
    assert err_entry["status"] == "error"
    rec_err = plugin._subagent_registry.get_run(err_entry["run_id"], scope=scope)
    assert rec_err is not None
    assert rec_err.status == "error"
    assert "boom llm" in (rec_err.error or "")

    # Early item validation error
    resp_bad = await plugin._run_subagents(
        _FakeHelper(_failing_chat),
        request_context=req_ctx,
        chat_id=75,
        user_id=85,
        subagents=[{"id": "bad1", "role": "", "task": ""}],
    )
    bad_entry = resp_bad["subagents"][0]
    assert bad_entry["status"] == "error"
    rec_bad = plugin._subagent_registry.get_run(bad_entry["run_id"], scope=scope)
    assert rec_bad is not None
    assert rec_bad.status == "error"


@pytest.mark.asyncio
async def test_side_task_does_not_expose_ask_parent_or_register_run(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    seen_tool_names: list[list[str]] = []

    async def _chat(**kwargs):
        seen_tool_names.append([t["function"]["name"] for t in (kwargs.get("tools") or [])])
        return _text_response("side answer")

    helper = _FakeHelper(_chat)
    plugin.openai = helper
    payload = SimpleNamespace(
        chat_id=90,
        user_id=91,
        session_id="sess-side",
        message_id=123,
        task="quick side lookup",
    )
    runner = await plugin._side_task_runner(payload)
    assert runner is not None
    answer = await runner()
    assert answer == "side answer"
    assert ASK_PARENT_MODEL_TOOL not in seen_tool_names[0]
    assert plugin._subagent_registry.active_count() == 0
    scope = plugin._resolve_subagent_scope(
        RequestContext(chat_id=90, user_id=91, session_id="sess-side"),
        {"chat_id": 90, "user_id": 91},
    )
    assert plugin._subagent_registry.list_runs(scope) == []


@pytest.mark.asyncio
async def test_handle_ask_parent_validation_errors(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    rec = plugin._subagent_registry.create_run(
        scope="chat:1", subagent_id="v1", role="r", task="t", background=True
    )

    res_empty = json.loads(await plugin._handle_ask_parent({"question": "   "}, run_id=rec.run_id))
    assert res_empty["answered"] is False
    assert "question" in res_empty["error"]

    res_ctx = json.loads(
        await plugin._handle_ask_parent({"question": "ok?", "context": 123}, run_id=rec.run_id)
    )
    assert res_ctx["answered"] is False
    assert "context" in res_ctx["error"]

    res_opts = json.loads(
        await plugin._handle_ask_parent({"question": "ok?", "options": ["a", 2]}, run_id=rec.run_id)
    )
    assert res_opts["answered"] is False
    assert "options" in res_opts["error"]


@pytest.mark.asyncio
async def test_two_ask_parent_calls_in_same_round_and_invalid_args_do_not_consume_budget(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(subagents_mod, "SUBAGENT_MAX_PARENT_QUESTIONS", 2)
    monkeypatch.setattr(agent_tools_pkg, "SUBAGENT_MAX_PARENT_QUESTIONS", 2, raising=False)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 5)

    req_ctx = RequestContext(chat_id=101, user_id=201, session_id="sess-multi-ask")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 101, "user_id": 201})

    round_num = 0
    seen_tool_rounds: list[list[dict]] = []

    async def _chat(**kwargs):
        nonlocal round_num
        round_num += 1
        if round_num > 1:
            # Capture tool messages appended since last assistant message
            msgs = kwargs["messages"]
            last_asst = max(i for i, m in enumerate(msgs) if m.get("role") == "assistant")
            seen_tool_rounds.append([json.loads(m["content"]) for m in msgs[last_asst + 1:] if m.get("role") == "tool"])
        if round_num == 1:
            # Invalid ask_parent (empty question) — must NOT consume budget
            return _tool_call_response(ASK_PARENT_MODEL_TOOL, {"question": "  "}, call_id="ask_invalid")
        if round_num == 2:
            # Two valid ask_parent calls in one round — 1st runs, 2nd gets soft refusal and does NOT consume budget
            tc1 = SimpleNamespace(
                id="ask_r2_1",
                function=SimpleNamespace(name=ASK_PARENT_MODEL_TOOL, arguments=json.dumps({"question": "First Q?"})),
            )
            tc2 = SimpleNamespace(
                id="ask_r2_2",
                function=SimpleNamespace(name=ASK_PARENT_MODEL_TOOL, arguments=json.dumps({"question": "Second Q?"})),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc1, tc2]))]
            )
        if round_num == 3:
            # Second real question — must still be allowed (budget is 2, only 1 consumed so far)
            return _tool_call_response(ASK_PARENT_MODEL_TOOL, {"question": "Follow-up Q?"}, call_id="ask_r3")
        return _text_response("All answered")

    helper = _FakeHelper(_chat)
    resp = await plugin._run_subagents(
        helper,
        request_context=req_ctx,
        chat_id=101,
        user_id=201,
        background=True,
        subagents=[{"id": "m1", "role": "worker", "task": "ask twice"}],
    )
    run_id = resp["runs"][0]["run_id"]

    # Wait for 1st real question (round 2)
    w1 = await plugin._subagent_registry.wait_for_run(run_id, scope=scope, timeout_seconds=2.0)
    assert w1["waiting_input"] is True
    assert w1["run"]["pending_question"]["question"] == "First Q?"
    plugin._subagent_registry.enqueue_message(run_id, "Answer 1", scope=scope)

    # Wait for 2nd real question (round 3)
    w2 = await plugin._subagent_registry.wait_for_run(run_id, scope=scope, timeout_seconds=2.0)
    assert w2["waiting_input"] is True
    assert w2["run"]["pending_question"]["question"] == "Follow-up Q?"
    plugin._subagent_registry.enqueue_message(run_id, "Answer 2", scope=scope)

    rec = plugin._subagent_registry.get_run(run_id, scope=scope)
    assert rec is not None
    await asyncio.wait_for(rec.finished_event.wait(), timeout=2.0)
    assert rec.status == "completed"

    # Round 1 invalid args response
    assert seen_tool_rounds[0][0]["answered"] is False
    assert "question" in seen_tool_rounds[0][0]["error"]
    # Round 2: 1st answered, 2nd soft refusal for duplicate in same round
    assert seen_tool_rounds[1][0]["answered"] is True
    assert seen_tool_rounds[1][0]["answer"] == "Answer 1"
    assert seen_tool_rounds[1][1]["answered"] is False
    assert "Only one ask_parent call is allowed per round" in seen_tool_rounds[1][1]["error"]
    # Round 3: 2nd real question answered
    assert seen_tool_rounds[2][0]["answered"] is True
    assert seen_tool_rounds[2][0]["answer"] == "Answer 2"


@pytest.mark.asyncio
async def test_hallucinated_ask_parent_in_sync_subagent_hits_repeat_detector(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 10)

    call_count = 0

    async def _chat(**kwargs):
        nonlocal call_count
        call_count += 1
        return _tool_call_response(
            ASK_PARENT_MODEL_TOOL,
            {"question": "Hallucinated sync question"},
            call_id=f"sync_ask_{call_count}",
        )

    req_ctx = RequestContext(chat_id=102, user_id=202, session_id="sess-sync-halluc")
    resp = await plugin._run_subagents(
        _FakeHelper(_chat),
        request_context=req_ctx,
        chat_id=102,
        user_id=202,
        background=False,
        subagents=[{"id": "sh1", "role": "worker", "task": "sync task"}],
    )
    entry = resp["subagents"][0]
    assert entry["status"] == "error"
    assert "Repeated identical tool call detected" in entry["error"]


@pytest.mark.asyncio
async def test_preparation_error_before_loop_marks_background_run_error(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)

    async def _boom_model(helper, user_id):
        raise RuntimeError("model resolver exploded")

    monkeypatch.setattr(plugin, "_resolve_current_model", _boom_model)

    req_ctx = RequestContext(chat_id=103, user_id=203, session_id="sess-prep-err")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 103, "user_id": 203})
    resp = await plugin._run_subagents(
        _FakeHelper(lambda **kwargs: _text_response("never")),
        request_context=req_ctx,
        chat_id=103,
        user_id=203,
        background=True,
        subagents=[{"id": "pe1", "role": "worker", "task": "fail early"}],
    )
    run_id = resp["runs"][0]["run_id"]
    rec = plugin._subagent_registry.get_run(run_id, scope=scope)
    assert rec is not None
    await asyncio.wait_for(rec.finished_event.wait(), timeout=2.0)
    assert rec.status == "error"
    assert "model resolver exploded" in (rec.error or "")


@pytest.mark.asyncio
async def test_cancel_sync_run_subagents_during_gather_marks_runs_cancelled(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    entered = asyncio.Event()

    async def _slow_chat(**kwargs):
        entered.set()
        await asyncio.sleep(10.0)
        return _text_response("never")

    req_ctx = RequestContext(chat_id=104, user_id=204, session_id="sess-sync-cancel")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 104, "user_id": 204})

    task = asyncio.create_task(
        plugin._run_subagents(
            _FakeHelper(_slow_chat),
            request_context=req_ctx,
            chat_id=104,
            user_id=204,
            background=False,
            subagents=[
                {"id": "sc1", "role": "worker", "task": "slow 1"},
                {"id": "sc2", "role": "worker", "task": "slow 2"},
            ],
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    runs = plugin._subagent_registry.list_runs(scope)
    assert len(runs) == 2
    assert all(r.status == "cancelled" for r in runs)
    assert plugin._subagent_registry.active_count(scope) == 0


@pytest.mark.asyncio
async def test_drain_inbox_on_final_round_and_effective_timeout_in_margin_band(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda v, default=None: 1)

    req_ctx = RequestContext(chat_id=105, user_id=205, session_id="sess-final-inbox")
    scope = plugin._resolve_subagent_scope(req_ctx, {"chat_id": 105, "user_id": 205})
    rec = plugin._subagent_registry.create_run(
        scope=scope,
        chat_id=105,
        user_id=205,
        session_id="sess-final-inbox",
        subagent_id="fi1",
        role="worker",
        task="final round inbox",
        background=True,
        max_rounds=1,
    )

    round_num = 0
    final_round_messages: list[dict] = []

    async def _chat(**kwargs):
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            plugin._subagent_registry.enqueue_message(rec.run_id, "Include final disclaimer", scope=scope)
            return _tool_call_response("dummy_echo", {"x": "1"}, call_id="c1")
        final_round_messages.extend(kwargs["messages"])
        return _text_response("final with disclaimer")

    res = await plugin._run_one_subagent(
        _FakeHelper(_chat),
        {"id": "fi1", "role": "worker", "task": "final round inbox"},
        "",
        {"chat_id": 105, "user_id": 205, "session_id": "sess-final-inbox"},
        1,
        request_context=req_ctx,
        parent_allowed_plugins=["All"],
        run_id=rec.run_id,
        allow_ask_parent=True,
    )
    assert res["status"] == "completed"
    assert any(
        m.get("role") == "user"
        and "[Parent clarification]\nInclude final disclaimer" in str(m.get("content", ""))
        for m in final_round_messages
    )

    # Check effective_timeout when 1.0 < remaining_timeout <= 2.0
    rec2 = plugin._subagent_registry.create_run(
        scope=scope, subagent_id="m2", role="r", task="t", background=True
    )
    captured_timeouts: list[float] = []

    async def _spy_ask_parent(run_id, question, *, context="", options=None, timeout_seconds=120.0):
        captured_timeouts.append(timeout_seconds)
        return {"answered": True, "answer": "ok"}

    monkeypatch.setattr(plugin._subagent_registry, "ask_parent", _spy_ask_parent)
    raw = await plugin._handle_ask_parent(
        {"question": "Tight timeout?"},
        run_id=rec2.run_id,
        remaining_timeout=1.5,
    )
    assert json.loads(raw)["answered"] is True
    assert captured_timeouts == [1.0]
