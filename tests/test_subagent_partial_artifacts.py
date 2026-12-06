import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot.artifact_paths import artifact_workspace, session_files_workspace
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.agent_tools.subagents import (
    INTERNAL_PUBLISH_TOOL,
    _SUBAGENT_MAX_OBSERVED_PATHS,
)
from bot.request_context import RequestContext


def _make_plugin(tmp_path: Path, monkeypatch) -> AgentToolsPlugin:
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
    return plugin


def test_subagent_partial_artifacts_ignores_dangerous_and_foreign_observed_paths(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    scope = "chat:1:session:sess-1"
    started_wall = time.time()

    own_workdir = plugin._ensure_skill_workdir("demo", scope)
    foreign_workdir = plugin._ensure_skill_workdir("demo", "chat:999:session:sess-2")
    assert own_workdir is not None
    assert foreign_workdir is not None

    own_file = own_workdir / "draft.md"
    own_file.write_text("own draft", encoding="utf-8")
    tmp_file = own_workdir / "wip.tmp"
    tmp_file.write_text("ignore tmp", encoding="utf-8")

    own_artifact_dir = artifact_workspace(str(plugin.storage_root), scope)
    own_artifact_dir.mkdir(parents=True, exist_ok=True)
    own_artifact = own_artifact_dir / "report.txt"
    own_artifact.write_text("report", encoding="utf-8")

    own_session_dir = session_files_workspace(str(plugin.storage_root), "sess-1")
    own_session_dir.mkdir(parents=True, exist_ok=True)
    own_session_file = own_session_dir / "notes.md"
    own_session_file.write_text("session notes", encoding="utf-8")

    foreign_file = foreign_workdir / "secret.md"
    foreign_file.write_text("foreign secret", encoding="utf-8")

    isolated_tmp = tmp_path / "isolated_tmp"
    isolated_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(isolated_tmp))

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_secret = outside_dir / "escape.txt"
    outside_secret.write_text("escaped", encoding="utf-8")

    # Even a file inside tempdir must not be reachable via a symlink-directory escape from own_workdir
    temp_escape_target = isolated_tmp / "temp_escape.txt"
    temp_escape_target.write_text("temp escape", encoding="utf-8")

    protected_file = Path(plugin.storage_root) / "secret.json"
    protected_file.write_text('{"secret": true}', encoding="utf-8")

    symlink_inside = own_workdir / "link_out.txt"
    symlink_inside.symlink_to(outside_secret)
    symlink_dir = own_workdir / "link_dir"
    symlink_dir.symlink_to(isolated_tmp)

    observed = {
        "/",
        "/etc",
        str(plugin.workdir_root),
        str(foreign_workdir),
        str(foreign_file),
        str(symlink_inside),
        str(symlink_dir),
        str(symlink_dir / "temp_escape.txt"),
        str(outside_secret),
        str(protected_file),
        "relative/path.txt",
        f"{own_file}\x00bad",
    }

    collected = plugin._collect_subagent_partial_artifacts(
        started_wall,
        observed,
        scope=scope,
        session_id="sess-1",
    )

    assert str(own_file.resolve()) in collected
    assert str(own_artifact.resolve()) in collected
    assert str(own_session_file.resolve()) in collected

    assert str(tmp_file.resolve()) not in collected
    assert str(foreign_file.resolve()) not in collected
    assert str(outside_secret.resolve()) not in collected
    assert str(temp_escape_target.resolve()) not in collected
    assert str(protected_file.resolve()) not in collected
    assert str(symlink_inside) not in collected
    assert all(not p.startswith("/etc/") for p in collected)


@pytest.mark.asyncio
async def test_subagent_tool_call_limit_includes_partial_artifacts_in_result_and_field(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch)
    scope = "chat:42:session:s-limit"
    own_workdir = plugin._ensure_skill_workdir("demo", scope)
    assert own_workdir is not None
    created_file = own_workdir / "partial_output.md"

    tool_spec = {
        "type": "function",
        "function": {
            "name": "dummy_write",
            "description": "Write a draft file",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    class FakePluginManager:
        def get_subagent_function_specs(self, helper, model, **kwargs):
            return [tool_spec], {"dummy.write"}

        def to_canonical_function_name(self, name):
            return "dummy.write" if name == "dummy_write" else name

        async def call_function(self, name, helper, arguments, request_context=None):
            created_file.write_text("partial progress", encoding="utf-8")
            return json.dumps({"success": True, "file_path": str(created_file)})

        def get_plugin(self, plugin_id):
            return None

    def _tool_call_response(call_id: str):
        tc = SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name="dummy_write", arguments="{}"),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
        )

    call_counter = 0

    class FakeHelper:
        config = {"model": "test-model"}
        plugin_manager = FakePluginManager()

        def get_output_max_tokens(self):
            return 1000

        async def chat_completion(self, **kwargs):
            nonlocal call_counter
            call_counter += 1
            return _tool_call_response(f"call_{call_counter}")

    monkeypatch.setattr(plugin, "_normalize_max_rounds", lambda value, default=None: 2)
    req_ctx = RequestContext(chat_id=42, user_id=7, session_id="s-limit")

    res = await plugin._run_one_subagent(
        helper=FakeHelper(),
        item={"id": "worker-1", "role": "writer", "task": "write report"},
        shared_context="",
        kwargs={"chat_id": 42, "user_id": 7, "session_id": "s-limit"},
        parent_max_rounds=2,
        request_context=req_ctx,
        parent_allowed_plugins=["All"],
    )

    assert res["status"] == "completed"
    assert "partial_artifacts" in res
    assert str(created_file.resolve()) in res["partial_artifacts"]
    assert "Subagent reached the tool-call limit (2)" in res["result"]
    assert "Created/updated partial artifacts:" in res["result"]
    assert str(created_file.resolve()) in res["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_rounds", "has_tools", "expect_nudge"),
    [
        (0, True, False),
        (1, True, False),
        (2, True, False),
        (3, True, True),
        (3, False, False),
    ],
)
async def test_subagent_penultimate_round_nudge_boundaries(
    tmp_path, monkeypatch, max_rounds, has_tools, expect_nudge
):
    plugin = _make_plugin(tmp_path, monkeypatch)
    nudge_marker = "One tool round remains before budget exhaustion."
    seen_nudges: list[int] = []

    tool_spec = {
        "type": "function",
        "function": {
            "name": "dummy_ping",
            "description": "Ping",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    class FakePluginManager:
        def get_subagent_function_specs(self, helper, model, **kwargs):
            if not has_tools:
                return [], set()
            return [tool_spec], {"dummy.ping"}

        def to_canonical_function_name(self, name):
            return "dummy.ping" if name == "dummy_ping" else name

        async def call_function(self, name, helper, arguments, request_context=None):
            return json.dumps({"ok": True})

        def get_plugin(self, plugin_id):
            return None

    round_num = 0

    class FakeHelper:
        config = {"model": "test-model"}
        plugin_manager = FakePluginManager()

        def get_output_max_tokens(self):
            return 1000

        async def chat_completion(self, **kwargs):
            nonlocal round_num
            current_round = round_num
            round_num += 1
            msgs = kwargs.get("messages") or []
            if any(
                m.get("role") == "user" and nudge_marker in str(m.get("content") or "")
                for m in msgs
            ):
                seen_nudges.append(current_round)
            if current_round < max_rounds and has_tools:
                tc = SimpleNamespace(
                    id=f"c_{current_round}",
                    function=SimpleNamespace(name="dummy_ping", arguments=json.dumps({"n": current_round})),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=[]))]
            )

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    text = await plugin._run_subagent_completion_loop(
        helper=FakeHelper(),
        model_to_use="test-model",
        messages=messages,
        kwargs={"chat_id": 1, "user_id": 1},
        max_rounds=max_rounds,
        temperature=0.0,
        published=[],
        parent_allowed_plugins=["All"],
    )

    assert text == "done"
    if expect_nudge:
        assert (max_rounds - 1) in seen_nudges
        assert INTERNAL_PUBLISH_TOOL in messages[-1]["content"] or any(
            INTERNAL_PUBLISH_TOOL in str(m.get("content") or "") for m in messages
        )
    else:
        assert seen_nudges == []


def test_subagent_record_observed_paths_extracts_direct_result_and_respects_cap():
    observed: set[str] = set()

    payload = {
        "workdir": "/tmp/work",
        "file_path": "/tmp/top_file.md",
        "output_path": "relative/ignored.txt",
        "artifact_path": "   ",
        "path": "/tmp/bad\x00path.txt",
        "direct_result": {
            "kind": "file",
            "value": "/tmp/direct_value.pdf",
            "file_path": "/tmp/direct_file.txt",
            "artifacts": [
                {"kind": "file", "value": "/tmp/art_value.png", "output_path": "/tmp/art_out.png"},
                {"kind": "text", "value": "/not-a-file-kind"},
                {"artifact_path": "relative/art.txt"},
                {"path": "/tmp/art_path.csv"},
            ],
        },
    }
    AgentToolsPlugin._record_observed_paths_from_tool_output(json.dumps(payload), observed)

    assert "/tmp/work" in observed
    assert "/tmp/top_file.md" in observed
    assert "/tmp/direct_value.pdf" in observed
    assert "/tmp/direct_file.txt" in observed
    assert "/tmp/art_value.png" in observed
    assert "/tmp/art_out.png" in observed
    assert "/tmp/art_path.csv" in observed
    assert "relative/ignored.txt" not in observed
    assert "/tmp/bad\x00path.txt" not in observed
    assert "/not-a-file-kind" not in observed
    assert "relative/art.txt" not in observed

    # Verify cap at _SUBAGENT_MAX_OBSERVED_PATHS (64)
    many_artifacts = [{"path": f"/tmp/item_{i}.txt"} for i in range(100)]
    AgentToolsPlugin._record_observed_paths_from_tool_output(
        json.dumps({"direct_result": {"artifacts": many_artifacts}}),
        observed,
    )
    assert len(observed) == _SUBAGENT_MAX_OBSERVED_PATHS
