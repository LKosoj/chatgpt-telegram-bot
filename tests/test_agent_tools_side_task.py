from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.hooks import SideTaskPayload


def _make_plugin(tmp_path: Path, monkeypatch, *, allowed_plugins, history=None) -> AgentToolsPlugin:
    storage_root = tmp_path / "storage"
    skills_dir = tmp_path / "skills"
    storage_root.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SKILLS_DIR", str(skills_dir))
    monkeypatch.setenv("SKILLS_WORKDIR", str(storage_root / "skill_workdir"))
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(storage_root))
    plugin.openai = SimpleNamespace(
        resolve_allowed_plugins=AsyncMock(return_value=allowed_plugins),
        history_snapshot=lambda chat_id: history,
    )
    return plugin


def _payload(task="проверь X с помощью сабагента"):
    return SideTaskPayload(chat_id=1, user_id=42, session_id="sess-1", message_id=101, task=task)


@pytest.mark.asyncio
async def test_side_task_slot_returns_runner_that_runs_one_subagent(tmp_path, monkeypatch):
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "отрефактори модуль Y"},
        {"role": "tool", "content": "tool output"},
        {"role": "assistant", "content": "Начинаю рефакторинг Y."},
    ]
    plugin = _make_plugin(tmp_path, monkeypatch, allowed_plugins=["agent_tools", "terminal"], history=history)
    plugin._run_one_subagent = AsyncMock(return_value={"status": "completed", "result": " X в порядке. "})

    runner = await plugin.contribute_prompt_fragment("side_task", _payload())

    assert callable(runner)
    plugin._run_one_subagent.assert_not_awaited()
    assert await runner() == "X в порядке."
    args = plugin._run_one_subagent.await_args
    item = args.args[1]
    assert item["task"] == "проверь X с помощью сабагента"
    assert "user: отрефактори модуль Y" in item["context"]
    assert "assistant: Начинаю рефакторинг Y." in item["context"]
    assert "tool output" not in item["context"] and "sys" not in item["context"]
    assert args.kwargs["parent_allowed_plugins"] == ["agent_tools", "terminal"]
    request_context = args.kwargs["request_context"]
    assert request_context.background is True
    assert request_context.session_id == "sess-1"


@pytest.mark.asyncio
async def test_side_task_runner_returns_empty_text_when_subagent_fails(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch, allowed_plugins=["All"])
    plugin._run_one_subagent = AsyncMock(return_value={"status": "timeout", "error": "timed out"})

    runner = await plugin.contribute_prompt_fragment("side_task", _payload())

    assert await runner() == ""


@pytest.mark.asyncio
async def test_side_task_slot_declines_when_mode_does_not_allow_plugin(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch, allowed_plugins=["terminal"])

    assert await plugin.contribute_prompt_fragment("side_task", _payload()) is None


@pytest.mark.asyncio
async def test_other_slots_still_reach_existing_collectors(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch, allowed_plugins=["All"])
    plugin.available_skills = {}

    assert await plugin.contribute_prompt_fragment("auto_mode_priority", SimpleNamespace(user_id=1, query="q")) is None


@pytest.mark.asyncio
async def test_side_task_runner_returns_published_files_as_direct_result(tmp_path, monkeypatch):
    plugin = _make_plugin(tmp_path, monkeypatch, allowed_plugins=["All"])
    plugin._run_one_subagent = AsyncMock(return_value={
        "status": "completed",
        "result": "Отчёт готов.",
        "published": [
            {"kind": "file", "value": "/tmp/report.csv", "caption": "отчёт"},
            {"kind": "note", "value": "заметка"},
            {"kind": "file", "value": "  "},
        ],
    })

    runner = await plugin.contribute_prompt_fragment("side_task", _payload())

    assert await runner() == {"direct_result": {
        "kind": "final",
        "text": "Отчёт готов.",
        "artifacts": [{"kind": "file", "format": "path", "value": "/tmp/report.csv", "caption": "отчёт"}],
    }}
    assert "agent_tools_internal_publish" in plugin._run_one_subagent.await_args.args[1]["expected_output"]
