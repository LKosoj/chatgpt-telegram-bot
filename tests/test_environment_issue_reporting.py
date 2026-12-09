from __future__ import annotations

from types import SimpleNamespace

import pytest

from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.db_handle import DbHandle
from bot.request_context import RequestContext


@pytest.mark.asyncio
async def test_report_environment_issue_records_and_lists(tmp_path, agent_db):
    helper = SimpleNamespace(user_id=42, db=agent_db)
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    ctx = RequestContext(
        chat_id=10,
        user_id=42,
        request_id="agent_cron_job1",
        autonomous=True,
        background=True,
    )
    reported = await plugin.execute(
        "report_environment_issue",
        helper,
        request_context=ctx,
        category="auth_or_credential",
        tool_name="web_research",
        summary="API key expired for external provider",
        details="HTTP 401 on /v1/search",
    )
    assert reported["success"] is True
    assert reported["action"] == "report"
    assert reported["category"] == "auth_or_credential"
    assert reported["issue_id"] >= 1

    listed = await plugin.execute(
        "report_environment_issue",
        helper,
        request_context=ctx,
        action="list",
        limit=10,
    )
    assert listed["success"] is True
    assert listed["count"] == 1
    issue = listed["issues"][0]
    assert issue["category"] == "auth_or_credential"
    assert issue["tool_name"] == "web_research"
    assert issue["request_id"] == "agent_cron_job1"
    assert issue["summary"] == "API key expired for external provider"


@pytest.mark.asyncio
async def test_report_environment_issue_rejects_empty_summary_and_normalizes_category(tmp_path, agent_db):
    helper = SimpleNamespace(user_id=42, db=agent_db)
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(agent_db))

    err = await plugin.execute(
        "report_environment_issue",
        helper,
        chat_id=10,
        user_id=42,
        summary="   ",
    )
    assert err["success"] is False

    ok = await plugin.execute(
        "report_environment_issue",
        helper,
        chat_id=10,
        user_id=42,
        category="unknown_cat",
        summary="Silent empty output from script",
    )
    assert ok["success"] is True
    assert ok["category"] == "other"


@pytest.mark.asyncio
async def test_subagent_loop_sends_ephemeral_time_meter_on_subsequent_rounds(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(openai=SimpleNamespace(user_id=42), storage_root=str(tmp_path))

    captured_messages: list[list[dict]] = []
    call_count = 0

    async def _fake_chat_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        captured_messages.append([dict(m) for m in kwargs["messages"]])
        if call_count == 1:
            tc = SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(name="demo_ping", arguments="{}"),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=[]))]
        )

    async def _fake_call_function(fn_name, helper, args):
        return '{"ok": true}'

    helper = SimpleNamespace(
        get_output_max_tokens=lambda: 1024,
        chat_completion=_fake_chat_completion,
        plugin_manager=SimpleNamespace(
            get_functions_specs=lambda helper, model, allowed: [
                {"type": "function", "function": {"name": "demo_ping", "parameters": {}}}
            ],
            resolve_model_function_name=lambda name: "demo.ping",
            call_function=_fake_call_function,
        ),
    )

    messages = [
        {"role": "system", "content": "Subagent"},
        {"role": "user", "content": "Do work"},
    ]
    result = await plugin._run_subagent_completion_loop(
        helper,
        "gpt-test",
        messages,
        {"chat_id": 10, "user_id": 42},
        max_rounds=5,
        temperature=0.2,
        timeout_seconds=300,
    )
    assert result == "Done."
    assert len(captured_messages) == 2
    # Round 1: no meter yet.
    assert not any(
        isinstance(m.get("content"), str) and m["content"].startswith("[meter]")
        for m in captured_messages[0]
    )
    # Round 2: ephemeral meter with step and limit/remaining.
    last_msg = captured_messages[1][-1]["content"]
    assert last_msg.startswith("[meter] step 2/5 | elapsed ")
    assert "/ limit 5m00s (remaining " in last_msg
    # Persistent messages list must NOT accumulate meter messages.
    assert not any(
        isinstance(m.get("content"), str) and m["content"].startswith("[meter]")
        for m in messages
    )
