from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot.conversation_state import ChatStateRegistry
from bot.llm.tool_results import (
    TOOL_RESULT_MAX_CHARS,
    TOOL_RESULT_OVERFLOW_MAX_AGE_SECONDS,
    TOOL_RESULT_OVERFLOW_MAX_FILES,
    TOOL_RESULTS_KEEP_FULL,
)
from bot.openai_helper import OpenAIHelper
from bot.plugins.agent_tools import AgentToolsPlugin


def _make_helper(
    tmp_path: Path,
    *,
    max_chars: int = 1000,
    overflow_enabled: bool = True,
    plugins: dict | None = None,
    function_to_plugin: dict[str, str] | None = None,
    model_choices: tuple[str, ...] = ("gpt-test",),
) -> OpenAIHelper:
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "tool_result_max_chars": max_chars,
        "tool_result_overflow_enabled": overflow_enabled,
        "tool_result_overflow_dir": str(tmp_path / "overflow"),
    }
    plugins_map = dict(plugins or {})
    fn_map = dict(function_to_plugin or {})

    class _PM:
        storage_root = str(tmp_path / "storage")

        def get_plugin(self, name):
            return plugins_map.get(name)

        def get_plugin_name_by_function_name(self, fn_name):
            return fn_map.get(fn_name)

        def to_model_function_name(self, fn_name):
            return fn_name

    helper.plugin_manager = _PM()
    helper._chat_states = ChatStateRegistry()
    helper.conversations = {1: [{"role": "system", "content": "sys"}]}
    helper._chat_request_models = {1: model_choices[0]}
    helper.get_model_choices = lambda: list(model_choices)
    return helper


def test_pass_through_under_cap_creates_no_overflow(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=500)
    text = "short output " * 10

    helper._add_function_call_to_history(1, "web.fetch", text, tool_call_id="tc1")

    msg = helper.conversations[1][-1]
    assert msg["role"] == "tool"
    assert msg["content"] == text
    overflow_dir = tmp_path / "overflow"
    assert not overflow_dir.exists() or list(overflow_dir.iterdir()) == []


def test_plain_text_truncation_and_overflow_exact_content(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=400)
    head_marker = "HEAD_START_"
    tail_marker = "_TAIL_END"
    original = head_marker + ("A" * 5000) + tail_marker

    helper._add_function_call_to_history(1, "terminal.run", original, tool_call_id="tc1")

    content = helper.conversations[1][-1]["content"]
    assert len(content) <= 400
    assert content.startswith(head_marker)
    assert content.endswith(tail_marker)
    assert "truncated" in content

    overflow_files = list((tmp_path / "overflow" / "1").iterdir())
    assert len(overflow_files) == 1
    assert overflow_files[0].suffix == ".txt"
    assert str(overflow_files[0]) in content
    assert overflow_files[0].read_text(encoding="utf-8") == original


def test_json_dict_truncation_preserves_key_fields_and_saves_full_json(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=900)
    payload = {
        "success": False,
        "error": "Command failed with non-zero exit status",
        "status": "failed",
        "exit_code": 2,
        "paths": ["/tmp/a.log", "/tmp/b.log"],
        "stdout": "line\n" * 4000,
    }
    raw = json.dumps(payload, ensure_ascii=False)

    helper._add_function_call_to_history(1, "terminal.exec", raw, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert len(stored) <= 900
    parsed = json.loads(stored)
    assert parsed["truncated"] is True
    assert parsed["original_chars"] == len(raw)
    assert parsed["success"] is False
    assert parsed["error"] == payload["error"]
    assert parsed["preserved"]["status"] == "failed"
    assert parsed["preserved"]["exit_code"] == 2
    assert parsed["preserved"]["paths"] == ["/tmp/a.log", "/tmp/b.log"]
    overflow_path = Path(parsed["overflow_path"])
    assert overflow_path.is_file()
    assert overflow_path.suffix == ".json"
    assert overflow_path.read_text(encoding="utf-8") == raw


def test_json_list_truncation_valid_json_and_within_cap(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=700)
    payload = [{"index": i, "text": f"item-{i}-" + ("x" * 100)} for i in range(100)]
    raw = json.dumps(payload, ensure_ascii=False)

    helper._add_function_call_to_history(1, "search.query", raw, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert len(stored) <= 700
    parsed = json.loads(stored)
    assert parsed["truncated"] is True
    assert parsed["original_type"] == "list"
    assert parsed["original_items"] == 100
    assert parsed["original_chars"] == len(raw)
    overflow_path = Path(parsed["overflow_path"])
    assert overflow_path.read_text(encoding="utf-8") == raw


@pytest.mark.parametrize(
    "fn_name",
    [
        "agent_tools.get_skill",
        "agent_tools.get_skill_reference",
        "agent_tools.get_skill_resource",
        "agent_tools.activate_skill",
        "agent_tools.manage_plan_tasks",
        "agent_tools.update_working_checkpoint",
        "agent_tools.deliver_to_user",
    ],
)
def test_real_agent_tools_plugin_exempt_functions_preserved_in_full(tmp_path: Path, fn_name: str):
    plugin = AgentToolsPlugin()
    helper = _make_helper(tmp_path, max_chars=300, plugins={"agent_tools": plugin})
    big = "S" * 5000

    helper._add_function_call_to_history(1, fn_name, big, tool_call_id="tc1")

    assert helper.conversations[1][-1]["content"] == big
    overflow_dir = tmp_path / "overflow"
    assert not overflow_dir.exists() or list(overflow_dir.iterdir()) == []


def test_real_agent_tools_non_exempt_function_is_capped(tmp_path: Path):
    plugin = AgentToolsPlugin()
    helper = _make_helper(tmp_path, max_chars=300, plugins={"agent_tools": plugin})
    big = "R" * 5000

    helper._add_function_call_to_history(1, "agent_tools.run_skill_script", big, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert len(stored) <= 300
    assert "truncated" in stored


def test_large_subagent_publications_are_saved_to_file(tmp_path: Path):
    plugin = AgentToolsPlugin()
    helper = _make_helper(tmp_path, max_chars=1000, plugins={"agent_tools": plugin})
    raw = json.dumps({"success": True, "run": {"published": [{"value": "y" * 5000}] * 3}})

    helper._add_function_call_to_history(1, "agent_tools.manage_subagents", raw, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert len(stored) <= 1000
    assert Path(json.loads(stored)["overflow_path"]).read_text(encoding="utf-8") == raw


def test_simple_namespace_plugin_double_exemption(tmp_path: Path):
    fake_plugin = SimpleNamespace(output_cap_exempt_functions=frozenset({"read_doc"}))
    helper = _make_helper(tmp_path, max_chars=250, plugins={"docs": fake_plugin})
    big = "D" * 3000

    helper._add_function_call_to_history(1, "docs.read_doc", big, tool_call_id="tc1")
    assert helper.conversations[1][-1]["content"] == big

    helper._add_function_call_to_history(1, "docs.search_docs", big, tool_call_id="tc2")
    assert len(helper.conversations[1][-1]["content"]) <= 250


def test_untrusted_wrapping_happens_after_capping_and_overflow_is_raw(tmp_path: Path):
    untrusted_plugin = SimpleNamespace(returns_untrusted_content=True)
    helper = _make_helper(tmp_path, max_chars=400, plugins={"web": untrusted_plugin})
    original = "UNTRUSTED_BODY_" + ("Z" * 4000) + "_END"

    helper._add_function_call_to_history(1, "web.fetch", original, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert stored.startswith('<untrusted_tool_output source="web">')
    assert stored.endswith("</untrusted_tool_output>")
    assert "truncated" in stored

    overflow_files = list((tmp_path / "overflow" / "1").iterdir())
    assert len(overflow_files) == 1
    saved = overflow_files[0].read_text(encoding="utf-8")
    assert saved == original
    assert "<untrusted_tool_output" not in saved


def test_edge_cases_small_max_chars_disabled_and_heavily_escaped_json(tmp_path: Path):
    # Very small max_chars (120) with dict, list, and plain text
    helper_small = _make_helper(tmp_path, max_chars=120)
    big_dict = json.dumps({"error": "E" * 500, "status": "err", "data": "X" * 5000})
    helper_small._add_function_call_to_history(1, "t.dict", big_dict, tool_call_id="tc1")
    stored_dict = helper_small.conversations[1][-1]["content"]
    assert len(stored_dict) <= 120
    assert json.loads(stored_dict)["truncated"] is True

    big_list = json.dumps(["item"] * 2000)
    helper_small._add_function_call_to_history(1, "t.list", big_list, tool_call_id="tc2")
    stored_list = helper_small.conversations[1][-1]["content"]
    assert len(stored_list) <= 120
    assert json.loads(stored_list)["truncated"] is True

    big_text = "P" * 5000
    helper_small._add_function_call_to_history(1, "t.text", big_text, tool_call_id="tc3")
    stored_text = helper_small.conversations[1][-1]["content"]
    assert len(stored_text) <= 120

    # Disabled cap (max_chars=0)
    helper_disabled = _make_helper(tmp_path, max_chars=0)
    helper_disabled._add_function_call_to_history(1, "t.text", big_text, tool_call_id="tc1")
    assert helper_disabled.conversations[1][-1]["content"] == big_text

    # Heavily escaped JSON ("\n" * 50000)
    helper_escaped = _make_helper(tmp_path, max_chars=1000)
    escaped_payload = json.dumps({"lines": "\n" * 50000})
    helper_escaped._add_function_call_to_history(1, "t.escaped", escaped_payload, tool_call_id="tc1")
    stored_escaped = helper_escaped.conversations[1][-1]["content"]
    assert len(stored_escaped) <= 1000
    parsed_escaped = json.loads(stored_escaped)
    assert parsed_escaped["truncated"] is True


def test_overflow_io_failure_degrades_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    helper = _make_helper(tmp_path, max_chars=500)

    def _boom(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", _boom)

    raw = json.dumps({"status": "ok", "body": "B" * 5000})
    helper._add_function_call_to_history(1, "t.fail_io", raw, tool_call_id="tc1")

    stored = helper.conversations[1][-1]["content"]
    assert len(stored) <= 500
    parsed = json.loads(stored)
    assert parsed["truncated"] is True
    assert "overflow_path" not in parsed


def test_overflow_pruning_enforces_max_files_and_max_age(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=300)
    overflow_dir = tmp_path / "overflow" / "1"
    overflow_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate with stale file + excess files
    stale = overflow_dir / "1000_stale_00000001.txt"
    stale.write_text("old", encoding="utf-8")
    stale_mtime = time.time() - TOOL_RESULT_OVERFLOW_MAX_AGE_SECONDS - 60
    os.utime(stale, (stale_mtime, stale_mtime))

    now = time.time()
    for i in range(TOOL_RESULT_OVERFLOW_MAX_FILES + 5):
        f = overflow_dir / f"{100000 + i}_pre_{i:04d}.txt"
        f.write_text("x", encoding="utf-8")
        os.utime(f, (now - 1000 + i, now - 1000 + i))

    big = "X" * 2000
    helper._add_function_call_to_history(1, "t.prune", big, tool_call_id="tc1")

    assert not stale.exists()
    remaining = list(overflow_dir.iterdir())
    assert len(remaining) <= TOOL_RESULT_OVERFLOW_MAX_FILES


def test_all_three_history_role_paths_and_compaction_preserves_overflow_path(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=600, model_choices=("gpt-structured",))
    big_json = json.dumps({"status": "ok", "data": "M" * 4000})

    # 1) role="tool" (structured model + tool_call_id)
    helper._add_function_call_to_history(
        1, "tool.one", big_json, tool_call_id="tc_1", model_to_use="gpt-structured"
    )
    msg_tool = helper.conversations[1][-1]
    assert msg_tool["role"] == "tool"
    assert len(msg_tool["content"]) <= 600
    overflow_path = json.loads(msg_tool["content"])["overflow_path"]

    # 2) role="user" (structured model without tool_call_id)
    helper._add_function_call_to_history(
        1, "tool.two", "U" * 4000, tool_call_id=None, model_to_use="gpt-structured"
    )
    msg_user = helper.conversations[1][-1]
    assert msg_user["role"] == "user"
    assert msg_user["content"].startswith("Function tool.two returned: ")
    assert "truncated" in msg_user["content"]

    # 3) role="user" fallback (non-listed model without tool_call_id — never emits deprecated "function" role)
    helper._add_function_call_to_history(
        1, "tool.three", "F" * 4000, tool_call_id=None, model_to_use="llmgateway/big_context"
    )
    msg_fn = helper.conversations[1][-1]
    assert msg_fn["role"] == "user"
    assert msg_fn["content"].startswith("Function tool.three returned: ")
    assert "truncated" in msg_fn["content"]

    # Add enough newer role="tool" messages so the first tool message gets compacted
    for i in range(TOOL_RESULTS_KEEP_FULL):
        helper._add_function_call_to_history(
            1,
            f"tool.recent_{i}",
            f"ok {i}",
            tool_call_id=f"tc_recent_{i}",
            model_to_use="gpt-structured",
        )

    helper._compact_old_tool_results_history(1)

    compacted_first_tool = next(
        m for m in helper.conversations[1] if m.get("tool_call_id") == "tc_1"
    )
    compacted_payload = json.loads(compacted_first_tool["content"])
    assert compacted_payload["result"] == "compacted_tool_result"
    assert overflow_path in compacted_payload["paths"]


def test_overflow_max_bytes_utf8_multibyte_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import bot.llm.tool_results as oh

    # Choose byte limits that slice right inside 2-byte (Cyrillic) and 4-byte (emoji) UTF-8 chars.
    monkeypatch.setattr(oh, "TOOL_RESULT_OVERFLOW_MAX_BYTES", 17)
    helper = _make_helper(tmp_path, max_chars=200)

    cyrillic = "Привет мир " * 50
    helper._add_function_call_to_history(1, "t.cyrillic", cyrillic, tool_call_id="tc_cyr")

    emoji = "😀🚀🔥" * 100
    helper._add_function_call_to_history(1, "t.emoji", emoji, tool_call_id="tc_emo")

    overflow_files = sorted((tmp_path / "overflow" / "1").iterdir())
    assert len(overflow_files) == 2
    for path in overflow_files:
        raw_bytes = path.read_bytes()
        assert len(raw_bytes) <= 17
        decoded = raw_bytes.decode("utf-8", errors="strict")
        assert "\ufffd" not in decoded
        assert len(decoded) > 0


@pytest.mark.parametrize("falsy_error", [False, 0, [], "", None])
def test_falsy_error_not_promoted_in_truncated_json_dict(tmp_path: Path, falsy_error):
    helper = _make_helper(tmp_path, max_chars=700)
    raw = json.dumps({"error": falsy_error, "status": "ok", "body": "X" * 4000})

    helper._add_function_call_to_history(1, "t.falsy_err", raw, tool_call_id="tc1")

    parsed = json.loads(helper.conversations[1][-1]["content"])
    assert parsed["truncated"] is True
    assert "error" not in parsed


def test_bool_tool_result_max_chars_falls_back_to_default(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=True)  # type: ignore[arg-type]
    # Larger than int(True) == 1, but smaller than TOOL_RESULT_MAX_CHARS.
    text = "Z" * min(500, TOOL_RESULT_MAX_CHARS - 10)

    helper._add_function_call_to_history(1, "t.bool_cfg", text, tool_call_id="tc1")

    assert helper.conversations[1][-1]["content"] == text


def test_preserved_artifact_paths_and_summary_survive_history_compaction(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=900, model_choices=("gpt-structured",))
    raw = json.dumps(
        {
            "status": "ok",
            "message": "Generated report artifact successfully",
            "output_path": "/tmp/report_out.pdf",
            "file_path": "/tmp/report_raw.csv",
            "data": "L" * 5000,
        }
    )

    helper._add_function_call_to_history(
        1, "report.build", raw, tool_call_id="tc_art", model_to_use="gpt-structured"
    )
    stored_envelope = json.loads(helper.conversations[1][-1]["content"])
    assert stored_envelope["truncated"] is True
    assert stored_envelope["preserved"]["output_path"] == "/tmp/report_out.pdf"
    assert stored_envelope["preserved"]["file_path"] == "/tmp/report_raw.csv"
    overflow_path = stored_envelope["overflow_path"]

    for i in range(TOOL_RESULTS_KEEP_FULL):
        helper._add_function_call_to_history(
            1,
            f"tool.recent_{i}",
            f"ok {i}",
            tool_call_id=f"tc_recent_{i}",
            model_to_use="gpt-structured",
        )

    helper._compact_old_tool_results_history(1)

    compacted_msg = next(
        m for m in helper.conversations[1] if m.get("tool_call_id") == "tc_art"
    )
    compacted_payload = json.loads(compacted_msg["content"])
    assert compacted_payload["result"] == "compacted_tool_result"
    assert "/tmp/report_out.pdf" in compacted_payload["paths"]
    assert "/tmp/report_raw.csv" in compacted_payload["paths"]
    assert overflow_path in compacted_payload["paths"]
    assert "Generated report artifact successfully" in compacted_payload["summary"]
    assert not compacted_payload["summary"].startswith("JSON result with keys:")


def test_per_chat_overflow_scoping(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=300)
    helper.conversations[2] = [{"role": "system", "content": "sys"}]
    helper._chat_request_models[2] = "gpt-test"

    helper._add_function_call_to_history(1, "t.chat1", "A" * 2000, tool_call_id="tc1")
    helper._add_function_call_to_history(2, "t.chat2", "B" * 2000, tool_call_id="tc2")

    chat1_dir = tmp_path / "overflow" / "1"
    chat2_dir = tmp_path / "overflow" / "2"
    assert chat1_dir.is_dir()
    assert chat2_dir.is_dir()
    chat1_files = list(chat1_dir.iterdir())
    chat2_files = list(chat2_dir.iterdir())
    assert len(chat1_files) == 1
    assert len(chat2_files) == 1
    assert chat1_files[0].read_text(encoding="utf-8") == "A" * 2000
    assert chat2_files[0].read_text(encoding="utf-8") == "B" * 2000


def test_capped_success_false_payload_compacts_with_preserved_message(tmp_path: Path):
    helper = _make_helper(tmp_path, max_chars=900, model_choices=("gpt-structured",))
    raw = json.dumps(
        {
            "success": False,
            "message": "Validation failed",
            "blob": "x" * 50000,
        }
    )

    helper._add_function_call_to_history(
        1, "form.submit", raw, tool_call_id="tc_fail", model_to_use="gpt-structured"
    )
    stored = json.loads(helper.conversations[1][-1]["content"])
    assert stored["truncated"] is True
    assert stored["success"] is False
    assert stored["preserved"]["message"] == "Validation failed"

    for i in range(TOOL_RESULTS_KEEP_FULL):
        helper._add_function_call_to_history(
            1,
            f"tool.recent_{i}",
            f"ok {i}",
            tool_call_id=f"tc_recent_{i}",
            model_to_use="gpt-structured",
        )

    helper._compact_old_tool_results_history(1)

    compacted_msg = next(
        m for m in helper.conversations[1] if m.get("tool_call_id") == "tc_fail"
    )
    compacted_payload = json.loads(compacted_msg["content"])
    assert compacted_payload["result"] == "compacted_tool_result"
    assert "Validation failed" in compacted_payload["summary"]
    assert compacted_payload["summary"] != "success=false: success=false"


def test_tool_output_cap_and_overflow_error_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging

    helper = _make_helper(tmp_path, max_chars=400)
    with caplog.at_level(logging.INFO, logger="bot"):
        helper._add_function_call_to_history(1, "terminal.run", "A" * 2000, tool_call_id="tc1")

    assert any(
        record.levelno == logging.INFO
        and "Tool output capped" in record.getMessage()
        and "function_name=terminal.run" in record.getMessage()
        and "overflow_saved=True" in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()

    def _boom(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", _boom)

    with caplog.at_level(logging.INFO, logger="bot"):
        helper._add_function_call_to_history(1, "terminal.fail", "B" * 2000, tool_call_id="tc2")

    assert any(
        record.levelno == logging.WARNING
        and "Failed to save tool output overflow" in record.getMessage()
        and "function_name=terminal.fail" in record.getMessage()
        and "error=OSError" in record.getMessage()
        for record in caplog.records
    )
    assert any(
        record.levelno == logging.INFO
        and "Tool output capped" in record.getMessage()
        and "function_name=terminal.fail" in record.getMessage()
        and "overflow_saved=False" in record.getMessage()
        for record in caplog.records
    )
