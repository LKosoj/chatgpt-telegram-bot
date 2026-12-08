import asyncio
import sys
import time
import pytest

from bot.plugins import terminal as terminal_module
from bot.plugins.terminal import (
    BACKGROUND_MAX_TIMEOUT_SECONDS,
    BOUNDED_OUTPUT_HINT,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    TerminalPlugin,
)
from bot.request_context import RequestContext


@pytest.mark.asyncio
async def test_terminal_truncates_large_stdout_with_bounded_output_hint(monkeypatch):
    monkeypatch.setattr(terminal_module, "OUTPUT_BYTE_LIMIT", 32)
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="printf '%s' 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'",
        shell=True,
    )

    assert result["success"] is True
    assert result["output_truncated"] is True
    assert result["stdout_truncated"] is True
    assert result["stderr_truncated"] is False
    assert result["output_limit_bytes"] == 32
    assert result["stdout"].endswith("\n... [truncated]")
    assert result["output_hint"] == BOUNDED_OUTPUT_HINT


@pytest.mark.asyncio
async def test_terminal_blocks_pip_break_system_packages():
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="pip3 install --break-system-packages Pillow",
        shell=True,
    )

    assert result["success"] is False
    assert result["guard"] == "terminal_command_guard"
    assert "--break-system-packages" in result["error"]


@pytest.mark.asyncio
async def test_terminal_blocks_install_command_piped_to_tail():
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="which python3; pip3 install Pillow 2>&1 | tail -3",
        shell=True,
    )

    assert result["success"] is False
    assert result["guard"] == "terminal_command_guard"
    assert "hides the installer exit code" in result["error"]


@pytest.mark.parametrize(
    "command",
    [
        "npm install 2>&1 | tail -20",
        "apt-get install -y libreoffice 2>&1 | tail -30",
        "uv pip install Pillow | tee install.log | tail -5",
    ],
)
def test_terminal_guard_blocks_install_commands_before_tail(command):
    assert TerminalPlugin._guard_command(command) is not None


def test_terminal_guard_allows_install_log_tail_with_preserved_exit_code():
    command = "pip3 install Pillow >install.log 2>&1; rc=$?; tail -30 install.log; exit $rc"

    assert TerminalPlugin._guard_command(command) is None


@pytest.mark.asyncio
async def test_terminal_allows_install_log_tail_with_preserved_exit_code(tmp_path):
    plugin = TerminalPlugin()
    log_path = tmp_path / "install.log"

    result = await plugin.execute(
        "terminal",
        helper=None,
        command=f"printf 'ok\\n' >{log_path}; rc=$?; tail -30 {log_path}; exit $rc",
        shell=True,
    )

    assert result["success"] is True
    assert result["stdout"] == "ok\n"


def test_terminal_spec_tells_model_to_keep_output_bounded():
    spec = TerminalPlugin().get_spec()[0]

    assert "Keep output bounded" in spec["description"]
    assert "exact known paths" in spec["description"]


@pytest.mark.asyncio
async def test_terminal_timeout_kills_child_processes():
    """Timeout must kill the whole process group, including grandchildren."""
    plugin = TerminalPlugin()

    # Parent shell spawns a child sleep; parent sleeps too.  Timeout fires
    # before either finishes.  If only the shell is killed the child survives
    # and process.wait() would block forever — the test itself times out then.
    result = await plugin.execute(
        "terminal",
        helper=None,
        command="sleep 60 & sleep 60",
        shell=True,
        timeout=0.5,
    )

    assert result["success"] is False
    assert "timed out" in result["error"]


@pytest.mark.asyncio
async def test_terminal_large_output_truncated_by_bounded_reader(monkeypatch):
    """Bounded reader stops after OUTPUT_BYTE_LIMIT bytes and sets truncated flags."""
    monkeypatch.setattr(terminal_module, "OUTPUT_BYTE_LIMIT", 64)
    plugin = TerminalPlugin()

    # yes produces an infinite stream of 'y\n'; the bounded reader must stop it.
    result = await plugin.execute(
        "terminal",
        helper=None,
        command="yes",
        shell=True,
        timeout=5.0,
    )

    assert result["output_truncated"] is True
    assert result["stdout_truncated"] is True
    assert result["stdout"].endswith("\n... [truncated]")
    assert result["output_limit_bytes"] == 64
    # stdout_bytes reflects bytes read, not total written — must be <= limit
    assert result["stdout_bytes"] <= 64


@pytest.mark.asyncio
async def test_terminal_output_exactly_at_limit_not_truncated(monkeypatch):
    """Output whose byte length exactly equals OUTPUT_BYTE_LIMIT must not be truncated."""
    limit = 32
    monkeypatch.setattr(terminal_module, "OUTPUT_BYTE_LIMIT", limit)
    plugin = TerminalPlugin()

    # printf produces exactly 32 bytes, no newline
    payload = "A" * limit
    result = await plugin.execute(
        "terminal",
        helper=None,
        command=f"printf '%s' '{payload}'",
        shell=True,
    )

    assert result["success"] is True
    assert result.get("output_truncated") is not True
    assert result.get("stdout_truncated") is not True
    assert result["stdout"] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_timeout",
    [
        True,
        False,
        "10",
        "not-a-number",
        [],
        0,
        0.0,
        -1,
        -0.5,
        float("inf"),
        float("-inf"),
        float("nan"),
        MAX_TIMEOUT_SECONDS + 1,
    ],
)
async def test_terminal_rejects_invalid_timeout(bad_timeout):
    plugin = TerminalPlugin()
    result = await plugin.execute(
        "terminal",
        helper=None,
        command="echo hi",
        shell=True,
        timeout=bad_timeout,
    )
    assert "error" in result
    assert "timeout" in result["error"]


@pytest.mark.asyncio
async def test_terminal_none_timeout_uses_default():
    plugin = TerminalPlugin()
    result = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=None,
    )
    assert result["success"] is True
    assert result["stdout"] == "ok"


@pytest.mark.asyncio
async def test_terminal_preserves_stderr_when_stdout_hits_limit(monkeypatch):
    monkeypatch.setattr(terminal_module, "OUTPUT_BYTE_LIMIT", 64)
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="printf 'ERR_MARKER\\n' >&2; sleep 0.05; yes",
        shell=True,
        timeout=5.0,
    )

    assert result["output_truncated"] is True
    assert result["stdout_truncated"] is True
    assert "ERR_MARKER" in result["stderr"]


@pytest.mark.asyncio
async def test_terminal_post_kill_drain_timeout_handles_daemonized_grandchild(monkeypatch):
    monkeypatch.setattr(terminal_module, "POST_KILL_DRAIN_TIMEOUT_SECONDS", 0.2)
    plugin = TerminalPlugin()

    # Spawn a grandchild in its own session that keeps stdout open for 3s.
    cmd = (
        f"{sys.executable} -c "
        "\"import os, subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3)'], start_new_session=True); "
        "time.sleep(3)\""
    )
    start = time.monotonic()
    result = await plugin.execute(
        "terminal",
        helper=None,
        command=cmd,
        shell=True,
        timeout=0.2,
    )
    elapsed = time.monotonic() - start

    assert result["success"] is False
    assert "timed out" in result["error"]
    assert elapsed < 2.0


@pytest.mark.asyncio
async def test_terminal_close_async_terminates_active_processes():
    plugin = TerminalPlugin()

    task = asyncio.create_task(
        plugin.execute(
            "terminal",
            helper=None,
            command="sleep 30",
            shell=True,
            timeout=30,
        )
    )
    for _ in range(50):
        if plugin._active_processes:
            break
        await asyncio.sleep(0.02)
    assert plugin._active_processes

    await plugin.close_async()
    assert not plugin._active_processes

    result = await asyncio.wait_for(task, timeout=3.0)
    assert result["success"] is False


@pytest.mark.asyncio
async def test_terminal_external_cancel_kills_process_and_cleans_active_set():
    plugin = TerminalPlugin()

    task = asyncio.create_task(
        plugin.execute(
            "terminal",
            helper=None,
            command="sleep 30",
            shell=True,
            timeout=30,
        )
    )
    for _ in range(50):
        if plugin._active_processes:
            break
        await asyncio.sleep(0.02)
    assert plugin._active_processes
    proc = next(iter(plugin._active_processes))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not plugin._active_processes
    await asyncio.wait_for(proc.wait(), timeout=2.0)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_terminal_timeout_when_process_closes_pipes_and_keeps_sleeping():
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="exec >/dev/null 2>&1; sleep 5",
        shell=True,
        timeout=0.2,
    )

    assert result["success"] is False
    assert "timed out" in result["error"]


@pytest.mark.asyncio
async def test_terminal_max_timeout_env_override_boundary(monkeypatch):
    monkeypatch.setenv("TERMINAL_MAX_TIMEOUT_SECONDS", "900")
    monkeypatch.delenv("TERMINAL_BACKGROUND_MAX_TIMEOUT_SECONDS", raising=False)
    plugin = TerminalPlugin()

    allowed = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=900,
    )
    assert allowed["success"] is True
    assert allowed["stdout"] == "ok"

    rejected = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=901,
    )
    assert "error" in rejected
    assert "must not exceed 900 seconds" in rejected["error"]


@pytest.mark.asyncio
async def test_terminal_background_context_uses_higher_default_ceiling(monkeypatch):
    monkeypatch.delenv("TERMINAL_MAX_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("TERMINAL_BACKGROUND_MAX_TIMEOUT_SECONDS", raising=False)
    plugin = TerminalPlugin()

    interactive_ctx = RequestContext(chat_id=1, user_id=2, background=False)
    background_ctx = RequestContext(chat_id=1, user_id=2, background=True)

    interactive_rejected = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=MAX_TIMEOUT_SECONDS + 1,
        request_context=interactive_ctx,
    )
    assert "error" in interactive_rejected
    assert f"must not exceed {MAX_TIMEOUT_SECONDS} seconds" in interactive_rejected["error"]

    background_allowed = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=BACKGROUND_MAX_TIMEOUT_SECONDS,
        request_context=background_ctx,
    )
    assert background_allowed["success"] is True
    assert background_allowed["stdout"] == "ok"

    background_rejected = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=BACKGROUND_MAX_TIMEOUT_SECONDS + 1,
        request_context=background_ctx,
    )
    assert "error" in background_rejected
    assert f"must not exceed {BACKGROUND_MAX_TIMEOUT_SECONDS} seconds" in background_rejected["error"]


@pytest.mark.asyncio
async def test_terminal_background_max_timeout_env_override(monkeypatch):
    monkeypatch.setenv("TERMINAL_BACKGROUND_MAX_TIMEOUT_SECONDS", "1800")
    plugin = TerminalPlugin()
    background_ctx = RequestContext(chat_id=1, user_id=2, background=True)

    allowed = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=1800,
        request_context=background_ctx,
    )
    assert allowed["success"] is True
    assert allowed["stdout"] == "ok"

    rejected = await plugin.execute(
        "terminal",
        helper=None,
        command="printf ok",
        shell=True,
        timeout=1800.5,
        request_context=background_ctx,
    )
    assert "error" in rejected
    assert "must not exceed 1800 seconds" in rejected["error"]


@pytest.mark.parametrize("raw_value", ["", "abc", "0", "-5", "nan", "inf", "-inf"])
def test_terminal_invalid_timeout_env_vars_fall_back_to_defaults(monkeypatch, raw_value):
    monkeypatch.setenv("TERMINAL_DEFAULT_TIMEOUT_SECONDS", raw_value)
    monkeypatch.setenv("TERMINAL_MAX_TIMEOUT_SECONDS", raw_value)
    monkeypatch.setenv("TERMINAL_BACKGROUND_MAX_TIMEOUT_SECONDS", raw_value)

    assert terminal_module._default_timeout_seconds() == float(DEFAULT_TIMEOUT_SECONDS)
    assert terminal_module._max_timeout_seconds() == float(MAX_TIMEOUT_SECONDS)
    assert terminal_module._background_max_timeout_seconds() == float(
        BACKGROUND_MAX_TIMEOUT_SECONDS
    )


@pytest.mark.asyncio
async def test_terminal_default_timeout_clamped_to_effective_max(monkeypatch):
    monkeypatch.setenv("TERMINAL_DEFAULT_TIMEOUT_SECONDS", "10")
    monkeypatch.setenv("TERMINAL_MAX_TIMEOUT_SECONDS", "0.2")
    plugin = TerminalPlugin()

    result = await plugin.execute(
        "terminal",
        helper=None,
        command="sleep 5",
        shell=True,
    )

    assert result["success"] is False
    assert "Command timed out after 0.2s" in result["error"]


def test_terminal_spec_timeout_description_reflects_configured_limits_and_guidance(monkeypatch):
    monkeypatch.setenv("TERMINAL_DEFAULT_TIMEOUT_SECONDS", "300")
    monkeypatch.setenv("TERMINAL_MAX_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("TERMINAL_BACKGROUND_MAX_TIMEOUT_SECONDS", "2400")

    spec = TerminalPlugin().get_spec()[0]
    timeout_desc = spec["parameters"]["properties"]["timeout"]["description"]

    assert "default: 120s" in timeout_desc
    assert "120s interactive" in timeout_desc
    assert "2400s background" in timeout_desc
    assert "15-30s" in timeout_desc
    assert "polling" in timeout_desc
