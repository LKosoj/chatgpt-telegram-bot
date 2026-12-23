import asyncio
import sys
import time
import pytest

from bot.plugins import terminal as terminal_module
from bot.plugins.terminal import (
    BOUNDED_OUTPUT_HINT,
    TerminalPlugin,
)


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
async def test_terminal_waits_for_command_without_limit(monkeypatch):
    waits = []
    real_wait = asyncio.wait

    async def spy_wait(tasks, *, timeout=None):
        waits.append(timeout)
        return await real_wait(tasks, timeout=timeout)

    monkeypatch.setattr(terminal_module, "EXIT_POLL_SECONDS", 0.05)
    monkeypatch.setattr(terminal_module.asyncio, "wait", spy_wait)

    result = await TerminalPlugin().execute(
        "terminal", helper=None, command="sleep 0.4; printf done", shell=True,
    )

    assert result["success"] is True
    assert result["stdout"] == "done"
    # Опрос только продлевает ожидание, а не обрывает команду
    assert len(waits) > 3


@pytest.mark.asyncio
async def test_terminal_accepts_long_explicit_timeout():
    result = await TerminalPlugin().execute(
        "terminal", helper=None, command="printf ok", shell=True, timeout=86400,
    )
    assert result["stdout"] == "ok"


@pytest.mark.asyncio
async def test_terminal_explicit_timeout_returns_collected_output():
    result = await TerminalPlugin().execute(
        "terminal", helper=None, command="printf partial; sleep 30", shell=True, timeout=0.5,
    )
    assert "timed out" in result["error"]
    assert result["stdout"] == "partial"


@pytest.mark.asyncio
async def test_terminal_returns_when_background_child_holds_output(monkeypatch):
    monkeypatch.setattr(terminal_module, "EXIT_POLL_SECONDS", 0.05)
    monkeypatch.setattr(terminal_module, "POST_KILL_DRAIN_TIMEOUT_SECONDS", 0.2)

    result = await asyncio.wait_for(
        TerminalPlugin().execute("terminal", helper=None, command="sleep 8 & printf started", shell=True),
        timeout=5,
    )

    assert result["success"] is True
    assert result["stdout"] == "started"


def test_terminal_spec_tells_model_to_omit_timeout():
    spec = TerminalPlugin().get_spec()[0]
    timeout_desc = spec["parameters"]["properties"]["timeout"]["description"]

    assert "Omit it" in timeout_desc
    assert "timeout" not in spec["parameters"]["required"]
