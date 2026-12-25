import asyncio
import os
import re
import sys
import threading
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


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [True, False])
async def test_terminal_path_guard_refuses_without_spawning(monkeypatch, caplog, shell):
    async def fail_spawn(*args, **kwargs):
        raise AssertionError("process must not be spawned")

    monkeypatch.setattr(terminal_module.asyncio, "create_subprocess_shell", fail_spawn)
    monkeypatch.setattr(terminal_module.asyncio, "create_subprocess_exec", fail_spawn)
    caplog.set_level("INFO", logger=terminal_module.__name__)

    result = await TerminalPlugin().execute(
        "terminal", helper=None, command="cat /etc/passwd --marker", shell=shell,
    )

    assert result["success"] is False
    assert result["guard"] == "terminal_path_guard"
    assert result["error"].startswith("Path not allowed: /etc/passwd")
    assert "Path not allowed" in caplog.text
    assert "--marker" not in caplog.text


@pytest.mark.asyncio
async def test_terminal_path_guard_checks_cwd():
    result = await TerminalPlugin().execute("terminal", helper=None, command="ls", cwd="/etc")

    assert result["guard"] == "terminal_path_guard"


def test_terminal_spec_tells_model_which_paths_are_available():
    description = TerminalPlugin().get_spec()[0]["description"]

    assert str(terminal_module.REPO_ROOT) in description
    assert "/tmp" in description
    assert ".env" in description


def _venv_error(venv):
    return (
        f"TERMINAL_VENV={venv}: bin/python is missing or not accessible to the bot user. "
        f"Create it: sh scripts/setup-terminal-venv.sh {venv}"
    )


def _fake_venv(tmp_path):
    """Окружение-заглушка: bin/python ссылается на «базовый» Python, рядом своя программа hello."""
    base_python = tmp_path / "base" / "bin" / "python3.12"
    venv = tmp_path / "venv"
    for path in (base_python, venv / "bin" / "hello"):
        path.parent.mkdir(parents=True)
        path.write_text("#!/bin/sh\necho hello-from-venv\n")
        path.chmod(0o755)
    (venv / "bin" / "python").symlink_to(base_python)
    return venv


@pytest.mark.asyncio
async def test_terminal_without_venv_keeps_environment(monkeypatch):
    monkeypatch.delenv("TERMINAL_VENV", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/bot-venv")

    result = await TerminalPlugin().execute(
        "terminal", helper=None, command='printf "%s\\n%s" "$PATH" "$VIRTUAL_ENV"',
    )

    assert result["stdout"] == f"{os.environ['PATH']}\n/tmp/bot-venv"


@pytest.mark.asyncio
async def test_terminal_venv_goes_first_in_path(monkeypatch, tmp_path):
    venv = _fake_venv(tmp_path)
    monkeypatch.setenv("TERMINAL_VENV", str(venv))
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/bot-venv")

    result = await TerminalPlugin().execute(
        "terminal", helper=None, command='printf "%s\\n%s" "$PATH" "$VIRTUAL_ENV"',
    )

    assert result["stdout"] == f"{venv}/bin{os.pathsep}{os.environ['PATH']}\n{venv}"


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [True, False])
async def test_terminal_venv_programs_are_found(monkeypatch, tmp_path, shell):
    monkeypatch.setenv("TERMINAL_VENV", str(_fake_venv(tmp_path)))

    result = await TerminalPlugin().execute("terminal", helper=None, command="hello", shell=shell)

    assert result["stdout"] == "hello-from-venv\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [True, False])
async def test_terminal_missing_venv_is_an_error_without_spawning(monkeypatch, tmp_path, shell):
    async def fail_spawn(*args, **kwargs):
        raise AssertionError("process must not be spawned")

    monkeypatch.setattr(terminal_module.asyncio, "create_subprocess_shell", fail_spawn)
    monkeypatch.setattr(terminal_module.asyncio, "create_subprocess_exec", fail_spawn)
    missing = tmp_path / "no-venv"
    monkeypatch.setenv("TERMINAL_VENV", str(missing))

    result = await TerminalPlugin().execute("terminal", helper=None, command="echo hi", shell=shell)

    assert result == {"error": _venv_error(missing)}


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root проходит в любой каталог")
async def test_terminal_venv_python_in_closed_directory(monkeypatch, tmp_path):
    venv = _fake_venv(tmp_path)
    monkeypatch.setenv("TERMINAL_VENV", str(venv))
    closed = tmp_path / "base"
    closed.chmod(0)
    try:
        spec = TerminalPlugin().get_spec()[0]
        result = await TerminalPlugin().execute("terminal", helper=None, command="true")
    finally:
        closed.chmod(0o755)

    assert "Python libraries available" not in spec["description"]
    assert result == {"error": _venv_error(venv)}


@pytest.mark.asyncio
async def test_terminal_venv_of_unknown_user_is_an_error(monkeypatch):
    value = "~no-such-user-for-terminal/venv"
    monkeypatch.setenv("TERMINAL_VENV", value)

    spec = TerminalPlugin().get_spec()[0]
    result = await TerminalPlugin().execute("terminal", helper=None, command="true")

    assert "Python libraries available" not in spec["description"]
    assert result == {"error": _venv_error(value)}


@pytest.mark.asyncio
async def test_terminal_path_check_runs_in_thread_with_venv_read_roots(monkeypatch, tmp_path):
    venv = _fake_venv(tmp_path)
    monkeypatch.setenv("TERMINAL_VENV", str(venv))
    calls = []

    def spy(command, cwd, **kwargs):
        calls.append((kwargs, threading.current_thread() is threading.main_thread()))
        return None

    monkeypatch.setattr(terminal_module, "check_command_paths", spy)

    await TerminalPlugin().execute("terminal", helper=None, command="true")

    assert calls == [(
        {"shell": True, "extra_read_roots": (str(venv), str(tmp_path / "base"))},
        False,
    )]


def test_terminal_spec_lists_libraries_only_for_working_venv(monkeypatch, tmp_path):
    def description():
        return TerminalPlugin().get_spec()[0]["description"]

    monkeypatch.delenv("TERMINAL_VENV", raising=False)
    assert "Python libraries available" not in description()
    monkeypatch.setenv("TERMINAL_VENV", str(tmp_path / "no-venv"))
    assert "Python libraries available" not in description()
    monkeypatch.setenv("TERMINAL_VENV", str(_fake_venv(tmp_path)))
    assert f"Python libraries available: {terminal_module.TERMINAL_VENV_LIBRARIES}" in description()


def test_terminal_listed_libraries_are_in_requirements():
    requirements = (terminal_module.REPO_ROOT / "requirements-terminal.txt").read_text(encoding="utf-8")
    packages = {
        re.split(r"[<>=~!]", line)[0] for line in requirements.splitlines() if line and line[0] != "#"
    }

    assert set(terminal_module.TERMINAL_VENV_LIBRARIES.split(", ")) == packages
