import asyncio
import json
import shutil
import subprocess
import sys

import pytest

from bot.env_utils import SAFE_SUBPROCESS_ENV_KEYS, build_safe_subprocess_env
from bot.plugins.agent_tools.skills_installer import _SkillsInstallerMixin
from bot.plugins.agent_tools.skills_runner import _SkillsRunnerMixin
from bot.plugins.codeinterpreter import CodeInterpreterPlugin
from bot.plugins.terminal import TerminalPlugin


SECRET_ENV_VARS = {
    "OPENAI_API_KEY": "sk-secret-openai-key",
    "TELEGRAM_BOT_TOKEN": "123456:telegram-secret-token",
    "HINDSIGHT_API_KEY": "hindsight-secret",
    "MY_SECRET_TOKEN": "custom-secret-token",
    "SSH_AUTH_SOCK": "/tmp/fake-ssh-agent.sock",
}


def _set_secret_env(monkeypatch) -> None:
    for key, value in SECRET_ENV_VARS.items():
        monkeypatch.setenv(key, value)


def test_build_safe_subprocess_env_strips_secrets_and_keeps_safe_vars(monkeypatch):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("TZ", "")

    env = build_safe_subprocess_env({"CUSTOM_VAR": "ok", "IGNORED_NONE": None})

    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in env
        assert secret_key not in SAFE_SUBPROCESS_ENV_KEYS

    assert env["PATH"] == "/usr/bin:/bin"
    assert env["LANG"] == "C.UTF-8"
    assert "TZ" not in env
    assert env["CUSTOM_VAR"] == "ok"
    assert "IGNORED_NONE" not in env


def test_build_safe_subprocess_env_with_empty_inherit_keys(monkeypatch):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("LANG", "C.UTF-8")

    env = build_safe_subprocess_env({"ONLY_KEY": "1"}, inherit_keys=())

    assert env == {"ONLY_KEY": "1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [True, False])
async def test_terminal_subprocess_does_not_receive_secrets(monkeypatch, tmp_path, shell):
    _set_secret_env(monkeypatch)
    plugin = TerminalPlugin()
    cmd = f"{sys.executable} -c 'import json, os; print(json.dumps(dict(os.environ)))'"

    result = await plugin.execute(
        "terminal",
        helper=None,
        command=cmd,
        cwd=str(tmp_path),
        shell=shell,
    )

    assert result["success"] is True, result
    child_env = json.loads(result["stdout"])
    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in child_env
    assert "PATH" in child_env


def test_skills_runner_script_env_does_not_leak_secrets(monkeypatch, tmp_path):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    runner = _SkillsRunnerMixin()

    env = runner._script_env(skill_id="demo-skill", scope="chat:1", workdir=tmp_path)

    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in env
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["SKILL_WORKDIR"] == str(tmp_path)
    assert env["SKILL_ID"] == "demo-skill"
    assert env["SKILL_SCOPE"] == "chat:1"


def test_skills_installer_clone_git_source_passes_sanitized_env(monkeypatch, tmp_path):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    captured = {}

    class _Installer(_SkillsInstallerMixin):
        install_timeout = 30

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", fake_run)

    clone_dir, err = _Installer()._clone_git_source("https://example.com/repo.git", tmp_path)

    assert err is None
    assert clone_dir == tmp_path / "git-source"
    env = captured["env"]
    assert isinstance(env, dict)
    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in env
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.asyncio
async def test_skills_installer_run_skills_cli_passes_sanitized_env(monkeypatch, tmp_path):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    captured = {}

    class _DummyStream:
        async def read(self, _n: int = -1) -> bytes:
            return b""

    class _DummyProcess:
        def __init__(self):
            self.stdout = _DummyStream()
            self.stderr = _DummyStream()
            self.returncode = 0

        async def wait(self):
            return 0

    class _Installer(_SkillsInstallerMixin):
        skills_dir = tmp_path
        output_max_chars = 4096

        def _ensure_paths(self):
            self.skills_dir.mkdir(parents=True, exist_ok=True)

        async def _read_capped(self, _stream, _limit):
            return b""

        def _strip_ansi(self, text: str) -> str:
            return text

        def _truncate(self, text: str) -> str:
            return text

    async def fake_exec(*cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return _DummyProcess()

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    result = await _Installer()._run_skills_cli(["find", "demo"], timeout=10)

    assert result["success"] is True
    env = captured["env"]
    assert isinstance(env, dict)
    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in env
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["NO_COLOR"] == "1"
    assert env["FORCE_COLOR"] == "0"


def test_codeinterpreter_build_subprocess_env_does_not_leak_secrets(monkeypatch, tmp_path):
    _set_secret_env(monkeypatch)
    monkeypatch.setenv("LANG", "C.UTF-8")

    plugin = object.__new__(CodeInterpreterPlugin)
    plugin.python_alias_dir = str(tmp_path / "bin")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    env = plugin._build_subprocess_env(run_dir)

    for secret_key in SECRET_ENV_VARS:
        assert secret_key not in env
    assert set(env.keys()) == {
        "PATH",
        "HOME",
        "TMPDIR",
        "MPLBACKEND",
        "PYTHONUNBUFFERED",
    }
    assert env["HOME"] == str(run_dir)
    assert env["TMPDIR"] == str(run_dir / "tmp")
    assert env["MPLBACKEND"] == "Agg"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert str(tmp_path / "bin") in env["PATH"]
