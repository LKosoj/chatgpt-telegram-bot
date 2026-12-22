import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import uuid

from bs4 import BeautifulSoup
import pytest

import bot.plugins.codeinterpreter as codeinterpreter
from bot.plugins.codeinterpreter import CodeInterpreterPlugin
from bot import net_safety


def _plugin(tmp_path):
    plugin = object.__new__(CodeInterpreterPlugin)
    plugin.timeout_seconds = 20
    plugin.python_alias_dir = str(tmp_path / "bin")
    plugin.data_dir = tmp_path / "data"
    plugin.output_dir = tmp_path / "output"
    plugin.plots_dir = tmp_path / "output" / "plots"
    plugin.data = None
    plugin.max_download_bytes = 50_000_000
    return plugin


def _style_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    return "\n".join(style.get_text() for style in soup.find_all("style"))


@pytest.mark.asyncio
async def test_code_prompt_python_is_executed_without_regeneration(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)

    async def fail_generate_code(*_args, **_kwargs):
        raise AssertionError("generate_code should not be called for Python code prompts")

    async def explain_code(_code):
        return "explanation"

    monkeypatch.setattr(plugin, "generate_code", fail_generate_code)
    monkeypatch.setattr(plugin, "explain_code", explain_code)
    monkeypatch.setattr(plugin, "advanced_visualization", lambda *_args, **_kwargs: None)

    result = await plugin.run_code(None, "print('hello from code')", "direct", attempts=1)

    assert "hello from code" in result


@pytest.mark.asyncio
async def test_direct_python_code_returns_subprocess_errors_without_internal_debug(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)

    async def fail_debug_code(*_args, **_kwargs):
        raise AssertionError("debug_code should not be called for direct Python code")

    monkeypatch.setattr(plugin, "debug_code", fail_debug_code)
    monkeypatch.setattr(plugin, "advanced_visualization", lambda *_args, **_kwargs: None)

    result = await plugin.run_code(
        None,
        "print('STDERR: TypeError: Cannot create property options on string')",
        "direct_error",
        attempts=3,
    )

    assert "TypeError: Cannot create property options on string" in result


@pytest.mark.asyncio
async def test_debug_code_adds_re_sub_group_hint(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    prompts = []

    async def fake_generate_code(prompt, session_id):
        prompts.append((prompt, session_id))
        return "fixed code"

    monkeypatch.setattr(plugin, "generate_code", fake_generate_code)

    result = await plugin.debug_code(
        "text = re.sub(pattern, r'\\g<<1>', text)",
        "bad character in group name '<1' at position 3",
        "",
        "debug-session",
    )

    assert result == "fixed code"
    assert prompts[0][1] == "debug-session"
    assert "\\g<1>" in prompts[0][0]
    assert "lambda replacement" in prompts[0][0]
    assert "\\g<<1>" in prompts[0][0]


@pytest.mark.asyncio
async def test_execute_code_returns_syntax_error_without_keyerror(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = await plugin.execute_code("for")

    assert "error" in result
    assert "Syntax" in result["error"] or "syntax" in result["error"]


@pytest.mark.asyncio
async def test_execute_code_exposes_python_command_alias(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "/usr/sbin")

    result = await plugin._execute_code(
        "import subprocess\n"
        "result = subprocess.run(['python', '-c', 'print(\"alias-ok\")'], capture_output=True, text=True)\n"
        "print(result.stdout.strip())\n"
    )

    assert result["__captured_print__"] == "alias-ok"


@pytest.mark.asyncio
async def test_execute_code_captures_system_exit_instead_of_crashing_bot(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = await plugin._execute_code("import sys\nprint('before exit')\nsys.exit(1)\n")

    assert result["error"] == "Выполняемый код вызвал sys.exit(1)"
    assert result["output"] == "before exit"


@pytest.mark.asyncio
async def test_deep_analysis_direct_file_result_also_includes_text_result(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.chdir(tmp_path)

    async def fake_run_code(_data_path, _code_prompt, _session_id):
        return "STDOUT text"

    monkeypatch.setattr(plugin, "run_code", fake_run_code)
    monkeypatch.setattr(plugin, "advanced_visualization", lambda *_args, **_kwargs: None)

    result = await plugin.execute("deep_analysis", helper=None, code_prompt="print('x')")

    assert result["result"] == "STDOUT text"
    assert result["direct_result"]["kind"] == "file"


def test_advanced_visualization_generates_mobile_responsive_shell(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    cwd = tmp_path / "cwd"
    output_dir = tmp_path / "runtime-output"
    data_dir = tmp_path / "runtime-data"
    plots_dir = tmp_path / "runtime-plots"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("BOT_OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("BOT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("BOT_PLOTS_DIR", str(plots_dir))
    plugin.output_dir = output_dir
    plugin.data_dir = data_dir
    plugin.plots_dir = plots_dir

    plugin.advanced_visualization("stdout with a very_long_unbroken_result_value", "mobiletest")

    html_path = output_dir / "interactive_plots_mobiletest.html"
    assert html_path.exists()
    assert not (cwd / "output").exists()
    assert not (cwd / "data").exists()
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    viewport = soup.find("meta", attrs={"name": "viewport"})

    assert viewport is not None
    assert viewport["content"] == "width=device-width, initial-scale=1"

    css = _style_text(html)
    assert "@media (max-width: 640px)" in css
    assert ".result-container" in css
    assert "overflow-x: auto" in css


@pytest.mark.asyncio
async def test_download_file_uses_safe_get_and_writes_content(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    calls = []

    async def fake_safe_get(url, *, max_bytes, timeout):
        calls.append({"url": url, "max_bytes": max_bytes, "timeout": timeout})
        return net_safety.SafeResponse(status_code=200, headers={}, content=b"file-bytes")

    monkeypatch.setattr(codeinterpreter.net_safety, "safe_get", fake_safe_get)

    result = await plugin.download_file("http://example.test/data.csv")

    assert calls == [{
        "url": "http://example.test/data.csv",
        "max_bytes": plugin.max_download_bytes,
        "timeout": 30.0,
    }]
    assert result is not None
    assert Path(result).read_bytes() == b"file-bytes"


@pytest.mark.asyncio
async def test_download_file_returns_none_on_unsafe_url(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)

    async def fake_safe_get(url, *, max_bytes, timeout):
        raise net_safety.UnsafeURLError("refused")

    monkeypatch.setattr(codeinterpreter.net_safety, "safe_get", fake_safe_get)

    result = await plugin.download_file("http://169.254.169.254/x")

    assert result is None


@pytest.mark.asyncio
async def test_download_file_returns_none_on_response_too_large(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)

    async def fake_safe_get(url, *, max_bytes, timeout):
        raise net_safety.ResponseTooLargeError("too big")

    monkeypatch.setattr(codeinterpreter.net_safety, "safe_get", fake_safe_get)

    result = await plugin.download_file("http://example.test/huge.csv")

    assert result is None


# ---------------------------------------------------------------------------
# P4 hardening & isolation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_code_isolates_subprocess_env(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg-secret-do-not-leak")

    result = await plugin._execute_code(
        "import json, os\n"
        "print(json.dumps(dict(os.environ)))\n"
    )

    assert result["ok"] is True
    assert result["returncode"] == 0
    env_dict = json.loads(result["__captured_print__"])
    assert "OPENAI_API_KEY" not in env_dict
    assert "TELEGRAM_BOT_TOKEN" not in env_dict
    assert set(env_dict.keys()) - {"LC_CTYPE", "PWD"} == {
        "PATH",
        "HOME",
        "TMPDIR",
        "MPLBACKEND",
        "PYTHONUNBUFFERED",
    }
    assert env_dict["MPLBACKEND"] == "Agg"
    assert env_dict["PYTHONUNBUFFERED"] == "1"


def _host_pids_with_marker(marker: str) -> list:
    """Хостовый скан /proc: pid-ы процессов, в cmdline которых есть маркер (кроме текущего)."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as fh:
                if marker.encode() in fh.read():
                    found.append(int(entry))
        except OSError:
            continue
    return found


@pytest.mark.asyncio
async def test_execute_code_timeout_kills_process_group(tmp_path):
    plugin = _plugin(tmp_path)
    plugin.timeout_seconds = 3
    marker = f"ci_marker_{uuid.uuid4().hex}"

    # Под bwrap свои pid-ы и свой /tmp, поэтому внука ищем на хосте по маркеру в cmdline
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)  # {marker}'])\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )
    result = await plugin._execute_code(code)

    assert result["ok"] is False
    assert "Время выполнения кода истекло" in result["error"]
    assert "started" in result["__captured_print__"]

    survivors = _host_pids_with_marker(marker)
    for _ in range(100):
        if not survivors:
            break
        await asyncio.sleep(0.05)
        survivors = _host_pids_with_marker(marker)
    assert not survivors, f"Grandchild processes {survivors} survived timeout kill"


@pytest.mark.asyncio
async def test_execute_code_bounds_stdout_flood(tmp_path):
    plugin = _plugin(tmp_path)
    plugin.subprocess_output_bytes = 1024

    result = await plugin._execute_code("print('A' * 200_000)\n")

    assert result["ok"] is True
    assert result["returncode"] == 0
    captured = result["__captured_print__"]
    assert len(captured) < 2048
    assert "усечён" in captured


@pytest.mark.asyncio
async def test_execute_code_module_not_found_does_not_install_pip(tmp_path):
    plugin = _plugin(tmp_path)
    assert not hasattr(plugin, "install_package")
    assert not hasattr(plugin, "preinstall_required_packages")
    assert not hasattr(plugin, "package_installed")

    result = await plugin._execute_code("import nonexistent_pkg_xyz_98765\n")

    assert result["ok"] is False
    assert result["returncode"] == 1
    assert "nonexistent_pkg_xyz_98765" in result["error"]
    assert "Автоматическая установка пакетов отключена" in result["error"]


@pytest.mark.asyncio
async def test_direct_code_runtime_error_returns_error_without_debug(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)

    async def fail_debug_code(*_args, **_kwargs):
        raise AssertionError("debug_code must not be called for direct_code errors")

    monkeypatch.setattr(plugin, "debug_code", fail_debug_code)

    result = await plugin.run_code(None, "x = 1 / 0\nprint(x)", "divzero", attempts=3)

    assert isinstance(result, dict)
    assert "error" in result
    assert "ZeroDivisionError" in result["error"]


def test_is_error_result_uses_structured_fields_only(tmp_path):
    plugin = _plugin(tmp_path)

    assert plugin.is_error_result({
        "ok": True,
        "returncode": 0,
        "__captured_print__": "error: 0\nошибка: не найдена\nname is not defined",
        "output": "error in text",
    }) is False
    assert plugin.is_error_result({"ok": False, "returncode": 0}) is True
    assert plugin.is_error_result({"ok": True, "returncode": 1}) is True
    assert plugin.is_error_result({"error": "boom"}) is True
    assert plugin.is_error_result({"error": ""}) is False


@pytest.mark.asyncio
async def test_run_code_returns_error_when_download_file_returns_none(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)

    async def fake_download_file(_url, session_id=None):
        return None

    monkeypatch.setattr(plugin, "download_file", fake_download_file)

    result = await plugin.run_code("http://example.test/missing.csv", "print(1)", "s1")

    assert isinstance(result, dict)
    assert "error" in result
    assert "missing.csv" in result["error"]


@pytest.mark.asyncio
async def test_download_file_with_session_id_saves_suffixed_only(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)

    async def fake_safe_get(url, *, max_bytes, timeout):
        return net_safety.SafeResponse(status_code=200, headers={}, content=b"a,b\n1,2\n")

    monkeypatch.setattr(codeinterpreter.net_safety, "safe_get", fake_safe_get)

    saved = await plugin.download_file("http://example.test/report.csv", session_id="sess42")

    assert saved is not None
    saved_path = Path(saved)
    assert saved_path.name == "report_sess42.csv"
    assert saved_path.read_bytes() == b"a,b\n1,2\n"
    assert not (plugin._data_dir() / "report.csv").exists()


def test_advanced_visualization_escapes_html_xss(tmp_path):
    plugin = _plugin(tmp_path)
    payload = "<script>alert('xss')</script> & <b>tag</b>"

    plugin.advanced_visualization(payload, "xss1")

    html_path = plugin._interactive_html_path("xss1")
    content = html_path.read_text(encoding="utf-8")
    assert "<script>alert('xss')</script>" not in content
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt; &amp; &lt;b&gt;tag&lt;/b&gt;" in content


@pytest.mark.asyncio
async def test_explain_code_uses_output_max_tokens_and_fallback(tmp_path):
    plugin = _plugin(tmp_path)
    recorded_kwargs = []

    async def fake_chat_completion(**kwargs):
        recorded_kwargs.append(kwargs)
        msg = types.SimpleNamespace(content="explained")
        choice = types.SimpleNamespace(message=msg)
        return types.SimpleNamespace(choices=[choice])

    # With get_output_max_tokens()
    plugin.openai = types.SimpleNamespace(
        config={"model": "test-model"},
        chat_completion=fake_chat_completion,
        get_output_max_tokens=lambda: 2048,
    )
    res1 = await plugin.explain_code("print(1)")
    assert res1 == "explained"
    assert recorded_kwargs[-1]["max_tokens"] == 2048

    # Without get_output_max_tokens() -> fallback 4096
    plugin.openai = types.SimpleNamespace(
        config={"model": "test-model"},
        chat_completion=fake_chat_completion,
    )
    res2 = await plugin.explain_code("print(2)")
    assert res2 == "explained"
    assert recorded_kwargs[-1]["max_tokens"] == 4096


@pytest.mark.asyncio
async def test_execute_truncates_result_but_keeps_full_html(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path)
    plugin.max_result_chars = 100
    full_text = "Z" * 500

    async def fake_run_code(_data_path, _code_prompt, _session_id):
        return full_text

    monkeypatch.setattr(plugin, "run_code", fake_run_code)

    res = await plugin.execute("deep_analysis", helper=None, code_prompt="print(1)")

    assert len(res["result"]) < 250
    assert res["result"].startswith("Z" * 100)
    assert "усечён" in res["result"]
    html_file = Path(res["direct_result"]["value"])
    assert html_file.exists()
    assert full_text in html_file.read_text(encoding="utf-8")


def test_plugin_marks_returns_untrusted_content(tmp_path):
    assert CodeInterpreterPlugin.returns_untrusted_content is True
    assert _plugin(tmp_path).returns_untrusted_content is True


@pytest.mark.asyncio
async def test_get_background_tasks_and_ttl_cleanup(tmp_path):
    plugin = _plugin(tmp_path)
    plugin.artifact_ttl_seconds = 3600

    tasks = plugin.get_background_tasks()
    assert len(tasks) == 1
    task = tasks[0]
    assert task.name == "cleanup_artifacts"
    assert task.interval_seconds == 3600.0
    assert task.coroutine_factory == plugin._cleanup_stale_files

    now = time.time()
    old_mtime = now - 7200
    fresh_mtime = now - 60

    old_files = []
    fresh_files = []
    for directory, name in (
        (plugin._data_dir(), "data.csv"),
        (plugin._plots_dir(), "plot.png"),
        (plugin._output_dir(), "interactive_plots_1.html"),
    ):
        old_p = directory / f"old_{name}"
        old_p.write_text("old", encoding="utf-8")
        os.utime(old_p, (old_mtime, old_mtime))
        old_files.append(old_p)

        fresh_p = directory / f"fresh_{name}"
        fresh_p.write_text("fresh", encoding="utf-8")
        os.utime(fresh_p, (fresh_mtime, fresh_mtime))
        fresh_files.append(fresh_p)

    removed = await task.coroutine_factory(application=None)

    assert removed == 3
    for p in old_files:
        assert not p.exists()
    for p in fresh_files:
        assert p.exists()


@pytest.mark.asyncio
async def test_cleanup_stale_files_keeps_bot_files_in_data_root(tmp_path, monkeypatch):
    """BOT_DATA_DIR общий: в Docker там же лежат база и JSON других плагинов."""
    monkeypatch.setenv("BOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BOT_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("BOT_PLOTS_DIR", str(tmp_path / "plots"))
    plugin = CodeInterpreterPlugin()
    old_mtime = time.time() - plugin.artifact_ttl_seconds - 3600

    bot_files = [tmp_path / "user_data.db", tmp_path / "mcp_servers.json"]
    own_file = plugin._data_dir() / "upload_session.csv"
    for path in (*bot_files, own_file):
        path.write_text("x", encoding="utf-8")
        os.utime(path, (old_mtime, old_mtime))

    assert await plugin._cleanup_stale_files() == 1
    assert all(path.exists() for path in bot_files)
    assert not own_file.exists()


@pytest.mark.asyncio
async def test_execute_code_moves_generated_png_plots_to_plots_dir(tmp_path):
    plugin = _plugin(tmp_path)
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"

    code = (
        "from pathlib import Path\n"
        f"Path('plots/chart_plot1.png').write_bytes({png_bytes!r})\n"
        "print('plot-written')\n"
    )
    result = await plugin._execute_code(code, session_id="plot1")

    assert result["ok"] is True
    assert result["__captured_print__"] == "plot-written"
    dest = plugin._plots_dir() / "chart_plot1.png"
    assert dest.is_file()
    assert dest.read_bytes() == png_bytes
    assert str(dest) in result["plots"]


@pytest.mark.asyncio
async def test_execute_code_loads_csv_data_path_into_df_in_subprocess(tmp_path):
    pytest.importorskip("pandas")
    plugin = _plugin(tmp_path)
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("x,y\n1,10\n2,20\n3,30\n", encoding="utf-8")

    code = (
        "import json\n"
        "print(json.dumps({'data_path': data_path, 'cols': list(df.columns), 'sum_y': int(df['y'].sum())}))\n"
    )
    result = await plugin._execute_code(code, data_path=str(csv_file), session_id="csv1")

    assert result["ok"] is True
    payload = json.loads(result["__captured_print__"])
    assert payload["data_path"] == str(csv_file)
    assert payload["cols"] == ["x", "y"]
    assert payload["sum_y"] == 60


@pytest.mark.asyncio
async def test_execute_code_autosaves_figure_drawn_without_plt_name(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    plugin = _plugin(tmp_path)
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("x,y\n1,10\n2,20\n", encoding="utf-8")

    result = await plugin._execute_code("df.plot()\n", data_path=str(csv_file), session_id="dfplot")

    assert result["ok"] is True
    assert any("auto_fig_1_dfplot" in p for p in result["plots"])


@pytest.mark.asyncio
async def test_run_code_cleans_data_on_unsupported_extension(tmp_path):
    plugin = _plugin(tmp_path)
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")

    result = await plugin.run_code(str(txt_file), "print(1)", "badext")

    assert isinstance(result, dict)
    assert "error" in result
    assert ".txt" in result["error"]
    assert not list(plugin._data_dir().glob("*_badext*"))


# ---- T5/T6: bubblewrap и условный импорт библиотек ----

def _bwrap_works() -> bool:
    try:
        proc = subprocess.run(
            ["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr",
             "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--symlink", "usr/bin", "/bin", "/usr/bin/true"],
            capture_output=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


requires_bwrap = pytest.mark.skipif(not _bwrap_works(), reason="bwrap недоступен")


@pytest.fixture(autouse=True)
def _reset_sandbox_state(monkeypatch):
    # Кэш пробы bwrap не должен протекать между тестами
    monkeypatch.setattr(
        codeinterpreter, "_SANDBOX_STATE",
        {"checked": False, "bwrap": None, "warned": False},
    )


def _bind_sources(args):
    return [args[i + 1] for i, a in enumerate(args) if a in ("--ro-bind", "--bind", "--ro-bind-try")]


def test_sandbox_args_shape_and_no_repo_root(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    alias = tmp_path / "bin"
    alias.mkdir()

    args = codeinterpreter._sandbox_args(run_dir, str(data), str(alias))

    assert "--unshare-all" in args and "--die-with-parent" in args and "--new-session" in args
    assert ["--bind", str(run_dir), str(run_dir)] == args[args.index("--bind"):args.index("--bind") + 3]
    assert ["--ro-bind", str(data), str(data)] in [args[k:k + 3] for k in range(len(args) - 2)]
    repo_root = Path(codeinterpreter.__file__).resolve().parents[2]
    for src in _bind_sources(args):
        src_path = Path(src)
        assert not (repo_root == src_path or repo_root.is_relative_to(src_path)), src
    assert args.index("--tmpfs") < args.index("--bind")


def test_interpreter_binds_cover_symlinked_venv_and_skip_repo_ancestors(tmp_path, monkeypatch):
    repo_root = Path(codeinterpreter.__file__).resolve().parents[2]
    real_venv = tmp_path / "real_venv"
    (real_venv / "bin").mkdir(parents=True)
    (real_venv / "lib").mkdir()
    link = tmp_path / "link_venv"
    link.symlink_to(real_venv)
    monkeypatch.setattr(codeinterpreter.sys, "prefix", str(link))
    monkeypatch.setattr(codeinterpreter.sys, "exec_prefix", str(link))
    args = codeinterpreter._interpreter_bind_args()
    sources = _bind_sources(args)
    assert str(link) in sources and str(real_venv) in sources

    # prefix, содержащий репозиторий: целиком не биндится, только подкаталоги
    monkeypatch.setattr(codeinterpreter.sys, "prefix", str(repo_root.parent))
    monkeypatch.setattr(codeinterpreter.sys, "exec_prefix", str(repo_root.parent))
    args = codeinterpreter._interpreter_bind_args()
    for src in _bind_sources(args or []):
        assert not (repo_root == Path(src) or repo_root.is_relative_to(src)), src


@pytest.mark.asyncio
async def test_find_sandbox_without_bwrap_warns_once_and_falls_back(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(codeinterpreter.shutil, "which", lambda _name: None)
    with caplog.at_level(logging.WARNING, logger=codeinterpreter.logger.name):
        assert await codeinterpreter._find_sandbox() is None
        assert await codeinterpreter._find_sandbox() is None
    assert len([r for r in caplog.records if "БЕЗ изоляции" in r.getMessage()]) == 1

    result = await _plugin(tmp_path)._execute_code("print(1)\n")
    assert result["ok"] is True
    assert result["__captured_print__"].strip() == "1"


@pytest.mark.asyncio
async def test_find_sandbox_broken_probe_falls_back(monkeypatch, caplog):
    monkeypatch.setattr(codeinterpreter.shutil, "which", lambda _name: "/bin/false")
    with caplog.at_level(logging.WARNING, logger=codeinterpreter.logger.name):
        assert await codeinterpreter._find_sandbox() is None
        assert await codeinterpreter._find_sandbox() is None
    assert len([r for r in caplog.records if "БЕЗ изоляции" in r.getMessage()]) == 1


async def _run_json(plugin, code, **kwargs):
    result = await plugin._execute_code(code, **kwargs)
    assert result is not None and result["ok"] is True, result
    return json.loads(result["__captured_print__"]), result


@requires_bwrap
@pytest.mark.asyncio
async def test_sandbox_hides_host_files_and_limits_writes(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    agents = Path(codeinterpreter.__file__).resolve().parents[2] / "AGENTS.md"
    code = (
        "import json, os\n"
        "def can_write(p):\n"
        "    try:\n"
        "        open(p, 'w').close(); return True\n"
        "    except OSError:\n"
        "        return False\n"
        "print(json.dumps({\n"
        f"  'secret': os.path.exists({str(secret)!r}),\n"
        f"  'agents': os.path.exists({str(agents)!r}),\n"
        "  'usr': can_write('/usr/x'),\n"
        "  'srv': can_write('/srv/x'),\n"
        "  'root_has_srv': 'srv' in os.listdir('/'),\n"
        "  'plots': can_write('plots/x.txt'),\n"
        "  'cwd': can_write('cwd_file.txt'),\n"
        "}))\n"
    )
    out, _ = await _run_json(_plugin(tmp_path), code)
    # Если .venv лежит под /srv, bwrap создаёт внутри песочницы свой /srv (tmpfs) как точку монтирования
    venv_in_srv = sys.prefix.startswith("/srv/")
    assert out == {
        "secret": False, "agents": False, "usr": False, "srv": venv_in_srv,
        "root_has_srv": venv_in_srv, "plots": True, "cwd": True,
    }
    assert not os.path.exists("/srv/x")


@requires_bwrap
@pytest.mark.asyncio
async def test_sandbox_has_no_network_interfaces(tmp_path):
    out, _ = await _run_json(
        _plugin(tmp_path),
        "import json, socket\nprint(json.dumps(socket.if_nameindex()))\n",
    )
    assert out == [[1, "lo"]]


@requires_bwrap
@pytest.mark.asyncio
async def test_sandbox_data_path_is_readonly_and_siblings_hidden(tmp_path):
    pytest.importorskip("pandas")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv = data_dir / "metrics.csv"
    csv.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    sibling = data_dir / "other.csv"
    sibling.write_text("x\n1\n", encoding="utf-8")
    code = (
        "import json, os\n"
        "try:\n"
        "    open(data_path, 'a').close(); writable = True\n"
        "except OSError:\n"
        "    writable = False\n"
        f"print(json.dumps({{'rows': len(df), 'writable': writable, 'sibling': os.path.exists({str(sibling)!r})}}))\n"
    )
    out, _ = await _run_json(_plugin(tmp_path), code, data_path=str(csv))
    assert out == {"rows": 2, "writable": False, "sibling": False}


_IMPORTS_PROBE = (
    "import sys\n"
    # имя matplotlib склеено, иначе сам код-проба сработал бы как ссылка на библиотеку
    "print(sorted(m for m in ('numpy','pandas','mat'+'plotlib','plotly') if m in sys.modules))\n"
)


@pytest.mark.asyncio
async def test_runner_does_not_import_heavy_libs_without_references(tmp_path):
    result = await _plugin(tmp_path)._execute_code(_IMPORTS_PROBE)
    assert result["ok"] is True
    assert result["__captured_print__"].strip() == "[]"


@pytest.mark.asyncio
async def test_runner_imports_numpy_only_when_referenced(tmp_path):
    pytest.importorskip("numpy")
    result = await _plugin(tmp_path)._execute_code("np.zeros(1)\n" + _IMPORTS_PROBE)
    assert result["ok"] is True
    printed = result["__captured_print__"].strip()
    assert "'numpy'" in printed and "'pandas'" not in printed


@pytest.mark.asyncio
async def test_runner_imports_pandas_for_data_path(tmp_path):
    pytest.importorskip("pandas")
    csv = tmp_path / "metrics.csv"
    csv.write_text("a\n1\n", encoding="utf-8")
    result = await _plugin(tmp_path)._execute_code(_IMPORTS_PROBE, data_path=str(csv))
    assert result["ok"] is True
    assert "'pandas'" in result["__captured_print__"]


@pytest.mark.asyncio
async def test_runner_autosaves_plt_figures(tmp_path):
    pytest.importorskip("matplotlib")
    plugin = _plugin(tmp_path)
    plugin.timeout_seconds = 120
    result = await plugin._execute_code("plt.plot([1, 2])\n" + _IMPORTS_PROBE)
    assert result["ok"] is True
    assert "'matplotlib'" in result["__captured_print__"]
    assert result["plots"]


def test_get_spec_description_matches_sandbox_state(monkeypatch):
    plugin = object.__new__(CodeInterpreterPlugin)
    monkeypatch.setattr(
        codeinterpreter, "_SANDBOX_STATE",
        {"checked": True, "bwrap": "/usr/bin/bwrap", "warned": False},
    )
    assert "bubblewrap" in plugin.get_spec()[0]["description"]
    monkeypatch.setattr(
        codeinterpreter, "_SANDBOX_STATE",
        {"checked": True, "bwrap": None, "warned": False},
    )
    description = plugin.get_spec()[0]["description"]
    assert "no OS-level isolation" in description
    assert "bubblewrap" not in description


def test_get_spec_does_not_promise_isolation_when_probe_fails(monkeypatch):
    # bwrap есть в PATH, но проба падает: описание не должно обещать изоляцию
    plugin = object.__new__(CodeInterpreterPlugin)
    monkeypatch.setattr(codeinterpreter.shutil, "which", lambda _name: "/bin/false")
    assert codeinterpreter._probe_sandbox_sync() is None
    assert codeinterpreter._SANDBOX_STATE["checked"] is True
    description = plugin.get_spec()[0]["description"]
    assert "bubblewrap" not in description
    assert "no OS-level isolation" in description


@pytest.mark.asyncio
async def test_find_sandbox_probe_timeout_is_not_cached(monkeypatch, caplog):
    calls = []

    class _Proc:
        pid = 0
        returncode = 0
        killed = False

        async def communicate(self):
            await asyncio.sleep(10)

        def kill(self):
            self.killed = True

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        return _Proc()

    monkeypatch.setattr(codeinterpreter.shutil, "which", lambda _name: "/usr/bin/bwrap")
    monkeypatch.setattr(codeinterpreter, "_sandbox_base_args", lambda: ["--unshare-all"])
    monkeypatch.setattr(codeinterpreter, "_SANDBOX_PROBE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(codeinterpreter.asyncio, "create_subprocess_exec", fake_exec)
    with caplog.at_level(logging.WARNING, logger=codeinterpreter.logger.name):
        assert await codeinterpreter._find_sandbox() is None
        assert codeinterpreter._SANDBOX_STATE["checked"] is False
        # До истечения паузы проба не повторяется
        assert await codeinterpreter._find_sandbox() is None
        assert len(calls) == 1
        codeinterpreter._SANDBOX_STATE["retry_after"] = 0.0
        assert await codeinterpreter._find_sandbox() is None
    assert len(calls) == 2
    assert len([r for r in caplog.records if "БЕЗ изоляции" in r.getMessage()]) == 1


def test_sync_probe_runs_once_even_after_timeout(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        raise codeinterpreter.subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(codeinterpreter.shutil, "which", lambda _name: "/usr/bin/bwrap")
    monkeypatch.setattr(codeinterpreter, "_sandbox_base_args", lambda: ["--unshare-all"])
    monkeypatch.setattr(codeinterpreter.subprocess, "run", fake_run)

    assert codeinterpreter._probe_sandbox_sync() is None
    assert codeinterpreter._probe_sandbox_sync() is None
    assert calls == [codeinterpreter._SANDBOX_SYNC_PROBE_TIMEOUT_SECONDS]
    assert codeinterpreter._SANDBOX_STATE["checked"] is False


@pytest.mark.asyncio
async def test_generate_code_prompt_uses_sandbox_relative_plots_dir(tmp_path):
    # Каталог хоста недоступен внутри bwrap: промпт должен вести в plots/ рабочего каталога
    plugin = _plugin(tmp_path)
    seen = {}

    async def fake_chat_completion(**kwargs):
        seen["prompt"] = kwargs["messages"][1]["content"]
        message = types.SimpleNamespace(content="print(1)")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    plugin.openai = types.SimpleNamespace(config={"model": "m"}, chat_completion=fake_chat_completion)

    assert await plugin.generate_code("нарисуй график", "sid") == "print(1)"
    assert "'plots/'" in seen["prompt"]
    assert str(plugin.plots_dir) not in seen["prompt"]
