from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import shlex
import signal
import time
from pathlib import Path
from typing import Any, Dict, List

from .. import command_policy
from ..env_utils import build_safe_subprocess_env
from ..path_policy import check_command_paths
from ..runtime_paths import REPO_ROOT, runtime_path
from .plugin import Plugin

logger = logging.getLogger(__name__)

POST_KILL_DRAIN_TIMEOUT_SECONDS = 3.0
EXIT_POLL_SECONDS = 1.0
DEFAULT_CWD = "/tmp"
BOUNDED_OUTPUT_HINT = (
    "Output was truncated. Re-run with a bounded command that selects only the needed data "
    "(for example filters, head/tail, max-depth searches, or exact known artifact paths)."
)
# Состав requirements-terminal.txt для описания инструмента
TERMINAL_VENV_LIBRARIES = (
    "pandas, numpy, openpyxl, XlsxWriter, xlrd, tabulate, python-docx, python-pptx, defusedxml, "
    "pypdf, pdfplumber, reportlab, pdf2image, Pillow, matplotlib, beautifulsoup4, lxml, html2text, requests"
)


def _output_byte_limit() -> int:
    try:
        return max(1024, int(os.getenv("TERMINAL_OUTPUT_BYTE_LIMIT", str(100 * 1024))))
    except (TypeError, ValueError):
        return 100 * 1024


OUTPUT_BYTE_LIMIT = _output_byte_limit()

_COMMAND_POLICY = command_policy.load_policy_from_env()

_RAW_APPROVAL_MODE = os.getenv("TERMINAL_APPROVAL_MODE", "block").strip().lower()
if _RAW_APPROVAL_MODE not in ("block", "allow"):
    logger.warning(
        "Invalid TERMINAL_APPROVAL_MODE=%r; falling back to 'block'", _RAW_APPROVAL_MODE
    )
    _APPROVAL_MODE = "block"
else:
    _APPROVAL_MODE = _RAW_APPROVAL_MODE

INSTALL_COMMAND_RE = re.compile(
    r"(?:^|[;&(]\s*)(?:sudo\s+)?"
    r"(?:"
    r"(?:\S*/)?pip(?:\d+(?:\.\d+)?)?\s+install\b|"
    r"(?:\S*/)?python(?:\d+(?:\.\d+)?)?\s+-m\s+pip\s+install\b|"
    r"uv\s+pip\s+install\b|"
    r"(?:\S*/)?npm\s+(?:install|i|ci)\b|"
    r"(?:\S*/)?apt(?:-get)?\s+(?:install|upgrade|dist-upgrade)\b|"
    r"(?:\S*/)?dnf\s+install\b|"
    r"(?:\S*/)?yum\s+install\b"
    r")"
)
TAIL_COMMAND_RE = re.compile(r"^\s*(?:\S*/)?tail\b")

INSTALL_PIPE_TAIL_ERROR = (
    "Refusing to pipe an install command directly into tail because it hides the installer exit code. "
    "Use: cmd >log 2>&1; rc=$?; tail -30 log; exit $rc"
)


def _terminal_venv() -> tuple[Path | None, str | None]:
    """Окружение Python из TERMINAL_VENV и ошибка; (None, None) - переменная не задана."""
    value = os.getenv("TERMINAL_VENV")
    if not value:
        return None, None
    shown = value
    try:
        venv = runtime_path(value, REPO_ROOT)
    except RuntimeError:  # ~user без домашнего каталога
        pass
    else:
        shown = str(venv)
        # os.path.isfile, а не Path.is_file: тот бросает PermissionError на закрытом каталоге
        if os.path.isfile(venv / "bin" / "python"):
            return venv, None
    return None, (
        f"TERMINAL_VENV={shown}: bin/python is missing or not accessible to the bot user. "
        f"Create it: sh scripts/setup-terminal-venv.sh {shown}"
    )


def _terminal_env(venv: Path | None) -> dict[str, str]:
    if venv is None:
        return build_safe_subprocess_env()
    # VIRTUAL_ENV бота наследовать нельзя: `uv pip install` ушёл бы в его окружение
    return build_safe_subprocess_env({
        "PATH": f"{venv / 'bin'}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "VIRTUAL_ENV": str(venv),
    })


def _kill_process_group(pid: int) -> None:
    """Send SIGKILL to the entire process group of pid."""
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


async def _drain_pipe(stream: asyncio.StreamReader) -> None:
    """Read and discard remaining pipe data until EOF."""
    try:
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                break
    except Exception:
        pass


async def _drain_and_wait_after_kill(process: asyncio.subprocess.Process) -> None:
    """Drain pipes and wait for a killed process with bounded timeouts."""
    drain_coros = []
    if process.stdout is not None:
        drain_coros.append(_drain_pipe(process.stdout))
    if process.stderr is not None:
        drain_coros.append(_drain_pipe(process.stderr))
    if drain_coros:
        try:
            await asyncio.wait_for(
                asyncio.gather(*drain_coros, return_exceptions=True),
                timeout=POST_KILL_DRAIN_TIMEOUT_SECONDS,
            )
        except (asyncio.TimeoutError, Exception):
            pass
    try:
        await asyncio.wait_for(process.wait(), timeout=POST_KILL_DRAIN_TIMEOUT_SECONDS)
    except (asyncio.TimeoutError, Exception):
        pass


async def _read_bounded(
    stream: asyncio.StreamReader,
    limit: int,
    out_chunks: list[bytes] | None = None,
) -> tuple[bytes, bool]:
    """Read up to limit+1 bytes from stream; return (data[:limit], over_limit)."""
    chunks = out_chunks if out_chunks is not None else []
    total = sum(len(c) for c in chunks)
    while total <= limit:
        chunk = await stream.read(4096)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    data = b"".join(chunks)
    if len(data) > limit:
        return data[:limit], True
    return data, False


class TerminalPlugin(Plugin):
    """Run a shell or argv command and return stdout/stderr/return code."""

    plugin_id = "terminal"
    function_prefix = "terminal"
    dangerous_tools = frozenset({"terminal"})

    def __init__(self) -> None:
        self._active_processes: set[asyncio.subprocess.Process] = set()

    async def close_async(self) -> None:
        """Terminate any active subprocesses on shutdown."""
        processes = list(self._active_processes)
        for proc in processes:
            if proc.returncode is None:
                _kill_process_group(proc.pid)
        for proc in processes:
            try:
                await asyncio.wait_for(proc.wait(), timeout=POST_KILL_DRAIN_TIMEOUT_SECONDS)
            except (asyncio.TimeoutError, Exception):
                pass
            self._active_processes.discard(proc)

    def get_source_name(self) -> str:
        return "Terminal"

    def get_spec(self) -> List[Dict]:
        timeout_description = (
            "Optional limit in seconds. Omit it for normal work: the command runs until it finishes, "
            "however long that takes. A command that hits the limit is killed and its unfinished work is lost, "
            "so set it only for commands that never end on their own (for example tail -f or a server check). "
            "Start background processes with their output redirected to a file."
        )
        venv, _ = _terminal_venv()
        libraries = (
            f" Python libraries available: {TERMINAL_VENV_LIBRARIES}; "
            "`pip install` goes into this separate environment."
            if venv else ""
        )
        return [{
            "name": "terminal",
            "description": (
                "Execute a shell command and return stdout, stderr, and the return code. "
                "By default runs via /bin/sh -c (shell=true), so pipes, redirects and chained "
                "commands work as written. "
                "Pass shell=false to bypass the shell and exec a single program directly. "
                "Use for shell workflows: pipes, redirects, file-system operations, invoking "
                "installed CLI tools, running existing scripts. Keep output bounded; prefer "
                "commands that filter, limit, or inspect exact known paths instead of broad listings. "
                f"Only files under {REPO_ROOT} and /tmp are available (system directories: read/run only); "
                ".env files and the bot database are always closed."
                f"{libraries}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Command to run. With shell=true it is passed to /bin/sh -c "
                            "verbatim; with shell=false it is split via shlex and exec'd directly."
                        ),
                    },
                    "shell": {
                        "type": "boolean",
                        "description": "If true, run via /bin/sh -c. Set false to exec directly without a shell.",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Working directory for the command.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": timeout_description,
                    },
                },
                "required": ["command"],
            },
        }]

    async def execute(self, function_name: str, helper: Any, **kwargs: Any) -> Dict:
        if function_name != "terminal":
            return {"error": f"Unknown function: {function_name}"}

        command = kwargs.get("command")
        if not isinstance(command, str) or not command.strip():
            return {"error": "command must be a non-empty string"}

        guard_error = self._guard_command(command)
        if guard_error:
            return {
                "success": False,
                "error": guard_error,
                "guard": "terminal_command_guard",
            }

        shell = bool(kwargs.get("shell", True))
        cwd = kwargs.get("cwd") or DEFAULT_CWD
        raw_timeout = kwargs.get("timeout")
        # Предела по умолчанию нет намеренно: он обрывал бы почти готовую работу
        timeout: float | None = None
        if raw_timeout is not None:
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
                return {"error": "timeout must be a number"}
            timeout = float(raw_timeout)
            if not math.isfinite(timeout) or timeout <= 0:
                return {"error": "timeout must be a positive finite number"}

        cwd_path = Path(cwd).expanduser()
        if not cwd_path.is_dir():
            return {"error": f"cwd does not exist or is not a directory: {cwd}"}

        venv, venv_error = _terminal_venv()
        if venv_error:
            return {"error": venv_error}
        env = _terminal_env(venv)
        # Окружение и его базовый Python могут лежать вне репозитория (Python от uv - в HOME)
        read_roots = (
            (str(venv), str((venv / "bin" / "python").resolve().parent.parent)) if venv else ()
        )

        # Раскрытие шаблонов ходит по диску: в потоке, чтобы не держать цикл событий
        path_error = await asyncio.to_thread(
            check_command_paths,
            command,
            str(cwd_path.resolve()),
            shell=shell,
            extra_read_roots=read_roots,
        )
        if path_error:
            logger.info("Terminal path guard refused: %s", path_error)
            return {
                "success": False,
                "error": path_error,
                "guard": "terminal_path_guard",
            }

        if shell:
            display = command
            try:
                process = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(cwd_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                )
            except Exception as exc:
                return {"error": f"Failed to spawn shell: {exc}"}
        else:
            try:
                argv = shlex.split(command)
            except ValueError as exc:
                return {"error": f"Failed to parse command: {exc}"}
            if not argv:
                return {"error": "command parsed to empty argv"}
            display = " ".join(shlex.quote(a) for a in argv)
            try:
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(cwd_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                )
            except FileNotFoundError as exc:
                return {"error": f"Command not found: {exc}"}
            except Exception as exc:
                return {"error": f"Failed to spawn process: {exc}"}

        logger.info(
            "Terminal exec shell=%s cwd=%s timeout=%s cmd=%s",
            shell,
            cwd_path,
            timeout,
            display,
        )

        stdout_task: asyncio.Task | None = None
        stderr_task: asyncio.Task | None = None
        try:
            self._active_processes.add(process)
        except TypeError:
            pass
        try:
            assert process.stdout is not None
            assert process.stderr is not None
            limit = OUTPUT_BYTE_LIMIT
            stdout_chunks: list[bytes] = []
            stderr_chunks: list[bytes] = []
            stdout_task = asyncio.create_task(_read_bounded(process.stdout, limit, stdout_chunks))
            stderr_task = asyncio.create_task(_read_bounded(process.stderr, limit, stderr_chunks))

            deadline = None if timeout is None else time.monotonic() + timeout
            exited_at: float | None = None
            pending = {stdout_task, stderr_task}
            timed_out = False
            while pending:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    timed_out = True
                    break
                # Команда завершилась, но её фоновый процесс держит вывод открытым:
                # без этой проверки чтение длилось бы, пока он жив.
                if process.returncode is not None:
                    if exited_at is None:
                        exited_at = now
                    elif now - exited_at >= POST_KILL_DRAIN_TIMEOUT_SECONDS:
                        for p in pending:
                            p.cancel()
                        break
                poll = EXIT_POLL_SECONDS if deadline is None else min(EXIT_POLL_SECONDS, deadline - now)
                done, pending = await asyncio.wait(pending, timeout=poll)
                # If any reader hit the limit, kill the process and give the other
                # reader a brief window to finish before cancelling it.
                for t in done:
                    if not t.cancelled() and not t.exception() and t.result()[1]:
                        _kill_process_group(process.pid)
                        if pending:
                            _, still_pending = await asyncio.wait(
                                pending,
                                timeout=min(0.2, POST_KILL_DRAIN_TIMEOUT_SECONDS),
                            )
                            for p in still_pending:
                                p.cancel()
                        pending = set()
                        break

            if timed_out:
                stdout_task.cancel()
                stderr_task.cancel()
                _kill_process_group(process.pid)
                # Settle the cancelled readers so their StreamReader waiters are released
                # before draining; otherwise _drain_pipe's read() would hit a pending waiter.
                await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
                await _drain_and_wait_after_kill(process)
                return {
                    "success": False,
                    "error": f"Command timed out after {timeout}s",
                    "stdout": b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                    "stderr": b"".join(stderr_chunks).decode("utf-8", errors="replace"),
                    "cwd": str(cwd_path),
                    "shell": shell,
                }

            # Settle any cancelled/pending tasks before accessing results
            all_tasks = [t for t in (stdout_task, stderr_task) if not t.done()]
            if all_tasks:
                await asyncio.gather(*all_tasks, return_exceptions=True)

            def _task_result(task: asyncio.Task, fallback_chunks: list[bytes]) -> tuple[bytes, bool]:
                if task.cancelled() or task.exception():
                    data = b"".join(fallback_chunks)
                    if len(data) > limit:
                        return data[:limit], True
                    return data, False
                return task.result()

            stdout_bytes, stdout_over = _task_result(stdout_task, stdout_chunks)
            stderr_bytes, stderr_over = _task_result(stderr_task, stderr_chunks)

            if stdout_over or stderr_over:
                _kill_process_group(process.pid)
                await _drain_and_wait_after_kill(process)
            elif process.returncode is None:
                wait_remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    await asyncio.wait_for(process.wait(), timeout=wait_remaining)
                except asyncio.TimeoutError:
                    _kill_process_group(process.pid)
                    await _drain_and_wait_after_kill(process)
                    return {
                        "success": False,
                        "error": f"Command timed out after {timeout}s",
                        "stdout": stdout_bytes.decode("utf-8", errors="replace"),
                        "stderr": stderr_bytes.decode("utf-8", errors="replace"),
                        "cwd": str(cwd_path),
                        "shell": shell,
                    }
        except asyncio.CancelledError:
            for task in (stdout_task, stderr_task):
                if task is not None and not task.done():
                    task.cancel()
            _kill_process_group(process.pid)
            raise
        finally:
            try:
                self._active_processes.discard(process)
            except TypeError:
                pass
            if getattr(process, "returncode", None) is not None:
                transport = getattr(process, "_transport", None)
                if transport is not None and hasattr(transport, "close"):
                    transport.close()

        stdout_truncated = stdout_over
        stderr_truncated = stderr_over

        if stdout_truncated:
            stdout = stdout_bytes.decode("utf-8", errors="replace") + "\n... [truncated]"
        else:
            stdout = stdout_bytes.decode("utf-8", errors="replace")

        if stderr_truncated:
            stderr = stderr_bytes.decode("utf-8", errors="replace") + "\n... [truncated]"
        else:
            stderr = stderr_bytes.decode("utf-8", errors="replace")

        logger.info(
            "Terminal finished returncode=%s stdout_bytes=%s stderr_bytes=%s",
            process.returncode,
            len(stdout_bytes),
            len(stderr_bytes),
        )

        result = {
            "success": process.returncode == 0,
            "returncode": process.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "cwd": str(cwd_path),
            "shell": shell,
        }
        if stdout_truncated or stderr_truncated:
            result.update({
                "output_truncated": True,
                "output_limit_bytes": limit,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
                "stdout_bytes": len(stdout_bytes),
                "stderr_bytes": len(stderr_bytes),
                "output_hint": BOUNDED_OUTPUT_HINT,
            })
        return result

    @staticmethod
    def _guard_command(command: str) -> str | None:
        pipe_segments = TerminalPlugin._split_unquoted_pipes(command)
        for index, segment in enumerate(pipe_segments[:-1]):
            if not INSTALL_COMMAND_RE.search(segment):
                continue
            if any(TAIL_COMMAND_RE.search(next_segment) for next_segment in pipe_segments[index + 1:]):
                return INSTALL_PIPE_TAIL_ERROR

        decision = command_policy.evaluate_command(command, _COMMAND_POLICY)
        if decision.decision == "deny":
            return decision.reason
        if decision.decision == "require_approval" and _APPROVAL_MODE == "block":
            reason_suffix = f" ({decision.reason})" if decision.reason else ""
            return (
                f"Command requires human approval before running{reason_suffix}. "
                "Approval workflow is not implemented, so the command is blocked."
            )
        return None

    @staticmethod
    def _split_unquoted_pipes(command: str) -> list[str]:
        parts: list[str] = []
        current: list[str] = []
        quote: str | None = None
        escaped = False

        for char in command:
            if escaped:
                current.append(char)
                escaped = False
                continue
            if char == "\\":
                current.append(char)
                escaped = True
                continue
            if quote:
                current.append(char)
                if char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                current.append(char)
                quote = char
                continue
            if char == "|":
                parts.append("".join(current))
                current = []
                continue
            current.append(char)

        parts.append("".join(current))
        return parts
