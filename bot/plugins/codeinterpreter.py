import ast
import asyncio
import base64
from functools import wraps
import html
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import uuid

import httpx

from .background import BackgroundTask
from .plugin import Plugin
from .. import net_safety
from ..env_utils import build_safe_subprocess_env
from ..runtime_paths import (
    ensure_runtime_dir,
    runtime_data_dir,
    runtime_output_dir,
    runtime_plots_dir,
)
from ..session_files import resolve_effective_session_id, resolve_session_file_path

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_MAX_DOWNLOAD_BYTES = 50_000_000
DEFAULT_SUBPROCESS_OUTPUT_BYTES = 64 * 1024
DEFAULT_MAX_RESULT_CHARS = 16_000
DEFAULT_ARTIFACT_TTL_SECONDS = 86400
DEFAULT_PYTHON_ALIAS_DIR = "/tmp/chatgpt_telegram_bot_codeinterpreter_bin"
SUBPROCESS_CLEANUP_TIMEOUT_SECONDS = 3.0
SUPPORTED_DATA_EXTENSIONS = frozenset({".csv", ".xlsx", ".json", ".parquet", ".pkl"})


class SecurityError(Exception):
    """Исключение для потенциально опасного кода"""
    pass


def _configured_chat_model(openai_helper):
    return (getattr(openai_helper, "config", {}) or {}).get("model")


def _kill_process_group(pid: Optional[int]) -> None:
    """Убивает всю группу процессов подпроцесса (start_new_session=True)."""
    if not pid:
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# Кэш пробы bwrap на процесс; "warned" гарантирует ровно один WARNING об отсутствии изоляции
_SANDBOX_STATE: Dict[str, Any] = {"checked": False, "bwrap": None, "warned": False, "unsafe_logged": False}
_SANDBOX_PROBE_TIMEOUT_SECONDS = 10.0
# Синхронная проба блокирует поток, поэтому короче и не чаще раза на процесс
_SANDBOX_SYNC_PROBE_TIMEOUT_SECONDS = 3.0
# После временного сбоя пробы (таймаут/OSError) не повторяем её раньше этого срока
_SANDBOX_PROBE_RETRY_SECONDS = 300.0
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Подкаталоги venv/prefix, которые биндятся вместо всего prefix, если тот содержит корень репозитория
_INTERPRETER_SUBDIRS = ("bin", "lib", "lib64", "pyvenv.cfg")


def _warn_no_sandbox(reason: str) -> None:
    if _SANDBOX_STATE["warned"]:
        return
    _SANDBOX_STATE["warned"] = True
    logger.warning(
        "Код deep_analysis выполняется БЕЗ изоляции файловой системы и сети: %s", reason
    )


def _contains_repo_root(path: str) -> bool:
    """True, если каталог совпадает с корнем репозитория бота или является его предком."""
    try:
        return _REPO_ROOT == Path(path) or _REPO_ROOT.is_relative_to(path)
    except ValueError:
        return False


def _interpreter_bind_args() -> Optional[List[str]]:
    """ro-bind каталогов интерпретатора (и путь, и realpath: .venv может быть симлинком).

    Каталог, содержащий корень репозитория, целиком не биндится: берутся только
    подкаталоги venv. Если безопасно привязать нечего — None (песочница невозможна).
    """
    args: List[str] = []
    bound = {"/usr"}

    def _covered(path: str) -> bool:
        return path in bound or any(path.startswith(b + "/") for b in bound)

    def _bind(path: str) -> bool:
        if path == "/" or _covered(path) or not os.path.exists(path):
            return False
        bound.add(path)
        args.extend(["--ro-bind", path, path])
        return True

    unsafe = False
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        for cand in dict.fromkeys((prefix, os.path.realpath(prefix))):
            if cand == "/" or _contains_repo_root(cand) or _contains_repo_root(os.path.realpath(cand)):
                unsafe = True
                for sub in _INTERPRETER_SUBDIRS:
                    sub_path = os.path.join(cand, sub)
                    if os.path.exists(sub_path) and not _contains_repo_root(os.path.realpath(sub_path)):
                        _bind(sub_path)
                        _bind(os.path.realpath(sub_path))
            else:
                _bind(cand)
    if unsafe and not _SANDBOX_STATE.get("unsafe_logged"):
        _SANDBOX_STATE["unsafe_logged"] = True
        logger.warning(
            "Каталог интерпретатора содержит корень репозитория бота: биндятся только %s",
            ", ".join(_INTERPRETER_SUBDIRS),
        )
    return args if args or os.path.realpath(sys.executable).startswith("/usr/") else None


def _sandbox_base_args() -> Optional[List[str]]:
    """Общая часть команды bwrap: системные каталоги и интерпретатор, без run_dir/data_path."""
    interpreter_args = _interpreter_bind_args()
    if interpreter_args is None:
        return None
    args = ["--unshare-all", "--die-with-parent", "--new-session"]
    args += ["--ro-bind", "/usr", "/usr"]
    # На usrmerge /bin, /lib* — симлинки на usr/*
    for p in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
        if os.path.islink(p):
            args += ["--symlink", os.readlink(p), p]
        elif os.path.exists(p):
            args += ["--ro-bind", p, p]
    # Не весь /etc: там конфиги и секреты хоста
    for p in (
        "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime",
        "/etc/alternatives", "/etc/fonts", "/etc/mime.types",
    ):
        args += ["--ro-bind-try", p, p]
    # --tmpfs /tmp должен стоять ДО любых bind под /tmp
    args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    return args + interpreter_args


def _sandbox_args(run_dir, data_path: Optional[str], alias_dir: str) -> Optional[List[str]]:
    """Полная часть команды bwrap: только run_dir (rw), alias python и файл data_path (ro)."""
    args = _sandbox_base_args()
    if args is None:
        return None
    args += ["--ro-bind", alias_dir, alias_dir]
    if data_path and os.path.isfile(data_path):
        # Только сам файл, а не весь каталог data/
        args += ["--ro-bind", data_path, data_path]
    args += ["--bind", str(run_dir), str(run_dir), "--chdir", str(run_dir)]
    return args


def _probe_command() -> Optional[List[str]]:
    """Команда пробы bwrap. None — ответ уже однозначен и записан в _SANDBOX_STATE."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        _warn_no_sandbox("bwrap не найден")
        _SANDBOX_STATE.update(checked=True, bwrap=None)
        return None
    base_args = _sandbox_base_args()
    if base_args is None:
        _warn_no_sandbox("не удалось безопасно примонтировать каталоги интерпретатора")
        _SANDBOX_STATE.update(checked=True, bwrap=None)
        return None
    return [bwrap, *base_args, "--", sys.executable, "-I", "-c", "pass"]


def _record_probe(cmd: List[str], returncode: Optional[int], err: bytes, transient: str) -> Optional[str]:
    """Записывает итог пробы. Таймаут/OSError (transient) не кэшируются: следующий вызов повторит пробу."""
    if transient:
        _warn_no_sandbox(transient)
        _SANDBOX_STATE["retry_after"] = time.monotonic() + _SANDBOX_PROBE_RETRY_SECONDS
        return None
    if returncode != 0:
        _warn_no_sandbox(
            f"проба bwrap завершилась с кодом {returncode}: "
            + err.decode("utf-8", "replace").strip()[:500]
        )
        _SANDBOX_STATE.update(checked=True, bwrap=None)
        return None
    _SANDBOX_STATE.update(checked=True, bwrap=cmd[0])
    return cmd[0]


def _probe_sandbox_sync() -> Optional[str]:
    """Синхронная проба bwrap (initialize); результат пишется в тот же _SANDBOX_STATE."""
    if _SANDBOX_STATE.get("checked") or _SANDBOX_STATE.get("sync_probed"):
        return _SANDBOX_STATE.get("bwrap")
    _SANDBOX_STATE["sync_probed"] = True
    cmd = _probe_command()
    if cmd is None:
        return None
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=_SANDBOX_SYNC_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return _record_probe(cmd, None, b"", "проба bwrap не уложилась в таймаут")
    except OSError as exc:
        return _record_probe(cmd, None, b"", f"не удалось запустить bwrap: {exc}")
    return _record_probe(cmd, proc.returncode, proc.stderr or b"", "")


async def _find_sandbox() -> Optional[str]:
    """Возвращает путь к рабочему bwrap или None (с одним WARNING); однозначный результат кэшируется."""
    if _SANDBOX_STATE.get("checked"):
        return _SANDBOX_STATE.get("bwrap")
    if time.monotonic() < _SANDBOX_STATE.get("retry_after", 0.0):
        return None
    cmd = _probe_command()
    if cmd is None:
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, err = await asyncio.wait_for(
                proc.communicate(), timeout=_SANDBOX_PROBE_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            # Процесс пробы не лидер группы, поэтому убиваем только его
            proc.kill()
            await proc.wait()
            return _record_probe(cmd, None, b"", "проба bwrap не уложилась в таймаут")
    except OSError as exc:
        return _record_probe(cmd, None, b"", f"не удалось запустить bwrap: {exc}")
    return _record_probe(cmd, proc.returncode, err or b"", "")


def _sandbox_expected() -> bool:
    """Для get_spec: изоляцию обещаем только после успешной пробы."""
    return _SANDBOX_STATE.get("bwrap") is not None


async def _read_bounded(
    stream: Optional[asyncio.StreamReader],
    limit: int,
) -> Tuple[bytes, bool]:
    """Читает поток до `limit` байт, а остальное сливает без накопления в памяти."""
    if stream is None:
        return b"", False
    chunks: List[bytes] = []
    collected = 0
    truncated = False
    chunk_size = 8192
    while True:
        data = await stream.read(chunk_size)
        if not data:
            break
        if collected < limit:
            remaining = limit - collected
            if len(data) <= remaining:
                chunks.append(data)
                collected += len(data)
            else:
                chunks.append(data[:remaining])
                collected = limit
                truncated = True
        else:
            truncated = True
    return b"".join(chunks), truncated


async def _drain_pipe(
    stream: Optional[asyncio.StreamReader],
    timeout: float = SUBPROCESS_CLEANUP_TIMEOUT_SECONDS,
) -> None:
    """Сливает остаток pipe после завершения/убийства подпроцесса с ограничением по времени."""
    if stream is None:
        return

    async def _consume() -> None:
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                break

    try:
        await asyncio.wait_for(_consume(), timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError, OSError):
        pass


_RUNNER_SCRIPT = r'''
import importlib.util
import json
import logging
import os
import re
import sys
import traceback


def _uses(code, *names):
    # Регулярка намеренно с запасом: лишний импорт стоит секунд, а пропущенный ломает код
    return any(re.search(r"\b" + n + r"\b", code) for n in names)


def _write_manifest(path, payload):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def _load_dataframe(pd_mod, data_path):
    ext = os.path.splitext(data_path)[1].lower()
    loaders = {
        ".csv": pd_mod.read_csv,
        ".xlsx": pd_mod.read_excel,
        ".json": pd_mod.read_json,
        ".parquet": pd_mod.read_parquet,
        ".pkl": pd_mod.read_pickle,
    }
    loader = loaders.get(ext)
    if loader is None:
        raise ValueError(f"Неподдерживаемый формат файла данных: {ext}")
    return loader(data_path)


def main():
    config_path = sys.argv[1]
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    code_path = cfg["code_path"]
    manifest_path = cfg["manifest_path"]
    plots_dir = cfg["plots_dir"]
    data_path = cfg.get("data_path")
    session_id = cfg.get("session_id") or "run"

    os.makedirs(plots_dir, exist_ok=True)

    with open(code_path, "r", encoding="utf-8") as fh:
        code = fh.read()

    np = None
    pd = None
    matplotlib = None
    plt = None
    px = None

    # Тяжёлые библиотеки грузим только если код на них ссылается (или нужен df из data_path)
    if _uses(code, "np"):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            pass

    if data_path or _uses(code, "pd"):
        try:
            import pandas as pd  # type: ignore
        except ImportError:
            pass

    if _uses(code, "plt", "matplotlib"):
        try:
            import matplotlib  # type: ignore
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # type: ignore
        except ImportError:
            pass

    if _uses(code, "px"):
        try:
            import plotly.express as px  # type: ignore
        except ImportError:
            pass

    exec_globals = {
        "__name__": "__main__",
        "__file__": code_path,
        "logging": logging,
        "os": os,
        "sys": sys,
        "__captured_values__": {},
    }
    if np is not None:
        exec_globals["np"] = np
    if pd is not None:
        exec_globals["pd"] = pd
    if matplotlib is not None:
        exec_globals["matplotlib"] = matplotlib
    if plt is not None:
        exec_globals["plt"] = plt
    if px is not None:
        exec_globals["px"] = px

    try:
        if data_path:
            exec_globals["data_path"] = data_path
            if pd is not None:
                exec_globals["df"] = _load_dataframe(pd, data_path)

        compiled = compile(code, "<codeinterpreter>", "exec")
        exec(compiled, exec_globals, exec_globals)
    except ModuleNotFoundError as exc:
        sys.stdout.flush()
        mod_name = getattr(exc, "name", None) or str(exc)
        _write_manifest(
            manifest_path,
            {
                "ok": False,
                "error": (
                    f"Модуль '{mod_name}' не установлен. "
                    "Автоматическая установка пакетов отключена."
                ),
                "traceback": traceback.format_exc(),
            },
        )
        sys.exit(1)
    except SystemExit as exc:
        sys.stdout.flush()
        exit_code = exc.code if exc.code is not None else 0
        _write_manifest(
            manifest_path,
            {
                "ok": False,
                "error": f"Выполняемый код вызвал sys.exit({exit_code})",
            },
        )
        sys.exit(1)
    except Exception as exc:
        sys.stdout.flush()
        _write_manifest(
            manifest_path,
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        sys.exit(1)

    sys.stdout.flush()

    saved_plots = []
    # pyplot мог подгрузить и сам код (df.plot(), seaborn, pylab) — берём его из sys.modules
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        try:
            for idx, fig_num in enumerate(list(plt.get_fignums()), 1):
                fig = plt.figure(fig_num)
                fname = f"auto_fig_{idx}_{session_id}.png"
                fig.savefig(os.path.join(plots_dir, fname), bbox_inches="tight")
                saved_plots.append(fname)
        finally:
            plt.close("all")

    if "plotly" in sys.modules and importlib.util.find_spec("kaleido") is not None:
        try:
            import plotly.graph_objects as go  # type: ignore

            seen_ids = set()
            plotly_idx = 0
            for val in exec_globals.values():
                if isinstance(val, go.Figure) and id(val) not in seen_ids:
                    seen_ids.add(id(val))
                    plotly_idx += 1
                    fname = f"auto_plotly_{plotly_idx}_{session_id}.png"
                    val.write_image(os.path.join(plots_dir, fname))
                    saved_plots.append(fname)
        except Exception:
            pass

    result_value = None
    if "result" in exec_globals and exec_globals["result"] is not None:
        try:
            result_value = repr(exec_globals["result"])[:4000]
        except Exception:
            result_value = None

    _write_manifest(
        manifest_path,
        {
            "ok": True,
            "plots": saved_plots,
            "result_value": result_value,
        },
    )


if __name__ == "__main__":
    main()
'''


def async_handle_exceptions(func):
    """Асинхронный декоратор для обработки исключений с детальным логированием"""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            logger.exception("Ошибка в %s: %s", func.__name__, str(e))
            return {'error': str(e)}
    return wrapper


def handle_exceptions(func):
    """Декоратор для обработки исключений с детальным логированием"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.exception("Ошибка в %s: %s", func.__name__, str(e))
            return None
    return wrapper


class CodeInterpreterPlugin(Plugin):
    returns_untrusted_content = True
    dangerous_tools = frozenset({"deep_analysis"})
    timeout_seconds = DEFAULT_TIMEOUT_SECONDS
    max_download_bytes = DEFAULT_MAX_DOWNLOAD_BYTES
    subprocess_output_bytes = DEFAULT_SUBPROCESS_OUTPUT_BYTES
    max_result_chars = DEFAULT_MAX_RESULT_CHARS
    artifact_ttl_seconds = DEFAULT_ARTIFACT_TTL_SECONDS
    python_alias_dir = DEFAULT_PYTHON_ALIAS_DIR

    def __init__(self):
        """
        Инициализация интерпретатора кода
        """
        super().__init__()
        self.data: Any = None
        self.timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        self.max_download_bytes = int(
            os.getenv("CODEINTERPRETER_MAX_DOWNLOAD_BYTES", DEFAULT_MAX_DOWNLOAD_BYTES)
        )
        self.subprocess_output_bytes = int(
            os.getenv("CODEINTERPRETER_SUBPROCESS_OUTPUT_BYTES", DEFAULT_SUBPROCESS_OUTPUT_BYTES)
        )
        self.max_result_chars = int(
            os.getenv("CODEINTERPRETER_MAX_RESULT_CHARS", DEFAULT_MAX_RESULT_CHARS)
        )
        self.artifact_ttl_seconds = int(
            os.getenv("CODEINTERPRETER_ARTIFACT_TTL_SECONDS", DEFAULT_ARTIFACT_TTL_SECONDS)
        )
        self.python_alias_dir = DEFAULT_PYTHON_ALIAS_DIR
        # Своя подпапка: очистка удаляет старые файлы, а в корне лежат база и JSON бота
        self.data_dir = runtime_data_dir() / "codeinterpreter"
        self.output_dir = runtime_output_dir()
        self.plots_dir = runtime_plots_dir()

    def initialize(self, openai=None, bot=None, storage_root: str | None = None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        # Проба до первого get_spec: описание инструмента строится по её результату
        _probe_sandbox_sync()

    def get_source_name(self) -> str:
        return "Code Interpreter"

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="cleanup_artifacts",
                interval_seconds=3600.0,
                coroutine_factory=self._cleanup_stale_files,
            )
        ]

    async def _cleanup_stale_files(self, application=None) -> int:
        """Удаляет устаревшие артефакты старше artifact_ttl_seconds."""
        ttl = getattr(self, "artifact_ttl_seconds", DEFAULT_ARTIFACT_TTL_SECONDS)
        cutoff = time.time() - ttl
        removed = 0
        for directory in (self._data_dir(), self._plots_dir(), self._output_dir()):
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                if not entry.is_file():
                    continue
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink()
                        removed += 1
                except OSError as e:
                    logger.warning("Не удалось удалить устаревший файл %s: %s", entry, e)
        if removed:
            logger.info("Очищено устаревших артефактов CodeInterpreter: %d", removed)
        return removed

    def _data_dir(self) -> Path:
        return ensure_runtime_dir(Path(self.data_dir))

    def _output_dir(self) -> Path:
        return ensure_runtime_dir(Path(getattr(self, "output_dir", runtime_output_dir())))

    def _plots_dir(self) -> Path:
        return ensure_runtime_dir(Path(getattr(self, "plots_dir", runtime_plots_dir())))

    def _interactive_html_path(self, session_id: str) -> Path:
        return self._output_dir() / f"interactive_plots_{session_id}.html"

    def _output_max_tokens(self) -> int:
        openai_obj = getattr(self, "openai", None)
        getter = getattr(openai_obj, "get_output_max_tokens", None)
        if callable(getter):
            try:
                value = getter()
                if isinstance(value, int) and value > 0:
                    return value
            except Exception:
                pass
        return 4096

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "deep_analysis",
            "description": (
                "Use for tasks that need executing code or working with data files/plots or complex calculations. "
                "Run Python data analysis in a Jupyter-style environment "
                "(pandas, numpy, matplotlib, plotly, sympy). Use for numeric and symbolic math, "
                "data manipulation, statistics, matplotlib/plotly plots, and ML inference. "
                "Do not use for simple closed-form math or factual lookup. "
                + (
                    "Code runs in a bubblewrap sandbox without network access."
                    if _sandbox_expected()
                    else "Code runs with no OS-level isolation."
                )
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code_prompt": {
                        "type": "string",
                        "description": (
                            "Either a Python code block to execute as-is, or a natural-language "
                            "description of the task that the interpreter will turn into Python."
                        )
                    },
                    "data_path": {
                        "type": "string",
                        "description": "Optional path, URL, or session file ID (e.g. 'F2') to a data file the code should operate on. "
                                       f"Supported formats: {', '.join(sorted(SUPPORTED_DATA_EXTENSIONS))}."
                    }
                },
                "required": ["code_prompt"]
            }
        }]

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        """
        Выполняет функцию плагина
        """
        if function_name == "deep_analysis":
            run_id = str(uuid.uuid4())[:8]
            code_prompt = kwargs.get('code_prompt')
            data_path = kwargs.get('data_path', None)

            if not code_prompt:
                return {
                    "error": "Не указан код или описание задачи для выполнения"
                }

            if data_path:
                chat_id = kwargs.get("chat_id")
                chat_session_id = await resolve_effective_session_id(
                    helper,
                    request_context=kwargs.get("request_context"),
                    kwargs_session_id=kwargs.get("session_id"),
                    chat_id=chat_id,
                )
                try:
                    data_path = await resolve_session_file_path(
                        helper,
                        data_path,
                        session_id=chat_session_id,
                        chat_id=chat_id,
                        storage_root=getattr(self, "storage_root", None),
                    )
                except FileNotFoundError as e:
                    return {"error": str(e)}

            result = await self.run_code(data_path, code_prompt, run_id)

            if isinstance(result, str):
                html_file = str(self._interactive_html_path(run_id))
                max_chars = getattr(self, "max_result_chars", DEFAULT_MAX_RESULT_CHARS)
                truncated_result = result
                if max_chars and len(result) > max_chars:
                    truncated_result = (
                        result[:max_chars]
                        + "\n... [результат усечён, полный отчёт в HTML-файле]"
                    )

                if os.path.exists(html_file):
                    return {
                        "result": truncated_result,
                        "direct_result": {
                            "kind": "file",
                            "format": "path",
                            "value": html_file,
                        }
                    }
                else:
                    self.advanced_visualization(result, run_id)
                    return {
                        "result": truncated_result,
                        "direct_result": {
                            "kind": "file",
                            "format": "path",
                            "value": html_file,
                            "add_value": "🔄 Ошибка выполнения кода, попробуйте повторить запрос"
                        }
                    }
            elif isinstance(result, dict):
                if 'error' in result:
                    return {
                        "error": result['error']
                    }
                else:
                    return result
            else:
                return {
                    "error": "Неожиданный формат результата"
                }
        else:
            return {
                "error": f"Неизвестная функция: {function_name}"
            }

    @async_handle_exceptions
    async def generate_code(self, prompt: str, session_id: Optional[str] = None) -> Optional[str]:
        """
        Генерирует Python-код на основе текста.
        """
        enhanced_prompt = f"""
        Создай Python-код для решения следующей задачи. Код должен быть:
        - Эффективным
        - Хорошо документированным
        - С обработкой ошибок
        - Код должен содержать if __name__ == "__main__": для получения результата
        - В ответе должен быть только код на python, даже без ``` и ничего лишнего! Это важно!
        - Если передан файл на вход, необходимо сгенерировать функцию для получения имен колонок из файла, названия колонок case sensitive.
        - Если в коде используется построение графиков - сохраняй их в относительный каталог 'plots/' (рабочий каталог запуска).
        - Во всех именах файлов обязательно используй суффикс _{session_id}

        Задача:
        {prompt}
        """
        try:
            response = await self.openai.chat_completion(
                model=_configured_chat_model(self.openai),
                messages=[
                    {"role": "system", "content": "Ты - самый опытный Python разработчик, который может написать код для решения любых задач. Ты можешь использовать необходимые библиотеки для решения задач. Все комментарии должны быть на русском языке, это важно! Все графики должны быть в формате png. Все текстовые сообщения должны быть на русском языке, это важно! Включай traceback в код, это важно! Используй logging.error(f'Error message: {str(e)}', exc_info=True) для вывода ошибок в код, это важно!"},
                    {"role": "user", "content": enhanced_prompt}
                ],
                temperature=0.1,
                max_tokens=self._output_max_tokens(),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error("Ошибка OpenAI API: %s", e)
            return None

    @handle_exceptions
    def analyze_code_syntax(self, code):
        """
        Анализирует синтаксис кода.
        """
        try:
            if not isinstance(code, str):
                if code is None:
                    logger.error("Получен пустой код (None)")
                    return {"error": self.t("codeinterpreter_empty_code_none")}
                code = str(code)

            code = code.strip()

            if not code:
                logger.error("Получен пустой код")
                return {"error": self.t("codeinterpreter_empty_code")}

            ast.parse(code)
            return {"status": True}

        except SyntaxError as e:
            logger.error("Синтаксическая ошибка: %s", e)
            return {"error": self.t("codeinterpreter_syntax_error", error=str(e))}
        except ValueError as e:
            logger.error("Ошибка значения при анализе кода: %s", e)
            return {"error": self.t("codeinterpreter_value_error", error=str(e))}
        except TypeError as e:
            logger.error("Ошибка типа при анализе кода: %s", e)
            return {"error": self.t("codeinterpreter_type_error", error=str(e))}
        except Exception as e:
            logger.error("Неожиданная ошибка при анализе кода: %s", e)
            return {"error": self.t("codeinterpreter_unexpected_error", error=str(e))}

    def _looks_like_python_code(self, text: str) -> bool:
        code = self.extract_code_from_response(text or "").strip()
        if not code:
            return False
        code_markers = (
            r"^\s*import\s+",
            r"^\s*from\s+\w+\s+import\s+",
            r"^\s*def\s+",
            r"^\s*class\s+",
            r"^\s*print\(",
            r"^\s*with\s+",
            r"^\s*for\s+",
            r"^\s*if\s+",
            r"^\s*[A-Za-z_]\w*\s*=",
        )
        if "```" not in (text or "") and not any(re.search(marker, code, re.M) for marker in code_markers):
            return False
        analyze_result = self.analyze_code_syntax(code)
        return isinstance(analyze_result, dict) and analyze_result.get("status") is True

    def _ensure_python_alias_dir(self) -> str:
        alias_dir = getattr(self, "python_alias_dir", DEFAULT_PYTHON_ALIAS_DIR)
        os.makedirs(alias_dir, exist_ok=True)
        alias_path = os.path.join(alias_dir, "python")
        if os.path.lexists(alias_path):
            if not os.path.islink(alias_path) or os.readlink(alias_path) != sys.executable:
                os.remove(alias_path)
        if not os.path.exists(alias_path):
            os.symlink(sys.executable, alias_path)
        return alias_dir

    def _build_subprocess_env(self, run_dir: Path) -> Dict[str, str]:
        """Строит изолированное окружение подпроцесса строго по allow-list."""
        tmp_dir = run_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        python_alias_dir = self._ensure_python_alias_dir()
        return build_safe_subprocess_env(
            {
                "PATH": f"{python_alias_dir}{os.pathsep}/usr/local/bin:/usr/bin:/bin",
                "HOME": str(run_dir),
                "TMPDIR": str(tmp_dir),
                "MPLBACKEND": "Agg",
                "PYTHONUNBUFFERED": "1",
            },
            inherit_keys=(),
        )

    @async_handle_exceptions
    async def debug_code(self, code, error_message, add_prompt, session_id):
        """Автоматическая отладка кода с объяснением ошибок."""
        try:
            regex_hint = ""
            if "bad character in group name" in str(error_message):
                regex_hint = (
                    "\nПодсказка: ошибка `bad character in group name` часто возникает в "
                    "replacement-строке `re.sub`. Используй корректные ссылки на группы "
                    "`\\g<1>`, `\\g<2>` или lambda replacement: "
                    "`re.sub(pattern, lambda m: ..., text)`. Не используй формы вроде `\\g<<1>`."
                )
            fixed_code = await self.generate_code(
                f"Исправь в коде ошибки, в ответе должен быть только код на python, даже без ``` и ничего лишнего! Это важно!:\n"
                f"Ошибка: {error_message}{regex_hint}\nКод: {code}\n",
                session_id,
            )
            return fixed_code
        except Exception as e:
            logger.error("Ошибка при отладке: %s", e)
            return None

    @async_handle_exceptions
    async def _execute_code(
        self,
        code: str,
        *,
        data_path: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Выполняет код в изолированном подпроцессе с таймаутом и ограничением вывода.
        """
        if not code:
            logger.error("Передан пустой код")
            return None

        if "rm -r" in code or "os.system" in code:
            raise SecurityError("Обнаружен потенциально опасный код")

        timeout_seconds = getattr(self, "timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        output_limit = getattr(
            self, "subprocess_output_bytes", DEFAULT_SUBPROCESS_OUTPUT_BYTES
        )

        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ci_run_")
        proc = None
        stdout_task: Optional[asyncio.Task] = None
        stderr_task: Optional[asyncio.Task] = None
        try:
            run_dir = Path(tmp_dir_obj.name)
            run_plots_dir = run_dir / "plots"
            run_plots_dir.mkdir(parents=True, exist_ok=True)

            code_path = run_dir / "user_code.py"
            runner_path = run_dir / "_runner.py"
            config_path = run_dir / "config.json"
            manifest_path = run_dir / "manifest.json"

            code_path.write_text(code, encoding="utf-8")
            runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")
            config_payload = {
                "code_path": str(code_path),
                "manifest_path": str(manifest_path),
                "plots_dir": str(run_plots_dir),
                "data_path": data_path,
                "session_id": session_id or "run",
            }
            config_path.write_text(
                json.dumps(config_payload, ensure_ascii=False),
                encoding="utf-8",
            )

            clean_env = self._build_subprocess_env(run_dir)

            cmd = [sys.executable, "-I", "-u", str(runner_path), str(config_path)]
            bwrap = await _find_sandbox()
            if bwrap:
                alias_dir = clean_env["PATH"].split(os.pathsep)[0]
                sandbox_args = _sandbox_args(run_dir, data_path, alias_dir)
                if sandbox_args is not None:
                    cmd = [bwrap, *sandbox_args, "--", *cmd]
                else:
                    _warn_no_sandbox("не удалось собрать аргументы песочницы")
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(run_dir),
                env=clean_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )

            stdout_task = asyncio.create_task(_read_bounded(proc.stdout, output_limit))
            stderr_task = asyncio.create_task(_read_bounded(proc.stderr, output_limit))
            timed_out = False

            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                timed_out = True
                _kill_process_group(proc.pid)
                try:
                    await asyncio.wait_for(
                        proc.wait(), timeout=SUBPROCESS_CLEANUP_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    pass

            async def _collect_stream(
                task: asyncio.Task,
                stream: Optional[asyncio.StreamReader],
            ) -> Tuple[bytes, bool]:
                try:
                    return await asyncio.wait_for(
                        task, timeout=SUBPROCESS_CLEANUP_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    _kill_process_group(proc.pid)
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                    await _drain_pipe(stream, timeout=SUBPROCESS_CLEANUP_TIMEOUT_SECONDS)
                    return b"", True

            stdout_bytes, stdout_truncated = await _collect_stream(
                stdout_task, proc.stdout
            )
            stderr_bytes, stderr_truncated = await _collect_stream(
                stderr_task, proc.stderr
            )

            stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
            if stdout_truncated:
                stdout_text = (
                    f"{stdout_text}\n...[вывод усечён]"
                    if stdout_text
                    else "...[вывод усечён]"
                )
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            if stderr_truncated:
                stderr_text = (
                    f"{stderr_text}\n...[вывод усечён]"
                    if stderr_text
                    else "...[вывод усечён]"
                )

            if timed_out:
                err_msg = f"Время выполнения кода истекло! Лимит: {timeout_seconds} сек."
                logger.error(err_msg)
                return {
                    "ok": False,
                    "returncode": proc.returncode,
                    "error": err_msg,
                    "output": "Превышен лимит времени выполнения",
                    "__captured_print__": stdout_text,
                    "stderr": stderr_text,
                }

            manifest: Dict[str, Any] = {}
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning("Не удалось прочитать manifest.json: %s", e)

            moved_plots: List[str] = []
            if run_plots_dir.is_dir():
                target_plots_dir = self._plots_dir()
                for entry in sorted(run_plots_dir.iterdir()):
                    if entry.is_file() and entry.suffix.lower() == ".png":
                        dest = target_plots_dir / entry.name
                        shutil.move(str(entry), str(dest))
                        moved_plots.append(str(dest))

            if proc.returncode == 0 and manifest.get("ok") is True:
                result_dict: Dict[str, Any] = {
                    "ok": True,
                    "returncode": 0,
                    "__captured_print__": stdout_text,
                    "stderr": stderr_text,
                    "plots": moved_plots,
                }
                if manifest.get("result_value") is not None:
                    result_dict["result_value"] = manifest["result_value"]
                return result_dict

            err_msg = (
                manifest.get("error")
                or stderr_text
                or f"Подпроцесс завершился с кодом {proc.returncode}"
            )
            return {
                "ok": False,
                "returncode": proc.returncode,
                "error": err_msg,
                "output": stdout_text or err_msg,
                "__captured_print__": stdout_text,
                "stderr": stderr_text,
            }
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                _kill_process_group(proc.pid)
            for task in (stdout_task, stderr_task):
                if task is not None and not task.done():
                    task.cancel()
            raise
        finally:
            tmp_dir_obj.cleanup()

    @async_handle_exceptions
    async def execute_code(
        self,
        code,
        *,
        data_path: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        """Выполняет код в изолированном подпроцессе."""
        code = self.extract_code_from_response(code)
        analyze_result = self.analyze_code_syntax(code)
        if isinstance(analyze_result, dict) and analyze_result.get('status') is True:
            result = await self._execute_code(
                code, data_path=data_path, session_id=session_id
            )
            if result is not None:
                return result
            else:
                return {'error': 'Неизвестная ошибка'}
        else:
            return analyze_result

    @handle_exceptions
    def advanced_visualization(self, result, session_id):
        """
        Создаёт HTML страницу из сохраненных графиков.
        """
        output_path = self._interactive_html_path(session_id)
        try:
            plots_dir = self._plots_dir()

            plot_files = []
            if not os.path.exists(plots_dir):
                logger.error("Директория с графиками не найдена")
            else:
                plot_files = [f for f in os.listdir(plots_dir) if f'_{session_id}' in f]

            if not plot_files:
                logger.info("Графики для сессии %s не найдены", session_id)

            html_content = [
                '<!DOCTYPE html>',
                '<html>',
                '<head>',
                '    <meta charset="utf-8">',
                '    <meta name="viewport" content="width=device-width, initial-scale=1">',
                '    <title>Визуализация данных</title>',
                '    <style>',
                '        * {',
                '            box-sizing: border-box;',
                '        }',
                '        html {',
                '            -webkit-text-size-adjust: 100%;',
                '        }',
                '        body {',
                '            margin: 0;',
                '            padding: 16px;',
                '            background-color: #f8f9fa;',
                '            color: #333;',
                '            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, "Open Sans", "Helvetica Neue", sans-serif;',
                '            line-height: 1.5;',
                '            overflow-x: hidden;',
                '        }',
                '        .plot-container {',
                '            box-sizing: border-box;',
                '            width: 100%;',
                '            max-width: 800px;',
                '            margin: 20px auto;',
                '            padding: 20px;',
                '            border: 1px solid #ddd;',
                '            border-radius: 5px;',
                '        }',
                '        img {',
                '            max-width: 100%;',
                '            height: auto;',
                '            display: block;',
                '            margin: 0 auto;',
                '        }',
                '        h2 {',
                '            text-align: center;',
                '            color: #333;',
                '        }',
                '        .result-container {',
                '            box-sizing: border-box;',
                '            width: 100%;',
                '            max-width: 800px;',
                '            margin: 20px auto;',
                '            padding: 20px;',
                '            border: 1px solid #ddd;',
                '            border-radius: 5px;',
                '            background-color: #fff;',
                '        }',
                '        pre {',
                '            max-width: 100%;',
                '            overflow-x: auto;',
                '            white-space: pre-wrap;',
                '            word-break: break-word;',
                '            -webkit-overflow-scrolling: touch;',
                '        }',
                '        @media (max-width: 640px) {',
                '            body {',
                '                padding: 8px;',
                '            }',
                '            .plot-container,',
                '            .result-container {',
                '                margin: 12px auto;',
                '                padding: 14px;',
                '            }',
                '            h2 {',
                '                font-size: 1.1rem;',
                '            }',
                '        }',
                '    </style>',
                '</head>',
                '<body>'
            ]

            for i, plot_file in enumerate(sorted(plot_files), 1):
                plot_path = os.path.join(plots_dir, plot_file)

                with open(plot_path, 'rb') as img_file:
                    img_data = base64.b64encode(img_file.read()).decode('utf-8')

                html_content.extend([
                    '    <div class="plot-container">',
                    f'        <h2>График {i}</h2>',
                    f'        <img src="data:image/png;base64,{img_data}" alt="График {i}">',
                    '    </div>'
                ])

            result_str = html.escape(str(result))
            html_content.extend([
                '    <div class="result-container">',
                '        <h2>Результаты выполнения кода</h2>',
                f'        <pre>{result_str}</pre>',
                '    </div>'
            ])

            html_content.append('</body></html>')

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(html_content))

            logger.info("HTML страница с графиками сохранена в %s", output_path)

        except Exception as e:
            logger.error("Ошибка при создании HTML страницы: %s", e)

    def generate_report(self, code, explanation, results, output_path="report.txt"):
        """Создаёт текстовый отчёт с кодом, объяснением и результатами."""
        try:
            result_str = (
                "=== Сгенерированный код ===\n"
                + code
                + "\n\n"
                + "=== Объяснение ===\n"
                + str(explanation)
                + "\n\n"
            )
            if '__captured_print__' in results:
                result_str += "\n=== Вывод print ===\n" + results['__captured_print__']
            return result_str
        except Exception as e:
            logger.error("Ошибка при создании отчёта: %s", e)
            return None

    async def explain_code(self, code):
        """Генерирует объяснение для заданного кода."""
        try:
            response = await self.openai.chat_completion(
                model=_configured_chat_model(self.openai),
                messages=[{"role": "user", "content": f"Объясни, что делает этот код:\n{code}"}],
                max_tokens=self._output_max_tokens(),
            )
            explanation_text = response.choices[0].message.content
            logger.info("Объяснение сгенерировано.")
            return explanation_text
        except Exception as e:
            logger.error("Ошибка при генерации объяснения: %s", e)
            return None

    def is_error_result(self, result) -> bool:
        """Проверяет, является ли результат словарем с ошибкой по структурированным полям."""
        if not isinstance(result, dict):
            return False
        if result.get("ok") is False:
            return True
        if result.get("returncode") not in (None, 0):
            return True
        if result.get("error"):
            return True
        return False

    def extract_code_from_response(self, text: str):
        pattern = r"```(?:python)?(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        return matches[0].strip() if matches else text

    def clean_data(self, session_id):
        """Удаляет файлы с суффиксом _{session_id} в runtime data/plots каталогах."""
        for directory in (self._data_dir(), self._plots_dir()):
            if not os.path.isdir(directory):
                continue
            for file in os.listdir(directory):
                if f'_{session_id}' in file:
                    os.remove(os.path.join(directory, file))

    async def run_code(self, data_path, code_prompt, session_id, attempts=3):
        """Основной метод для подготовки данных, выполнения и анализа кода."""
        add_prompt = ""
        try:
            if data_path:
                if data_path.startswith('http'):
                    downloaded_path = await self.download_file(data_path, session_id=session_id)
                    if downloaded_path is None:
                        return {"error": f"Не удалось скачать файл по URL: {data_path}"}
                    data_path = downloaded_path
                else:
                    if not os.path.isfile(data_path):
                        return {"error": f"Файл данных не найден: {data_path}"}
                    file_name, file_ext = os.path.splitext(data_path)
                    new_data_path = f"{file_name}_{session_id}{file_ext}"
                    data_dir = self._data_dir()
                    new_data_path = str(data_dir / os.path.basename(new_data_path))
                    shutil.copy2(data_path, new_data_path)
                    data_path = new_data_path

                ext = os.path.splitext(data_path)[1].lower()
                if ext not in SUPPORTED_DATA_EXTENSIONS:
                    logger.error("Неподдерживаемый формат файла: %s", ext)
                    return {"error": (
                        f"Неподдерживаемый формат файла данных: {ext or 'без расширения'}. "
                        f"Поддерживаются: {', '.join(sorted(SUPPORTED_DATA_EXTENSIONS))}."
                    )}

                add_prompt = f"\nДанные для анализа находятся в файле {data_path}"

            if not code_prompt:
                logger.error("Не задан код для выполнения")
                return None

            direct_code = self._looks_like_python_code(code_prompt)
            if direct_code:
                generated_code = self.extract_code_from_response(code_prompt)
            else:
                generated_code = await self.generate_code(code_prompt + add_prompt, session_id)
                if not generated_code:
                    logger.error("Ошибка генерации кода")
                    return None

            for attempt in range(attempts):
                result = await self.execute_code(
                    generated_code,
                    data_path=data_path,
                    session_id=session_id,
                )

                if result is not None and not self.is_error_result(result):
                    logger.info("Код успешно выполнен.")

                    if direct_code:
                        explanation = "Код был передан явно и выполнен без автогенерации."
                    else:
                        explanation = await self.explain_code(generated_code)

                    report = self.generate_report(generated_code, explanation, result)
                    self.advanced_visualization(report, session_id)
                    self.clean_data(session_id)
                    return report

                if self.is_error_result(result):
                    error_message = (
                        result.get("error")
                        or result.get("output")
                        or result.get("__captured_print__")
                        or "Неизвестная ошибка"
                    )

                    if direct_code:
                        self.clean_data(session_id)
                        return {"error": str(error_message)}

                    if attempt == attempts - 1:
                        logger.error("Все попытки выполнения кода завершились неудачей.")
                        self.clean_data(session_id)
                        return f"Обнаружена ошибка выполнения кода {error_message}. Итоговый код:\n {generated_code}"

                    logger.warning(
                        "Попытка %d: Обнаружена ошибка выполнения кода %s. Пытаемся отладить.",
                        attempt + 1,
                        error_message,
                    )
                    generated_code = await self.debug_code(
                        generated_code, error_message, add_prompt, session_id
                    )

                    if not generated_code:
                        logger.error("Не удалось отладить код.")
                        return None
                else:
                    logger.error("Неожиданный результат выполнения кода: %s", result)
                    return None
        except Exception as e:
            logger.error("Неожиданная ошибка при выполнении кода: %s", e)
            return None
        finally:
            self.clean_data(session_id)

    async def download_file(
        self, url: str, session_id: Optional[str] = None
    ) -> Optional[str]:
        """
        Асинхронно скачивает файл по URL и сохраняет его локально.
        При переданном session_id сразу добавляет суффикс _{session_id}.
        """
        try:
            data_dir = self._data_dir()

            parsed_url = urlparse(url)
            filename = os.path.basename(parsed_url.path)

            if not filename:
                extension = '.tmp'
                if '.' in url:
                    extension = '.' + url.split('.')[-1]
                filename = f"downloaded_{str(uuid.uuid4())[:8]}{extension}"

            if session_id:
                stem, ext = os.path.splitext(filename)
                filename = f"{stem}_{session_id}{ext}"

            save_path = str(data_dir / filename)

            max_bytes = getattr(self, "max_download_bytes", DEFAULT_MAX_DOWNLOAD_BYTES)
            response = await net_safety.safe_get(url, max_bytes=max_bytes, timeout=30.0)
            response.raise_for_status()

            with open(save_path, 'wb') as f:
                f.write(response.content)

            logger.info("Файл успешно скачан и сохранен: %s", save_path)
            return save_path

        except (httpx.HTTPError, net_safety.SafeHTTPStatusError) as e:
            logger.error("Ошибка HTTP при скачивании файла: %s", e)
            return None
        except Exception as e:
            logger.error("Неожиданная ошибка при скачивании файла: %s", e)
            return None
