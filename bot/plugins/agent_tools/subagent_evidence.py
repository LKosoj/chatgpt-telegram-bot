"""Проверки субагента, записанные кодом: какие команды он выполнил и с каким итогом.

Команда распознаётся по аргументам и форме ответа инструмента, без имён плагинов.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Dict, List

from ...tool_result import json_dict, tool_response_succeeded
from ..plugin import wrap_untrusted_tool_output
from .skills_storage import _SkillsStorageMixin

MAX_CHECKS = 10
MAX_COMMAND_CHARS = 300
MAX_TAIL_CHARS = 300

_COMMAND_ARG_KEYS = ("command", "script_name")
_SERVICE_ARGS = {"chat_id", "user_id", "message_id", "request_context"}
_QUOTED_RE = re.compile(r"""\\.|'[^']*'|"(?:\\.|[^"\\])*\"""", re.DOTALL)
# Вложенная команда оболочки: её код завершения по тексту не виден.
_NESTED_SHELL_RE = re.compile(r"(?<![\w.-])(?:(?:ba|da|z|k)?sh\b[^;&|\n]*\s-\w*c(?![\w-])|eval(?![\w.-]))")

# В дополнение к _redact_reflection_secrets: то, что часто встречается в командах и их выводе.
_SECRET_NAME = r"(?:token|password|passwd|passphrase|secret|credential|api[_-]?key)"
_SECRET_NAME_RE = re.compile(r"(?i)authorization|cookie|" + _SECRET_NAME)
_SECRET_FLAG = r"--(?:token|password|secret|cookie|api[_-]?key)"
_SECRET_FLAG_RE = re.compile("(?i)" + _SECRET_FLAG)
# Флаг вместе со значением в одном элементе списка аргументов: значение - всё до конца элемента.
_SECRET_ARG_RE = re.compile("(?i)" + _SECRET_FLAG + "=|(?:--user=|-u)(?=[^:]*:)")
_SECRET_VALUE = r"""("(?:\\.|[^"\\])*"|'[^']*'|[^\s"'|;&()]+)"""
# Только пары имя=значение: иначе "grep cookie: a.py && ls" скрылось бы до конца строки.
_COOKIE_PAIR = r"""[^\s=;"']{1,80}=(?:"[^"\r\n]*"|[^\s;"']*)"""
# Не секреты: итоги тестов и счётчики токенов.
_STATUS_WORDS = {"PASSED", "FAILED", "ERROR", "SKIPPED"}
# Блок ключа целиком, а у обрезанного без END - до конца текста.
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN[A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----.*?(?:-----END[A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----|\Z)",
    re.DOTALL,
)


def _is_counter(name: str, value: str) -> bool:
    return "tokens" in name.lower() and value.isdigit()


def _hide_assignment(match: re.Match[str]) -> str:
    value = match[2].strip("\"'").rstrip(",.]}")
    if value in _STATUS_WORDS or _is_counter(match[1], value):
        return match[0]
    return f"{match[1]}[REDACTED]"


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], Any], ...] = (
    (
        re.compile(r"""(?i)(authorization["']?\s*[:=]\s*["']?)(?:[a-z][\w-]*[ \t]+)?[^\s"',;]+"""),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(" + _SECRET_FLAG + r"(?:\s+|=))" + _SECRET_VALUE), r"\1[REDACTED]"),
    (
        # Длина хвоста имени ограничена: без этого строка tokentoken... разбирается квадратично.
        re.compile(
            r"(?i)(" + _SECRET_NAME + r"""[\w-]{0,40}["']?\s*(?:=|:(?!:))\s*)""" + _SECRET_VALUE
        ),
        _hide_assignment,
    ),
    (
        # Слово оболочки может склеиваться из кусков в кавычках и без: admin:"my pass"
        re.compile(r"""((?<!\S)(?:-u\s*|--user(?:\s+|=)))((?:"[^"\n]*"|'[^'\n]*'|[^\s"'])+)"""),
        lambda match: f"{match[1]}[REDACTED]" if ":" in match[2] else match[0],
    ),
    (re.compile(r"(?<=://)[^/\s@?#\"']+(?=@)"), "[REDACTED]"),
    (
        re.compile(
            r"""(?i)(cookie["']?\s*:\s*["']?)""" + _COOKIE_PAIR + r"(?:;\s*" + _COOKIE_PAIR + ")*"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"""(?i)([?&]key=)[^&#\s"']+"""), r"\1[REDACTED]"),
    (
        re.compile(r"\d{8,10}:[\w-]{35}|github_pat_\w+|AKIA[0-9A-Z]{16}|\bsk-[\w-]{16,}"),
        "[REDACTED]",
    ),
)


def _redact(text: str) -> str:
    # Ключ первым: общее скрытие заменяет только его заголовок, и тело уже не найти.
    text = _PRIVATE_KEY_RE.sub("[REDACTED]", text)
    text = _SkillsStorageMixin._redact_reflection_secrets(text)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _is_secret_arg(flag: Any, value: Any) -> bool:
    """Значение списка аргументов, идущее следом за флагом с секретом."""
    if not isinstance(flag, str):
        return False
    return bool(_SECRET_FLAG_RE.fullmatch(flag)) or (flag in ("-u", "--user") and ":" in str(value))


def _redact_arg(arg: str) -> str:
    match = _SECRET_ARG_RE.match(arg)
    return f"{match[0]}[REDACTED]" if match else _redact(arg)


def _scrub(value: Any, depth: int = 0) -> Any:
    """Скрыть секреты по структуре аргументов, в том числе в JSON, переданном строкой."""
    if depth > 20:
        return "..."
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if _SECRET_NAME_RE.search(key) and not _is_counter(key, str(item))
            else _scrub(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, list):
        items = [
            "[REDACTED]"
            if index and _is_secret_arg(value[index - 1], item)
            else _scrub(item, depth + 1)
            for index, item in enumerate(value)
        ]
        return [_redact_arg(item) if isinstance(item, str) else item for item in items]
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            nested = json.loads(value)
        except (ValueError, RecursionError):
            return value
        return json.dumps(_scrub(nested, depth + 1), ensure_ascii=False)
    return value


def _parse_args(arguments: Any) -> Dict[str, Any]:
    if not isinstance(arguments, str):
        return {}
    try:
        args = json.loads(arguments)
    except (ValueError, RecursionError):
        return {}
    return args if isinstance(args, dict) else {}


def _command_text(args: Dict[str, Any]) -> str:
    command = args.get("command")
    if not isinstance(command, str):
        visible = {key: value for key, value in args.items() if key not in _SERVICE_ARGS}
        command = json.dumps(_scrub(visible), ensure_ascii=False)
    command = _redact(command)
    if len(command) <= MAX_COMMAND_CHARS:
        return command
    head = MAX_COMMAND_CHARS * 2 // 3
    return f"{command[:head]} ... {command[-(MAX_COMMAND_CHARS - head):]}"


def _shell_note(args: Dict[str, Any]) -> str | None:
    """Почему по коду завершения нельзя судить об итоге команды (эвристика по тексту)."""
    command = args.get("command")
    if not isinstance(command, str):
        return None
    # Перенос строки склеивается только после неэкранированной обратной косой черты.
    command = re.sub(r"(?<!\\)((?:\\\\)*)\\\n", r"\1", command)
    bare = _QUOTED_RE.sub("x", command).strip()
    if _NESTED_SHELL_RE.search(bare):
        return "exit_code_hidden"
    if args.get("shell") is False:
        return None
    if '"' in bare or "'" in bare:
        return "exit_code_hidden"
    operators = re.sub(r"&&|[<>]&|&>", " ", bare.replace("|&", "|"))
    if "&" in operators:
        return "background"
    # Подстановка выполняется и внутри двойных кавычек, в одинарных - нет.
    expanded = _QUOTED_RE.sub(
        lambda m: re.sub(r"\\.", "x", m[0]) if m[0].startswith('"') else "x", command
    )
    if (
        re.search(r"[|;\n]", operators)
        or re.search(r"(?:^|&&|[;(\n|&])\s*!(?=[\s(])", bare)
        or re.search(r"\$\(|`", expanded)
        or "$'" in command
    ):
        return "exit_code_hidden"
    return None


def _output_tail(payload: Dict[str, Any]) -> str:
    parts = []
    for keys in (("stdout",), ("stderr", "error")):
        text = "\n".join(str(payload[key]).strip() for key in keys if payload.get(key))
        if text:
            # Сначала скрыть секреты, потом обрезать: иначе обрезка может разорвать метку секрета.
            parts.append(_redact(text)[-(MAX_TAIL_CHARS // 2):])
    return "\n".join(parts)


class CheckLog:
    """Журнал команд одного запуска субагента."""

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

    async def track(self, tool_name: str, arguments: Any, call: Awaitable[str]) -> str:
        """Дождаться вызова инструмента и записать его итог."""
        try:
            response = await call
        except asyncio.CancelledError:
            self._record_cancelled(tool_name, arguments)
            raise
        except Exception as exc:
            self.record(tool_name, arguments, {"error": str(exc) or type(exc).__name__})
            raise
        self.record(tool_name, arguments, response)
        return response

    def record(self, tool_name: str, arguments: Any, response: Any) -> None:
        args = _parse_args(arguments)
        payload = json_dict(response) or {}
        code = payload.get("returncode", payload.get("exit_code"))
        if not (
            any(key in args for key in _COMMAND_ARG_KEYS)
            or "returncode" in payload
            or "exit_code" in payload
            or ("stdout" in payload and "stderr" in payload)
        ):
            return
        if not isinstance(code, int) or isinstance(code, bool):
            code = None
        ok = tool_response_succeeded(payload)
        success: bool | None
        if code is None:
            success, note = (None, "no_exit_code") if ok else (False, "call_error")
        elif shell_note := _shell_note(args):
            success, note = None, shell_note
        else:
            success, note = code == 0 and ok, None
        tail = _output_tail(payload)
        if tail:
            tail = wrap_untrusted_tool_output(str(tool_name).split(".", 1)[0], tail)
        self._append(tool_name, args, code, success, note, tail)

    def _record_cancelled(self, tool_name: str, arguments: Any) -> None:
        args = _parse_args(arguments)
        if any(key in args for key in _COMMAND_ARG_KEYS):
            self._append(tool_name, args, None, None, "cancelled", "")

    def _append(
        self,
        tool_name: str,
        args: Dict[str, Any],
        code: int | None,
        success: bool | None,
        note: str | None,
        tail: str,
    ) -> None:
        entry: Dict[str, Any] = {
            "tool": str(tool_name),
            "command": _command_text(args),
            "exit_code": code,
            "success": success,
        }
        if note:
            entry["note"] = note
        entry["output_tail"] = tail
        self._records.append(entry)

    def export(self) -> List[Dict[str, Any]]:
        """Не больше MAX_CHECKS записей: сначала все неуспешные и неясные, остальное последними успешными."""
        keep = [i for i, item in enumerate(self._records) if item["success"] is not True][-MAX_CHECKS:]
        passed = [i for i, item in enumerate(self._records) if item["success"] is True]
        free = MAX_CHECKS - len(keep)
        if free:
            keep += passed[-free:]
        result = [dict(self._records[i]) for i in sorted(keep)]
        omitted = len(self._records) - len(result)
        if omitted:
            result.append({"omitted": omitted})
        return result
