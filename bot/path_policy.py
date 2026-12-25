"""Path check for terminal commands: which files a command text names and whether
they are available to it.

This protects against mistakes, it is not a sandbox: a path assembled inside a
script, read from a variable or produced by another command is not visible in the
command text. See docs/agents/security.md.

Reading, running and writing are allowed under the repository and /tmp; system
directories are read-only; ``.env`` files and the bot database are closed
everywhere. A command that cannot be parsed is refused.
"""

from __future__ import annotations

import glob
import itertools
import os
import re
import shlex
import sys
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from .command_policy import MAX_SUBSTITUTION_DEPTH, _decode_ansi_c
from .runtime_paths import REPO_ROOT

TEMP_ROOT = "/tmp"
SYSTEM_ROOTS = (
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64",
    "/etc/ssl/certs", "/etc/fonts", "/etc/os-release", "/etc/localtime", "/etc/mime.types",
    "/proc/cpuinfo", "/proc/meminfo",
)
DEVICES = (
    "/dev/null", "/dev/zero", "/dev/random", "/dev/urandom",
    "/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/tty",
)
# Проверка идёт в отдельном потоке, но ждать обход всего диска незачем
MAX_GLOB_MATCHES = 200
# Место в слове, значение которого по тексту команды неизвестно
UNKNOWN = "\0"

SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
INTERPRETER_RE = re.compile(r"(python|pypy)[\d.]*|node|nodejs|perl|ruby|php")
WRAPPERS = {
    "sudo", "env", "timeout", "nohup", "nice", "stdbuf", "time", "xargs", "command", "builtin",
    "exec", "then", "do", "else", "elif", "if", "while", "until", "!", "{", "}",
}
WRITE_ALL_ARGS = {"rm", "rmdir", "mv", "touch", "mkdir", "truncate", "chmod", "chown", "chgrp", "tee"}
# У этих программ пишется только место назначения
WRITE_LAST_ARG = {"cp", "install", "ln"}
MUTATING = WRITE_ALL_ARGS | WRITE_LAST_ARG
PATTERN_FIRST = {"grep", "egrep", "fgrep", "rg", "sed", "awk", "gawk", "mawk", "jq"}
# Аргументы этих команд не являются путями
TEXT_ONLY = {"echo", "printf", "tr", "[", "[[", "test"}
# Ключи, значение которых (следующее слово) не является путём
_GREP_FLAGS = {
    "-e", "--regexp", "-A", "-B", "-C", "-m",
    "--after-context", "--before-context", "--context", "--max-count",
    "--max-depth", "--threads",
}
_AWK_FLAGS = {"-e", "-F", "-v"}
NON_PATH_VALUES = {
    "grep": _GREP_FLAGS,
    "egrep": _GREP_FLAGS,
    "fgrep": _GREP_FLAGS,
    "rg": _GREP_FLAGS | {"-g", "--glob", "-t", "-T", "--type", "--type-not"},
    "sed": {"-e", "--expression"},
    "awk": _AWK_FLAGS,
    "gawk": _AWK_FLAGS,
    "mawk": _AWK_FLAGS,
    "jq": {"--arg", "--argjson", "--slurpfile", "--rawfile", "--indent"},
    "cut": {"-d"},
    "sort": {"-t"},
    "paste": {"-d"},
    "column": {"-s"},
    "xargs": {"-d", "-I"},
    "find": {"-name", "-iname", "-path", "-ipath", "-regex", "-wholename", "-newer"},
    "git log": {"-S", "-G", "--grep"},
}
# Подкоманды git, аргументы которых проверяются по правилам другой программы
GIT_SEARCH = {"grep": "grep", "log": "git log", "diff": "git log", "show": "git log"}
# Значение этих ключей xargs это файл со списком аргументов
XARGS_FILE_FLAGS = {"-a", "--arg-file"}
# У этих ключей два слова подряд не являются путями: имя и значение
TWO_WORD_FLAGS = {"--arg", "--argjson"}
# С этими ключами у программы из PATTERN_FIRST нет шаблона среди обычных аргументов
PATTERN_FLAGS = {"-e", "--regexp", "--expression", "-f", "--file", "--from-file"}
ASSIGNING = {"export", "declare", "local"}

_HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(\\?)(['\"]?)([A-Za-z_][\w.-]*)\3")
_TEST_END_RE = re.compile(r"(?<=\s)\]\](?=[\s;&|)]|$)")
_ANSI_C_RE = re.compile(r"\$'((?:[^'\\]|\\.)*)'")
_BACKTICK_RE = re.compile(r"`((?:\\.|[^`\\])*)`", re.S)
_OPERATOR_RE = re.compile(r"&>>?|>>|>\||>&|<&|<<<|<>|\|\||&&|;;|.|\n", re.S)
_KNOWN_VARIABLE_RE = re.compile(r"\$\{(HOME|PWD|TMPDIR)\}|\$(HOME|PWD|TMPDIR)(?!\w)")

# ("word", str) | ("op", str) | ("sub", list[Token]) | ("heredoc", (body, list[Token]))
Token = Tuple[str, Any]


class _Denied(Exception):
    pass


class _Lexer:
    """Splits shell text into words, operators, substitutions and heredoc bodies.

    ``shlex`` is not enough here: it does not tell ``'|'`` from ``|``, knows nothing
    about heredocs and substitutions and breaks on a quote inside a comment.
    """

    def __init__(self, text: str, depth: int = 0) -> None:
        if depth > MAX_SUBSTITUTION_DEPTH:
            raise ValueError("substitutions are nested too deeply")
        self.text = text
        self.depth = depth
        self.pos = 0

    def tokens(self, nested: bool = False) -> List[Token]:
        """Read to the end of the text or, when `nested`, to the unmatched ``)``."""
        text = self.text
        out: List[Token] = []
        word: Optional[str] = None
        heredocs: List[Tuple[str, bool, bool]] = []
        parens = 0

        def flush() -> None:
            nonlocal word
            if word is not None:
                out.append(("word", word))
                word = None

        while self.pos < len(text):
            char = text[self.pos]
            if char == "'":
                end = text.find("'", self.pos + 1)
                if end < 0:
                    raise ValueError("unclosed quote")
                word = (word or "") + text[self.pos + 1:end]
                self.pos = end + 1
            elif char == '"':
                self.pos += 1
                word = (word or "") + self.quoted(out, '"')
            elif char == "\\":
                following = text[self.pos + 1:self.pos + 2]
                if following != "\n":
                    word = (word or "") + following
                self.pos += 2
            elif text.startswith("$'", self.pos):
                match = _ANSI_C_RE.match(text, self.pos)
                if not match:
                    raise ValueError("unclosed quote")
                word = (word or "") + _decode_ansi_c(match[1])
                self.pos = match.end()
            elif text.startswith("$((", self.pos) and self._arithmetic(out, 3):
                word = (word or "") + UNKNOWN
            elif text.startswith(("$(", "<(", ">("), self.pos):
                word = (word or "") + self._substitution(out)
            elif char == "`":
                word = (word or "") + self._backtick(out)
            elif char == "#" and word is None:
                end = text.find("\n", self.pos)
                self.pos = len(text) if end < 0 else end
            elif char in " \t\r":
                flush()
                self.pos += 1
            elif word is None and text.startswith("((", self.pos) and self._arithmetic(out, 2):
                continue
            elif word is None and self._at_test(out) and self._test(out):
                continue
            elif (
                text.startswith("<<", self.pos)
                and not text.startswith("<<<", self.pos)
                and (match := _HEREDOC_RE.match(text, self.pos))
            ):
                flush()
                heredocs.append((match[4], bool(match[2] or match[3]), bool(match[1])))
                out.append(("op", "<<"))
                self.pos = match.end()
            elif char in ";&|()<>\n":
                # Цифра вплотную перед перенаправлением это номер потока (2>&1)
                if char in "<>" and word is not None and word.isdigit():
                    word = None
                flush()
                if nested and char == ")" and parens == 0:
                    if heredocs:
                        raise ValueError("unterminated heredoc")
                    self.pos += 1
                    return out
                parens += {"(": 1, ")": -1}.get(char, 0)
                operator = _OPERATOR_RE.match(text, self.pos)
                assert operator is not None  # "." с re.S совпадает с любым символом
                out.append(("op", operator[0]))
                self.pos = operator.end()
                if char == "\n":
                    for tag, quoted, strip_tabs in heredocs:
                        out.append(("heredoc", self._heredoc(tag, quoted, strip_tabs, nested)))
                    heredocs = []
            else:
                word = (word or "") + char
                self.pos += 1
        if nested:
            raise ValueError("unclosed substitution")
        if heredocs:
            raise ValueError("unterminated heredoc")
        flush()
        return out

    def quoted(self, out: List[Token], closer: Optional[str]) -> str:
        """Read double-quoted text, or a heredoc body when `closer` is None."""
        text = self.text
        value: List[str] = []
        while self.pos < len(text):
            char = text[self.pos]
            following = text[self.pos + 1:self.pos + 2]
            if char == closer:
                self.pos += 1
                return "".join(value)
            if char == "\\" and following and following in '"\\$`\n':
                value.append("" if following == "\n" else following)
                self.pos += 2
            elif text.startswith("$((", self.pos) and self._arithmetic(out, 3):
                value.append(UNKNOWN)
            elif text.startswith("$(", self.pos):
                value.append(self._substitution(out))
            elif char == "`":
                value.append(self._backtick(out))
            else:
                value.append(char)
                self.pos += 1
        if closer:
            raise ValueError("unclosed quote")
        return "".join(value)

    def _at_test(self, out: List[Token]) -> bool:
        """Whether ``[[`` starts here as a command and not as an argument."""
        if not re.compile(r"\[\[\s").match(self.text, self.pos):
            return False
        return not out or out[-1][0] != "word" or out[-1][1] in WRAPPERS

    def _test(self, out: List[Token]) -> bool:
        """Read ``[[ ... ]]``, where ``;&|()<>#`` are ordinary characters.

        Only substitutions inside it run commands. Returns False and reads nothing
        when there is no closing ``]]``.
        """
        start, length = self.pos, len(out)
        self.pos += 2
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if _TEST_END_RE.match(self.text, self.pos):
                self.pos += 2
                out.append(("word", "[["))
                return True
            if char == "\\":
                self.pos += 2
            elif char == "'":
                end = self.text.find("'", self.pos + 1)
                if end < 0:
                    raise ValueError("unclosed quote")
                self.pos = end + 1
            elif char == '"':
                self.pos += 1
                self.quoted(out, '"')
            elif self.text.startswith("$(", self.pos):
                self._substitution(out)
            elif char == "`":
                self._backtick(out)
            else:
                self.pos += 1
        self.pos = start
        del out[length:]
        return False

    def _substitution(self, out: List[Token]) -> str:
        if self.depth >= MAX_SUBSTITUTION_DEPTH:
            raise ValueError("substitutions are nested too deeply")
        self.pos += 2
        self.depth += 1
        out.append(("sub", self.tokens(nested=True)))
        self.depth -= 1
        return UNKNOWN

    def _backtick(self, out: List[Token]) -> str:
        match = _BACKTICK_RE.match(self.text, self.pos)
        if not match:
            raise ValueError("unclosed backtick")
        body = re.sub(r"\\([`\\$])", r"\1", match[1])
        out.append(("sub", _Lexer(body, self.depth + 1).tokens()))
        self.pos = match.end()
        return UNKNOWN

    def _arithmetic(self, out: List[Token], opening: int) -> bool:
        """Skip ``((...))``, where ``<<`` is a shift and not a heredoc.

        Returns False and reads nothing when the parentheses turn out to be nested
        subshells.
        """
        start, length = self.pos, len(out)
        self.pos += opening
        level = 2
        while self.pos < len(self.text):
            if self.text.startswith("$(", self.pos):
                self._substitution(out)
                continue
            char = self.text[self.pos]
            level += {"(": 1, ")": -1}.get(char, 0)
            self.pos += 1
            if level == 1:
                if self.text[self.pos:self.pos + 1] == ")":
                    self.pos += 1
                    return True
                break
        self.pos = start
        del out[length:]
        return False

    def _heredoc(self, tag: str, quoted: bool, strip_tabs: bool, nested: bool) -> Tuple[str, List[Token]]:
        """Read a heredoc body; an unquoted tag makes the shell run substitutions in it."""
        text = self.text
        lines: List[str] = []
        while True:
            if self.pos >= len(text):
                raise ValueError("unterminated heredoc")
            end = text.find("\n", self.pos)
            end = len(text) if end < 0 else end
            line = text[self.pos:end]
            stripped = line.lstrip("\t") if strip_tabs else line
            # Внутри $(...) скобка может стоять сразу после закрывающего тега
            if nested and stripped.startswith(tag + ")"):
                self.pos += len(line) - len(stripped) + len(tag)
                break
            self.pos = end + 1
            if stripped == tag:
                break
            lines.append(line)
        body = "\n".join(lines)
        substitutions: List[Token] = []
        if not quoted:
            _Lexer(body, self.depth).quoted(substitutions, None)
        return body, substitutions


def _under(path: str, roots: Iterable[str]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def _database_path() -> str:
    return os.path.realpath(os.getenv("DB_PATH") or os.path.join(REPO_ROOT, "bot", "user_data.db"))


def _database_names() -> set:
    return {"user_data.db", os.path.basename(_database_path())}


def _protected(path: str) -> bool:
    name = os.path.basename(path)
    if re.fullmatch(r"\.env(\..*)?", name) and name != ".env.example":
        return True
    database = _database_path()
    return any(
        name == db_name + suffix or path == database + suffix
        for db_name in _database_names()
        for suffix in ("", "-wal", "-shm", "-journal")
    )


def _closed(shown: str, real: str, write: bool = False) -> _Denied:
    kind = "Write" if write else "Path"
    return _Denied(
        f"{kind} not allowed: {shown} ({real}). .env files and the bot database are closed for the "
        "terminal everywhere; variable names are in .env.example. Do not try to work around this."
    )


def _denial(shown: str, real: str, write: bool = False) -> _Denied:
    kind = "Write" if write else "Path"
    return _Denied(
        f"{kind} not allowed: {shown} ({real}). Available: {os.path.realpath(REPO_ROOT)}, {TEMP_ROOT} "
        "(system directories: read/run only). .env files and the bot database are always closed."
    )


class _Checker:
    def __init__(self, extra_read_roots: Sequence[str]) -> None:
        self.read_roots = SYSTEM_ROOTS + tuple(
            os.path.realpath(root) for root in (sys.prefix, sys.base_prefix, *extra_read_roots)
        )

    def path(self, word: str, cwd: Optional[str], write: bool = False, link: bool = False) -> None:
        """Raise when `word`, taken as a path relative to `cwd`, is not available."""
        if word.startswith("file:"):  # file:///путь и file:путь?mode=ro у sqlite
            word = word[len("file:"):].split("?")[0].removeprefix("//")
        elif "://" in word:
            return
        if not word or "\n" in word or len(word) > 4096:
            return
        known = {
            "HOME": os.path.expanduser("~"),
            "PWD": cwd or UNKNOWN,
            "TMPDIR": os.getenv("TMPDIR") or TEMP_ROOT,
        }
        word = _KNOWN_VARIABLE_RE.sub(lambda match: known[match[1] or match[2]], word)
        unknown = re.search(r"[$\0]", word)
        if unknown:
            # Каталог неизвестен, но имя закрытого файла видно: "$DIR/.env"
            if _protected(word):
                raise _closed(word.replace(UNKNOWN, "$(...)"), word.replace(UNKNOWN, "$(...)"))
            # Хвост неизвестен: проверяется только буквальный каталог перед ним
            word = word[:unknown.start()].rpartition("/")[0]
            if not word:
                return
        word = os.path.expanduser(word)
        if word.startswith("//"):
            word = "/" + word.lstrip("/")
        absolute = os.path.isabs(word)
        if absolute:
            full = pattern = word
        elif cwd is not None:
            full = os.path.join(cwd, word)
            pattern = os.path.join(glob.escape(cwd), word)
        else:
            if _protected(word):
                raise _closed(word, word)
            return
        if re.search(r"[*?\[]", word):
            matches = list(itertools.islice(glob.iglob(pattern), MAX_GLOB_MATCHES))
            if matches:
                for match in matches:
                    _check_resolved(word, match, write, self.read_roots, link)
                return
        # "/api/v1" и подобное: такого каталога в корне нет, значит это не путь
        first = word.split("/")[1] if absolute else ""
        if first and not write and not os.path.lexists("/" + first):
            return
        _check_resolved(word, full, write, self.read_roots, link)

    def script(self, text: str, cwd: Optional[str], depth: int) -> None:
        if depth > MAX_SUBSTITUTION_DEPTH:
            raise ValueError("commands are nested too deeply")
        self.tokens(_Lexer(text, depth).tokens(), cwd, depth)

    def tokens(self, tokens: List[Token], cwd: Optional[str], depth: int) -> None:
        """Check commands one by one, following `cd` between them."""
        words: List[str] = []
        redirects: List[Tuple[str, bool]] = []
        directories: List[Optional[str]] = []
        heredoc_owners: List[str] = []
        redirect = ""
        in_pattern = False  # шаблон case не является путём
        for kind, value in [*tokens, ("op", ";")]:
            if kind == "word":
                if redirect:
                    operator, redirect = redirect, ""
                    if operator == "<<<":
                        continue
                    if operator in (">&", "<&") and re.fullmatch(r"\d+|-", value):
                        continue
                    redirects.append((value, ">" in operator))
                elif value == "esac" and not words:
                    in_pattern = False
                else:
                    words.append(value)
            elif kind == "sub":
                self.tokens(value, cwd, depth + 1)
            elif kind == "heredoc":
                body, substitutions = value
                self.tokens(substitutions, cwd, depth)
                owner = heredoc_owners.pop(0)
                if owner == "shell":
                    self.script(body, cwd, depth + 1)
                elif owner == "code":
                    self.code(body, cwd)
            elif value == "<<":
                heredoc_owners.append(_heredoc_owner(words))
            elif "<" in value or ">" in value:
                redirect = value
            else:
                for target, write in redirects:
                    self.path(target, cwd, write)
                start = _program_index(words)
                if words[start:start + 1] == ["case"] and "in" in words:
                    in_pattern = value != ")"
                elif not in_pattern:
                    if words:
                        cwd = self.command(words, cwd, depth)
                    if value == "(":
                        directories.append(cwd)
                    elif value == ")" and directories:
                        cwd = directories.pop()
                if value == ")":
                    in_pattern = False
                elif value == ";;":
                    in_pattern = True
                words, redirects, redirect = [], [], ""

    def code(self, code: str, cwd: Optional[str]) -> None:
        """Only string literals that look like paths are checked inside a script."""
        closed = "|".join(
            [r"\.env(?:\.\w+)?"] + [re.escape(name) + r"(?:-wal|-shm|-journal)?" for name in _database_names()]
        )
        literal = rf"""(['"])((?:~?/|\.\./|file:)[^'"\n]*|(?:[^'"\n]*/)?(?:{closed}))\1"""
        for match in re.finditer(literal, code):
            if not match[2].strip("/*"):  # "/", "//", "/*" это разделители и комментарии
                continue
            try:
                self.path(match[2], cwd)
            except _Denied as exc:
                raise _Denied(f"{exc} The path was taken from a string literal inside the code.") from None

    def assignment(self, name: str, value: str, cwd: Optional[str]) -> None:
        if name == "PATH":  # список каталогов поиска, а не обращение к файлам
            return
        for part in [value] if "://" in value else value.split(":"):
            if part != "/":
                self.path(part, cwd)

    def command(self, words: List[str], cwd: Optional[str], depth: int) -> Optional[str]:
        """Check one simple command and return the directory for the next one."""
        start = _program_index(words)
        for word in words[:start]:
            if "=" in word and not word.startswith("-"):
                key, _, value = word.partition("=")
                self.assignment(key, value, cwd)
        if "xargs" in words[:start]:
            for flag, value in zip(words[:start], words[1:], strict=False):
                if _short_flag(flag, XARGS_FILE_FLAGS):
                    self.path(value, cwd)
                elif flag.startswith("-a"):
                    self.path(flag[2:], cwd)
                elif flag.startswith("--arg-file="):
                    self.path(flag.split("=", 1)[1], cwd)
        if start >= len(words):
            return cwd
        program, args = words[start], words[start + 1:]
        name = os.path.basename(program)
        if "/" in program:
            self.path(program, cwd)
        inner = _launched_index(name, args)
        if inner is not None:
            self.arguments(name, args[:inner], cwd, depth)
            return self.command(args[inner:], cwd, depth)
        if name == "git":
            index = _git_subcommand_index(args)
            if index is not None and args[index] in GIT_SEARCH:
                self.arguments(name, args[:index], cwd, depth)
                self.arguments(GIT_SEARCH[args[index]], args[index + 1:], cwd, depth)
                return cwd
        if name in ("cd", "pushd", "popd"):
            return self.change_directory(name, args, cwd)
        if name in ASSIGNING:
            for arg in args:
                if "=" in arg:
                    key, _, value = arg.partition("=")
                    self.assignment(key, value, cwd)
        elif name == "eval":
            self.script(" ".join(args), cwd, depth + 1)
        elif name not in TEXT_ONLY:
            self.arguments(name, args, cwd, depth)
        return cwd

    def change_directory(self, name: str, args: List[str], cwd: Optional[str]) -> Optional[str]:
        """Return the new directory, or None when it cannot be told from the text."""
        if name == "popd":
            return None
        target = next((arg for arg in args if arg == "-" or not arg.startswith("-")), "~")
        self.path(target, cwd)
        target = target.replace("${HOME}", "~").replace("$HOME", "~")
        if target == "-" or re.search(r"[$\0]", target):
            return None
        target = os.path.expanduser(target)
        if os.path.isabs(target):
            return target
        return os.path.join(cwd, target) if cwd else None

    def arguments(self, name: str, args: List[str], cwd: Optional[str], depth: int) -> None:
        positional = [index for index, arg in enumerate(args) if not arg.startswith("-")]
        skip = _non_path_values(name, args)
        code: set = set()
        shell_code: set = set()
        if name in SHELLS:
            shell_code.update(
                index + 1 for index, arg in enumerate(args[:-1]) if re.fullmatch(r"-[a-z]*c", arg)
            )
        elif INTERPRETER_RE.fullmatch(name):
            code.update(index + 1 for index, arg in enumerate(args[:-1]) if _takes_code(name, arg))
        elif name in PATTERN_FIRST and not any(
            arg.split("=")[0] in PATTERN_FLAGS or arg[:2] in PATTERN_FLAGS or _short_flag(arg, PATTERN_FLAGS)
            for arg in args
        ):
            # Второе слово после --rawfile это файл, а не фильтр jq
            files = {index + 2 for index, arg in enumerate(args) if arg in ("--rawfile", "--slurpfile")}
            skip.update([index for index in positional if index not in skip | files][:1])
        paths = [i for i in positional if i not in skip | code | shell_code]
        written = _written_args(name, args, paths)
        links = _link_args(name, args, paths)

        for index, arg in enumerate(args):
            if index in skip:
                continue
            if index in shell_code:
                self.script(arg, cwd, depth + 1)
                continue
            if index in code:
                self.code(arg, cwd)
                continue
            if arg.startswith(("--exclude", "--include")):
                continue
            write = index in written
            option_value = re.match(r"(?:--[\w-]+|[\w.-]+)=(.*)$", arg, re.S)
            if option_value:
                value = option_value[1]
                write = write or (name == "dd" and arg.startswith("of="))
                write = write or (name in MUTATING and arg.startswith("--target-directory="))
            elif arg.startswith("-"):
                if arg[:2] in NON_PATH_VALUES.get(name, set()):  # grep -e/start
                    continue
                attached = re.match(r"-[A-Za-z]((?:~?/|\.\./).+)$|-[A-Za-z]+(@.+)$", arg)
                if attached:
                    value = attached[1] or attached[2]
                elif _protected(arg[2:]):
                    value = arg[2:]
                else:
                    continue
            else:
                value = arg
            if value.startswith("@") or (name == "curl" and value.startswith("<")):  # curl: @файл;type=...
                value = value[1:].split(";")[0]
            link = index in links
            # ln без -n кладёт ссылку внутрь каталога, на который указывает назначение
            if link and name == "ln" and not any(re.fullmatch(r"-[a-zA-Z]*[nT][a-zA-Z]*", a) for a in args):
                link = not os.path.isdir(os.path.join(cwd or "", os.path.expanduser(value)))
            self.path(value, cwd, write, link)


def _check_resolved(
    shown: str, full: str, write: bool, read_roots: Tuple[str, ...], link: bool = False
) -> None:
    normalized = os.path.normpath(full)
    if normalized in DEVICES or normalized.startswith("/dev/fd/"):
        return
    real = target = os.path.realpath(full)
    name = os.path.basename(full)
    if link and name not in ("", ".", ".."):
        # Меняется сама ссылка: раскрывается только каталог, в котором она лежит
        real = os.path.join(os.path.realpath(os.path.dirname(full)), name)
    if _protected(target) or _protected(real) or _protected(normalized):
        raise _closed(shown, target, write)
    if _under(real, (os.path.realpath(REPO_ROOT), TEMP_ROOT)):
        return
    if not write and _under(real, read_roots):
        return
    raise _denial(shown, real, write)


def _program_index(words: List[str]) -> int:
    """Index of the program name: assignments, wrappers and their options come first."""
    index = 0
    while index < len(words):
        word = words[index]
        if "xargs" in words[:index] and _short_flag(word, NON_PATH_VALUES["xargs"] | XARGS_FILE_FLAGS):
            index += 2
            continue
        is_prefix = re.match(r"[A-Za-z_]\w*=", word) or os.path.basename(word) in WRAPPERS
        is_wrapper_option = index and (word.startswith("-") or re.fullmatch(r"\d+[smhd]?", word))
        if not (is_prefix or is_wrapper_option):
            break
        index += 1
    return index


def _git_subcommand_index(args: List[str]) -> Optional[int]:
    index = 0
    while index < len(args):
        if args[index] in ("-C", "-c"):
            index += 2
        elif args[index].startswith("-"):
            index += 1
        else:
            return index
    return None


def _short_flag(arg: str, flags: set) -> bool:
    """Whether `arg` is one of `flags`, alone or last in a bundle such as ``-rA``."""
    if arg in flags:
        return True
    return bool(re.fullmatch(r"-[A-Za-z0-9]{2,}", arg)) and "-" + arg[-1] in flags


def _non_path_values(name: str, args: List[str]) -> set:
    """Indexes of option values that are patterns or separators, not paths."""
    flags = NON_PATH_VALUES.get(name, set()) | {"--exclude", "--include"}
    skip: set = set()
    for index, arg in enumerate(args):
        if name == "zip" and arg in ("-x", "-i"):  # все шаблоны до следующего ключа
            rest = itertools.takewhile(lambda word: not word.startswith("-"), args[index + 1:])
            skip.update(range(index + 1, index + 1 + len(list(rest))))
        elif name == "git log" and re.match(r"--grep=|-[SG].", arg):
            skip.add(index)
        elif _short_flag(arg, flags):
            skip.add(index + 1)
            if arg in TWO_WORD_FLAGS:
                skip.add(index + 2)
    return skip


def _takes_code(name: str, flag: str) -> bool:
    """Whether the argument after `flag` is a script for the interpreter `name`."""
    if name.startswith(("python", "pypy")):
        return bool(re.fullmatch(r"-[A-Za-z]*c", flag))
    if name.startswith("node"):
        return flag in ("-e", "-p", "--eval", "--print")
    return flag == "-e"


def _launched_index(name: str, args: List[str]) -> Optional[int]:
    """Where the interpreter starts in ``uv run ... python ...`` and the like."""
    if name not in ("uv", "poetry") or "run" not in args:
        return None
    for index in range(args.index("run") + 1, len(args)):
        program = os.path.basename(args[index])
        is_interpreter = program in SHELLS or INTERPRETER_RE.fullmatch(program)
        if is_interpreter and args[index - 1] not in ("-p", "--python"):
            return index
    return None


def _heredoc_owner(words: List[str]) -> str:
    """Who reads the heredoc: "shell", "code" (an interpreter) or "data"."""
    start = _program_index(words)
    name = os.path.basename(words[start]) if start < len(words) else ""
    args = words[start + 1:]
    inner = _launched_index(name, args)
    if inner is not None:
        return _heredoc_owner(args[inner:])
    if name in SHELLS and "-c" not in args:
        return "shell"
    # С файлом или -m программа читает из heredoc данные, а не свой код
    if INTERPRETER_RE.fullmatch(name) and ("-" in args or all(arg.startswith("-") for arg in args)):
        return "code"
    return "data"


def _written_args(name: str, args: List[str], paths: List[int]) -> set:
    """Indexes of the arguments that the program writes to or removes."""
    if name == "touch":  # touch -r образец только читает
        return set(paths) - {i + 1 for i, arg in enumerate(args) if arg in ("-r", "--reference")}
    if name in WRITE_ALL_ARGS:
        return set(paths)
    if name in WRITE_LAST_ARG:
        target = [i + 1 for i, arg in enumerate(args[:-1]) if arg in ("-t", "--target-directory")]
        # С одним аргументом (ln -s X) он источник, а не назначение
        return set(target or (paths[-1:] if len(paths) > 1 else []))
    if name == "sed" and any(
        arg.startswith(("-i", "--in-place")) or re.fullmatch(r"-[nEr]+i\S*", arg) for arg in args
    ):
        return set(paths)
    if name == "find" and ("-delete" in args or _exec_changes_found(args)):
        start_points = itertools.takewhile(lambda arg: not arg.startswith(("-", "(", "!")), args)
        return set(range(len(list(start_points))))
    return set()


def _link_args(name: str, args: List[str], paths: List[int]) -> set:
    """Indexes of the arguments where a symlink itself is changed, not what it points to."""
    if name in ("rm", "rmdir"):
        return set(paths)
    if name not in ("mv", "ln"):
        return set()
    target = [i + 1 for i, arg in enumerate(args[:-1]) if arg in ("-t", "--target-directory")]
    if name == "mv":
        return set(paths) - set(target) if target else set(paths[:-1])
    return set() if target or len(paths) < 2 else {paths[-1]}


def _exec_changes_found(args: List[str]) -> bool:
    """Whether a program run by ``find -exec`` changes the files that were found."""
    for index, flag in enumerate(args):
        if flag not in ("-exec", "-execdir"):
            continue
        command = list(itertools.takewhile(lambda arg: arg not in (";", "+"), args[index + 1:]))
        name = os.path.basename(command[0]) if command else ""
        if name in WRITE_ALL_ARGS or (name in WRITE_LAST_ARG and command[-1] == "{}"):
            return True
    return False


def check_command_paths(
    command: str,
    cwd: str,
    *,
    shell: bool = True,
    extra_read_roots: Sequence[str] = (),
) -> Optional[str]:
    """Return why the command must not run, or None when all its paths are available.

    With ``shell=False`` the command is one program with arguments, without operators.
    Only the file system is read; nothing is written.
    """
    checker = _Checker(extra_read_roots)
    cwd = os.path.abspath(os.path.expanduser(cwd))
    try:
        checker.path(cwd, "/")
        if shell:
            checker.script(command, cwd, 0)
        else:
            argv = shlex.split(command)
            if argv:
                checker.command(argv, cwd, 0)
    except _Denied as exc:
        return str(exc)
    except ValueError as exc:
        return f"Cannot parse command for path check: {exc}"
    return None
