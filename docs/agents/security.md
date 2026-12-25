# Terminal, code sandbox and outbound HTTP

## Terminal command policy

`bot/command_policy.py::evaluate_command` normalizes a command (quotes, `$(...)` and backticks, heredocs) and
matches it against `DEFAULT_RULES` plus rules from `TERMINAL_COMMAND_POLICY` (JSON). The result is `allow`, `deny`
or `require_approval`; `TERMINAL_APPROVAL_MODE` (`block` by default, or `allow`) decides what the terminal plugin
does with `require_approval`.

## Terminal path guard

`bot/path_policy.py::check_command_paths` reads the command text before the terminal plugin starts it and refuses
(`guard: terminal_path_guard`, logged) when the text or `cwd` names a path that is not available. It guards against
mistakes, **it is not a sandbox**. It applies to the `terminal` tool only; `TERMINAL_APPROVAL_MODE` does not affect it.

Rules:

- Read, run and write: the repository and `/tmp`.
- Read and run only: `/usr`, `/bin`, `/sbin`, `/lib*`, a few `/etc` and `/proc` entries, the bot's Python prefix and
  the `TERMINAL_VENV` environment with its base Python. `/dev/null` and similar devices work both ways.
- Closed everywhere: `.env`, `.env.*` except `.env.example`, the database (`DB_PATH`, `user_data.db`) with its
  `-wal`, `-shm` and `-journal` files.
- Paths are compared after expanding `~`, `$HOME`, `$PWD`, `$TMPDIR`, `..`, globs and symlinks and following `cd`.
  Commands inside `$(...)`, `sh -c`, `eval` and shell heredocs are checked too; in `python`/`node`/`perl`/`ruby`/`php`
  inline code only string literals that look like paths (as reads).
- `rm`, the source of `mv` and the destination of `ln` change a symlink itself, so only its directory is resolved;
  closed names are still refused by both the link name and its target.
- A command that cannot be parsed is refused.
- Directories that settings move outside the repository (`SKILLS_DIR`, `PLUGIN_STORAGE_ROOT`, `BOT_OUTPUT_DIR`,
  local Bot API files) are not available unless they are under `/tmp`.

Known gaps:

- A string literal `'.env'` or `'../'` in inline code is refused even when the code only skips such a file
  (`'../'` when the parent of `cwd` is not available).
- A path assembled inside a script is not visible, and script files are not read.
- Walking a whole directory reads `.env` and the database: `grep -r KEY .`, `tar czf x .`, `find . -exec cat {} +`.
- `$VAR/...` from the environment or a loop (closed file names are still recognized), brace expansion `{a,b}`,
  relative paths after `cd $X`, `git show HEAD:.env`.
- JavaScript template literals in inline code (a path in backticks).
- `echo ... | sh`, `xargs rm` with a list from stdin, `bash <<<`, commands inside `awk`/`sed` programs.
- With `sudo -u user cmd` the user name is taken for the program, so the write rule is skipped (reads are checked).
- Writes into system directories through `-o`, `-O`, `-C`, `--outdir` or inline code are not recognized; only OS
  permissions stop them.

## Code interpreter sandbox

The `deep_analysis` tool in `bot/plugins/codeinterpreter.py` runs generated code in bubblewrap when `bwrap` works:
`--unshare-all` (no network, IPC or PID sharing), read-only binds of the interpreter directories, and a writable
bind only for the per-run `run_dir`.

- Without a working `bwrap` the code runs with no isolation and a single WARNING is logged
  (`bot/plugins/codeinterpreter.py::_warn_no_sandbox`). The tool description reflects the probe result.
- `bwrap` is probed in `initialize()` and before each run. A definite result is cached for the process; a timeout
  or `OSError` is retried no earlier than 300 s later.
- Generated code must save plots to the relative `plots/` directory. After the run the PNGs are moved to the
  plugin's plots directory (`bot/plugins/codeinterpreter.py::CodeInterpreterPlugin._execute_code`).

## Outbound HTTP

`bot/net_safety.py` follows redirects itself. When scheme, host or port changes, or the port cannot be parsed,
every header outside `_CROSS_ORIGIN_SAFE_HEADERS` is dropped, so `Authorization`, `Cookie`, API keys and custom
tokens never reach the new origin. This is done in two places: async `bot/net_safety.py::safe_request` and sync
`bot/net_safety.py::_strip_headers_on_cross_origin`.
