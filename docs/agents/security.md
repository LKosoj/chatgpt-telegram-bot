# Terminal, code sandbox and outbound HTTP

## Terminal command policy

`bot/command_policy.py::evaluate_command` normalizes a command (quotes, `$(...)` and backticks, heredocs) and
matches it against `DEFAULT_RULES` plus rules from `TERMINAL_COMMAND_POLICY` (JSON). The result is `allow`, `deny`
or `require_approval`; `TERMINAL_APPROVAL_MODE` (`block` by default, or `allow`) decides what the terminal plugin
does with `require_approval`.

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
