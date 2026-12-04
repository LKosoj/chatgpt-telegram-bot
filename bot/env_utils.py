"""Shared env-var parsing helpers.

Extracted in T12a to remove copy-pasted parsing loops (see
docs/improvement_2026-09-25/T12-plan.md, section T12a). Behavior must stay
byte-for-byte identical to the historical call sites it replaces -- see the
docstrings below for which call site each function was extracted from.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

SAFE_SUBPROCESS_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "USER",
    "LOGNAME",
    "TERM",
    "PYTHONUNBUFFERED",
    "MPLBACKEND",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "VIRTUAL_ENV",
    "NODE_ENV",
)


def build_safe_subprocess_env(
    extra: Mapping[str, str | None] | None = None,
    *,
    inherit_keys: Iterable[str] | None = None,
) -> dict[str, str]:
    """Build a sanitized environment dict for child subprocesses using an allow-list.

    Copies only present, non-empty keys from ``os.environ`` that are in
    ``inherit_keys`` (defaulting to ``SAFE_SUBPROCESS_ENV_KEYS``), then
    overlays ``extra`` (skipping ``None`` values). Never leaks secrets such as
    ``OPENAI_API_KEY``, ``TELEGRAM_BOT_TOKEN``, ``HINDSIGHT_*``, ``*_KEY``,
    ``*_TOKEN``, ``*_SECRET``, or ``SSH_AUTH_SOCK``.
    """
    keys = SAFE_SUBPROCESS_ENV_KEYS if inherit_keys is None else inherit_keys
    env: dict[str, str] = {}
    for key in keys:
        value = os.environ.get(key)
        if value:
            env[key] = value
    if extra:
        for key, value in extra.items():
            if value is not None:
                env[key] = value
    return env


def env_bool(name: str, default: bool) -> bool:
    """Soft boolean env parsing -- replaces the inline ``.lower() == 'true'`` idiom.

    Byte-for-byte equivalent of the historical per-call-site expression
    (moved from ``bot/__main__.py``): unset env -> ``default``; **any**
    other value (including recognizable synonyms like ``'1'``/``'yes'``) ->
    ``False`` unless it is exactly ``'true'`` case-insensitively. Never
    raises. Do not use this for env vars whose invalid-value handling must
    reject startup -- those keep using the stricter ``parse_bool_env`` in
    ``bot/__main__.py``.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() == "true"
