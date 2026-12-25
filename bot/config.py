"""Centralized, typed runtime configuration for the Telegram bot.

Single source of truth for environment variable parsing, validation, and
defaults. ``load_runtime_config()`` builds typed dataclasses
(``SharedConfig``, ``OpenAIConfig``, ``TelegramConfig``, ``BotRuntimeConfig``)
and ``BotRuntimeConfig.to_dicts()`` produces the legacy ``(openai_config,
telegram_config)`` dicts expected by ``OpenAIHelper`` and
``ChatGPTTelegramBot``.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .i18n import configured_language
from .model_constants import MAX_OUTPUT_TOKENS
from .pricing import load_model_token_prices
from .utils import log_value_shape

DEFAULT_TELEGRAM_BASE_URL = 'http://localhost:8081/bot'
DEFAULT_CREDITS_API_URL = 'https://api.vsegpt.ru/v1/balance'

_TRUE_VALUES = frozenset({'1', 'true', 'yes', 'y', 'on'})
_FALSE_VALUES = frozenset({'0', 'false', 'no', 'n', 'off'})


def _resolve_env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def parse_bool_env(
    name: str,
    default: bool,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Strictly parse a boolean environment variable.

    Accepts ``1/true/yes/y/on`` and ``0/false/no/n/off`` (case-insensitive).
    Raises ``ValueError`` on unrecognized values.
    """
    value = _resolve_env(env).get(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False

    raise ValueError(f'{name} must be a boolean value')


def _env_bool_soft(
    name: str,
    default: bool,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Soft boolean parsing matching ``bot.env_utils.env_bool``."""
    raw = _resolve_env(env).get(name)
    if raw is None:
        return default
    return raw.lower() == 'true'


def env_str(
    name: str,
    default: str = '',
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Read a string environment variable with a default."""
    value = _resolve_env(env).get(name)
    if value is None:
        return default
    return value


def _parse_numeric_env(
    name: str,
    default: Any,
    cast: Callable[[str], Any],
    *,
    minimum: int | float | None = None,
    strict: bool = False,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Parse a numeric env var.

    When ``strict=False`` (default, matching historical ``bot/__main__.py``),
    logs a warning and falls back to ``default`` on malformed input.
    When ``strict=True``, raises ``ValueError`` with a clear message.
    """
    raw = _resolve_env(env).get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    if stripped == '':
        return default
    try:
        value = cast(stripped)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
        if minimum is not None and value < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
        return value
    except (TypeError, ValueError) as exc:
        if strict:
            type_label = getattr(cast, '__name__', 'number')
            detail = str(exc) if str(exc).startswith(f'{name} ') else f'{name} must be a valid {type_label}'
            raise ValueError(detail) from exc
        logging.warning(
            'Invalid %s value_shape=%s; falling back to default %s',
            name, log_value_shape(stripped, key='value'), default,
        )
        return default


def env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    strict: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Parse an integer environment variable."""
    return int(
        _parse_numeric_env(
            name, default, int, minimum=minimum, strict=strict, env=env,
        )
    )


def env_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    strict: bool = False,
    env: Mapping[str, str] | None = None,
) -> float:
    """Parse a finite float environment variable."""
    return float(
        _parse_numeric_env(
            name, default, float, minimum=minimum, strict=strict, env=env,
        )
    )


def _parse_numeric_list_env(
    name: str,
    default: Sequence[Any],
    cast: Callable[[str], Any] = float,
    *,
    env: Mapping[str, str] | None = None,
) -> list[Any]:
    raw = _resolve_env(env).get(name)
    if raw is None or raw == '':
        return list(default)
    values = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        try:
            value = cast(item)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError
            values.append(value)
        except (TypeError, ValueError):
            logging.warning(
                'Invalid %s item_shape=%s; falling back to default %s',
                name, log_value_shape(item, key='value'), default,
            )
            return list(default)
    return values or list(default)


def parse_telegram_rich_mode_env(
    name: str = 'TELEGRAM_RICH_MESSAGES',
    default: str = 'auto',
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    value = _resolve_env(env).get(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in ('auto', 'required', 'off'):
        return normalized
    if normalized in ('1', 'true', 'yes', 'on'):
        return 'required'
    if normalized in ('0', 'false', 'no', 'off'):
        return 'off'

    raise ValueError(f'{name} must be one of auto, required, or off')


def parse_semicolon_list_env(
    name: str,
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    raw = _resolve_env(env).get(name, '')
    return [item.strip() for item in raw.split(';') if item.strip()]


def parse_model_list_env(
    name: str,
    *,
    required: bool = False,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    raw = _resolve_env(env).get(name, '')
    models = [model.strip() for model in raw.split(',') if model.strip()]
    if required and not models:
        raise ValueError(f'{name} must contain at least one model')
    return models


def first_model_env(
    name: str,
    *,
    required: bool = False,
    env: Mapping[str, str] | None = None,
) -> str:
    models = parse_model_list_env(name, required=required, env=env)
    return models[0] if models else ''


def parse_model_context_windows_env(
    name: str = 'MODEL_CONTEXT_WINDOWS',
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, int]:
    raw = _resolve_env(env).get(name, '')
    windows: dict[str, int] = {}
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        model, sep, value = item.partition('=')
        model = model.strip()
        value = value.strip()
        if not sep or not model or not value:
            logging.warning(
                'Skipping invalid %s entry_shape=%s',
                name,
                log_value_shape(item, key='value'),
            )
            continue
        try:
            window = int(value)
        except ValueError:
            logging.warning(
                'Skipping invalid %s value for %s value_shape=%s',
                name,
                model,
                log_value_shape(value, key='value'),
            )
            continue
        if window <= 0:
            logging.warning(
                'Skipping non-positive %s value for %s value_shape=%s',
                name,
                model,
                log_value_shape(value, key='value'),
            )
            continue
        windows[model] = window
    return windows


def validate_telegram_base_url(value: str) -> str:
    if not value:
        return ''

    parsed = urlparse(value)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('TELEGRAM_BASE_URL must be an absolute http(s) URL')

    return value


def _shallow_dataclass_dict(instance: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for f in dataclasses.fields(instance):
        val = getattr(instance, f.name)
        if isinstance(val, list):
            result[f.name] = list(val)
        elif isinstance(val, dict):
            result[f.name] = dict(val)
        else:
            result[f.name] = val
    return result


@dataclass
class SharedConfig:
    """Configuration shared between OpenAIHelper and ChatGPTTelegramBot."""

    openai_base: str = ''
    api_key: str = ''
    telegram_rich_messages: str = 'auto'
    telegram_rich_drafts: bool = True
    stream: bool = True
    bot_language: str = 'en'
    max_sessions: int = 5
    assemblyai_api_key: str = ''
    tts_model: str = ''
    tts_response_format: str = 'wav'
    data_dir: str = ''
    output_dir: str = ''
    plots_dir: str = ''


@dataclass
class OpenAIConfig:
    """OpenAIHelper-specific configuration (merged with SharedConfig)."""

    show_usage: bool = False
    stream_include_usage: bool = False
    proxy: str | None = None
    proxy_web: str | None = None
    max_history_size: int = 15
    max_conversation_age_minutes: int = 180
    assistant_prompt: str = 'You are a helpful assistant.'
    max_tokens: int = 4096
    model_context_windows: dict[str, int] = field(default_factory=dict)
    output_max_tokens: int = MAX_OUTPUT_TOKENS
    n_choices: int = 1
    temperature: float = 1.0
    image_model: str = ''
    image_quality: str = 'standard'
    image_style: str = 'vivid'
    image_size: str = '512x512'
    auto_chat_modes: bool = False
    model: str = ''
    model_choices: list[str] = field(default_factory=list)
    enable_functions: bool = True
    functions_max_consecutive_calls: int = 10
    tool_loop_meter_enabled: bool = True
    tool_loop_compact_threshold_tokens: int = 28000
    tool_loop_compact_keep_recent_rounds: int = 2
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    show_plugins_used: bool = False
    whisper_prompt: str = ''
    vision_model: str = ''
    enable_vision_follow_up_questions: bool = True
    vision_prompt: str = 'What is in this image'
    vision_detail: str = 'auto'
    vision_max_tokens: int = 1000
    tts_voice: str = 'kseniya'
    transcription_model: str = ''
    big_model_to_use: str = ''
    light_model: str = ''
    summary_enabled: bool = True
    summary_model: str = ''
    summary_max_tokens: int = 1500
    summary_timeout_seconds: float = 45.0
    summary_background_enabled: bool = True
    summary_background_threshold: float = 0.8
    summary_min_messages_between_runs: int = 6
    summary_target_keep_ratio: float = 0.5
    summary_deterministic_max_chars: int = 4000
    summary_deterministic_tail_chars: int = 500
    session_name_timeout_seconds: float = 20.0
    auto_chat_mode_timeout_seconds: float = 10.0
    web_research_depth_timeout_seconds: float = 10.0
    tool_router_enabled: bool = True
    tool_router_model: str = ''
    tool_router_threshold: float = 0.35
    tool_router_min_plugins: int = 15
    steering_router_enabled: bool = True
    steering_router_model: str = ''
    steering_router_timeout_seconds: float = 4.0
    session_log_enabled: bool = False
    session_log_dir: str = './log'
    session_log_max_bytes: int = 10 * 1024 * 1024
    session_log_retention_days: int = 30
    session_log_otel_endpoint: str = ''
    session_log_otel_service_name: str = 'chatgpt-telegram-bot'
    session_log_otel_insecure: bool = True


@dataclass
class TelegramConfig:
    """ChatGPTTelegramBot-specific configuration (merged with SharedConfig)."""

    token: str = ''
    messenger: str = 'telegram'
    credits_api_url: str = DEFAULT_CREDITS_API_URL
    telegram_local_mode: bool = True
    telegram_base_url: str = DEFAULT_TELEGRAM_BASE_URL
    admin_user_ids: str = '-'
    allowed_user_ids: str = '*'
    allow_group_members_via_authorized_user: bool = True
    enable_quoting: bool = True
    enable_image_generation: bool = True
    enable_transcription: bool = True
    enable_vision: bool = True
    enable_tts_generation: bool = True
    budget_period: str = 'monthly'
    user_budgets: str = '*'
    guest_budget: float = 100.0
    proxy: str | None = None
    voice_reply_transcript: bool = False
    voice_reply_prompts: list[str] = field(default_factory=list)
    ignore_group_transcriptions: bool = True
    ignore_group_vision: bool = True
    group_trigger_keyword: str = ''
    token_price: float = 0.002
    model_token_prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    image_prices: list[float] = field(default_factory=lambda: [0.016, 0.018, 0.02])
    vision_token_price: float = 0.01
    image_receive_mode: str = 'photo'
    tts_prices: list[float] = field(default_factory=lambda: [0.015, 0.030])
    transcription_price: float = 0.006
    telegram_download_bot_id: str = ''
    telegram_download_dir: str = 'media'
    retention_cleanup_interval_seconds: int = 3600
    tool_call_event_retention_days: int = 30
    image_retention_days: int = 7
    usage_retention_days: int = 30


@dataclass
class BotRuntimeConfig:
    """Complete typed runtime configuration for bot startup."""

    shared: SharedConfig
    openai: OpenAIConfig
    telegram: TelegramConfig
    plugins: list[str] = field(default_factory=list)
    functions_available: bool = True

    def to_dicts(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(openai_config, telegram_config)`` dicts for runtime consumers."""
        shared_dict = _shallow_dataclass_dict(self.shared)
        openai_dict = {**shared_dict, **_shallow_dataclass_dict(self.openai)}
        telegram_dict = {**shared_dict, **_shallow_dataclass_dict(self.telegram)}
        return openai_dict, telegram_dict


def messenger_name(env: Mapping[str, str]) -> str:
    return (env.get('MESSENGER') or '').strip().lower() or 'telegram'


def _summary_background_threshold(env: Mapping[str, str]) -> float:
    value = env_float('SUMMARY_BACKGROUND_THRESHOLD', 0.8, strict=True, env=env)
    if not 0 < value <= 1:
        raise ValueError('SUMMARY_BACKGROUND_THRESHOLD must be in (0, 1]')
    return value


def missing_required_env(env: Mapping[str, str]) -> list[str]:
    # Токен Telegram не нужен, если вместо него подключён другой интерфейс
    required = ['TELEGRAM_BOT_TOKEN'] if messenger_name(env) == 'telegram' else []
    return [key for key in (*required, 'OPENAI_API_KEY') if env.get(key) is None]


def load_runtime_config(
    env: Mapping[str, str] | None = None,
    *,
    are_functions_available_fn: Callable[..., bool] | None = None,
    default_max_tokens_fn: Callable[..., int] | None = None,
) -> BotRuntimeConfig:
    """Parse and validate all runtime configuration from ``env`` (default ``os.environ``)."""
    source = _resolve_env(env)

    missing = missing_required_env(source)
    if missing:
        raise ValueError(f'Missing required environment variables: {", ".join(missing)}')

    if are_functions_available_fn is None or default_max_tokens_fn is None:
        from .openai_helper import are_functions_available, default_max_tokens
        fn_available_check = are_functions_available if are_functions_available_fn is None else are_functions_available_fn
        max_tokens_lookup = default_max_tokens if default_max_tokens_fn is None else default_max_tokens_fn
    else:
        fn_available_check = are_functions_available_fn
        max_tokens_lookup = default_max_tokens_fn

    model_choices = parse_model_list_env('OPENAI_MODEL', required=True, env=source)
    model = model_choices[0]
    functions_available = fn_available_check(model=model)
    model_context_windows = parse_model_context_windows_env(env=source)
    max_tokens_default = model_context_windows.get(model, max_tokens_lookup(model=model))
    api_key = source['OPENAI_API_KEY']
    bot_language = configured_language(env_str('BOT_LANGUAGE', 'auto', env=source))
    max_sessions = env_int('MAX_SESSIONS', 5, env=source)
    telegram_rich_messages = parse_telegram_rich_mode_env(env=source)
    telegram_rich_drafts = parse_bool_env('TELEGRAM_RICH_DRAFTS', True, env=source)

    if source.get('GUEST_BUDGET') is None:
        guest_budget_default = env_float('MONTHLY_GUEST_BUDGET', 100.0, env=source)
    else:
        guest_budget_default = 100.0

    proxy_env = source.get('PROXY', None)

    shared = SharedConfig(
        openai_base=env_str('OPENAI_BASE_URL', '', env=source),
        api_key=api_key,
        telegram_rich_messages=telegram_rich_messages,
        telegram_rich_drafts=telegram_rich_drafts,
        stream=_env_bool_soft('STREAM', True, env=source),
        bot_language=bot_language,
        max_sessions=max_sessions,
        assemblyai_api_key=env_str('ASSEMBLYAI_API_KEY', '', env=source),
        tts_model=first_model_env('TTS_MODEL', env=source),
        tts_response_format=env_str('TTS_RESPONSE_FORMAT', 'wav', env=source),
        data_dir=env_str('BOT_DATA_DIR', '', env=source),
        output_dir=env_str('BOT_OUTPUT_DIR', '', env=source),
        plots_dir=env_str('BOT_PLOTS_DIR', '', env=source),
    )

    openai_cfg = OpenAIConfig(
        show_usage=_env_bool_soft('SHOW_USAGE', False, env=source),
        stream_include_usage=_env_bool_soft('STREAM_INCLUDE_USAGE', False, env=source),
        proxy=proxy_env or source.get('OPENAI_PROXY', None),
        proxy_web=source.get('PROXY_WEB', None),
        max_history_size=env_int('MAX_HISTORY_SIZE', 15, env=source),
        max_conversation_age_minutes=env_int('MAX_CONVERSATION_AGE_MINUTES', 180, env=source),
        assistant_prompt=env_str('ASSISTANT_PROMPT', 'You are a helpful assistant.', env=source),
        max_tokens=env_int('MAX_TOKENS', max_tokens_default, env=source),
        model_context_windows=model_context_windows,
        output_max_tokens=env_int('OUTPUT_MAX_TOKENS', MAX_OUTPUT_TOKENS, env=source),
        n_choices=env_int('N_CHOICES', 1, env=source),
        temperature=env_float('TEMPERATURE', 1.0, env=source),
        image_model=first_model_env('IMAGE_MODEL', env=source),
        image_quality=env_str('IMAGE_QUALITY', 'standard', env=source),
        image_style=env_str('IMAGE_STYLE', 'vivid', env=source),
        image_size=env_str('IMAGE_SIZE', '512x512', env=source),
        auto_chat_modes=_env_bool_soft('AUTO_CHAT_MODES', False, env=source),
        model=model,
        model_choices=model_choices,
        enable_functions=_env_bool_soft('ENABLE_FUNCTIONS', functions_available, env=source),
        functions_max_consecutive_calls=env_int('FUNCTIONS_MAX_CONSECUTIVE_CALLS', 10, env=source),
        tool_loop_meter_enabled=parse_bool_env('TOOL_LOOP_METER_ENABLED', True, env=source),
        tool_loop_compact_threshold_tokens=env_int('TOOL_LOOP_COMPACT_THRESHOLD_TOKENS', 28000, minimum=0, env=source),
        tool_loop_compact_keep_recent_rounds=env_int('TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS', 2, minimum=0, env=source),
        presence_penalty=env_float('PRESENCE_PENALTY', 0.0, env=source),
        frequency_penalty=env_float('FREQUENCY_PENALTY', 0.0, env=source),
        show_plugins_used=_env_bool_soft('SHOW_PLUGINS_USED', False, env=source),
        whisper_prompt=env_str('WHISPER_PROMPT', '', env=source),
        vision_model=first_model_env('VISION_MODEL', env=source),
        enable_vision_follow_up_questions=_env_bool_soft('ENABLE_VISION_FOLLOW_UP_QUESTIONS', True, env=source),
        vision_prompt=env_str('VISION_PROMPT', 'What is in this image', env=source),
        vision_detail=env_str('VISION_DETAIL', 'auto', env=source),
        vision_max_tokens=env_int('VISION_MAX_TOKENS', 1000, env=source),
        tts_voice=env_str('TTS_VOICE', 'kseniya', env=source).lower(),
        transcription_model=first_model_env('TRANSCRIPTION_MODEL', env=source),
        big_model_to_use=first_model_env('BIG_MODEL_TO_USE', env=source),
        light_model=first_model_env('LIGHT_MODEL', env=source),
        summary_enabled=parse_bool_env('SUMMARY_ENABLED', True, env=source),
        summary_model=env_str('SUMMARY_MODEL', '', env=source),
        summary_max_tokens=env_int('SUMMARY_MAX_TOKENS', 1500, env=source),
        summary_timeout_seconds=env_float('SUMMARY_TIMEOUT_SECONDS', 45.0, env=source),
        summary_background_enabled=parse_bool_env('SUMMARY_BACKGROUND_ENABLED', True, env=source),
        summary_background_threshold=_summary_background_threshold(source),
        summary_min_messages_between_runs=env_int('SUMMARY_MIN_MESSAGES_BETWEEN_RUNS', 6, env=source),
        summary_target_keep_ratio=env_float('SUMMARY_TARGET_KEEP_RATIO', 0.5, env=source),
        summary_deterministic_max_chars=env_int('SUMMARY_DETERMINISTIC_MAX_CHARS', 4000, env=source),
        summary_deterministic_tail_chars=env_int('SUMMARY_DETERMINISTIC_TAIL_CHARS', 500, env=source),
        session_name_timeout_seconds=env_float('SESSION_NAME_TIMEOUT_SECONDS', 20.0, env=source),
        auto_chat_mode_timeout_seconds=env_float(
            'AUTO_CHAT_MODE_TIMEOUT_SECONDS', 10.0, minimum=0.1, env=source,
        ),
        web_research_depth_timeout_seconds=env_float(
            'WEB_RESEARCH_DEPTH_TIMEOUT_SECONDS', 10.0, minimum=0.1, env=source,
        ),
        tool_router_enabled=_env_bool_soft('TOOL_ROUTER_ENABLED', True, env=source),
        tool_router_model=env_str('TOOL_ROUTER_MODEL', '', env=source),
        tool_router_threshold=env_float('TOOL_ROUTER_THRESHOLD', 0.35, minimum=0.0, env=source),
        tool_router_min_plugins=env_int('TOOL_ROUTER_MIN_PLUGINS', 15, minimum=1, env=source),
        steering_router_enabled=parse_bool_env('STEERING_ROUTER_ENABLED', True, env=source),
        steering_router_model=env_str('STEERING_ROUTER_MODEL', '', env=source),
        steering_router_timeout_seconds=env_float('STEERING_ROUTER_TIMEOUT_SECONDS', 4.0, minimum=0.1, env=source),
        session_log_enabled=_env_bool_soft('SESSION_LOG_ENABLED', False, env=source),
        session_log_dir=env_str('SESSION_LOG_DIR', './log', env=source),
        session_log_max_bytes=env_int('SESSION_LOG_MAX_BYTES', 10 * 1024 * 1024, minimum=0, env=source),
        session_log_retention_days=env_int('SESSION_LOG_RETENTION_DAYS', 30, minimum=0, env=source),
        session_log_otel_endpoint=env_str('SESSION_LOG_OTEL_ENDPOINT', '', env=source),
        session_log_otel_service_name=env_str(
            'SESSION_LOG_OTEL_SERVICE_NAME', 'chatgpt-telegram-bot', env=source,
        ),
        session_log_otel_insecure=parse_bool_env('SESSION_LOG_OTEL_INSECURE', True, env=source),
    )

    if source.get('MONTHLY_USER_BUDGETS') is not None:
        logging.warning(
            'The environment variable MONTHLY_USER_BUDGETS is deprecated. '
            'Please use USER_BUDGETS with BUDGET_PERIOD instead.'
        )
    if source.get('MONTHLY_GUEST_BUDGET') is not None:
        logging.warning(
            'The environment variable MONTHLY_GUEST_BUDGET is deprecated. '
            'Please use GUEST_BUDGET with BUDGET_PERIOD instead.'
        )

    telegram_local_mode = parse_bool_env('TELEGRAM_LOCAL_MODE', True, env=source)
    telegram_base_url = source.get(
        'TELEGRAM_BASE_URL',
        DEFAULT_TELEGRAM_BASE_URL if telegram_local_mode else '',
    )
    telegram_base_url = validate_telegram_base_url(telegram_base_url)

    telegram_cfg = TelegramConfig(
        token=source.get('TELEGRAM_BOT_TOKEN', ''),
        messenger=messenger_name(source),
        credits_api_url=env_str('CREDITS_API_URL', '', env=source).strip() or DEFAULT_CREDITS_API_URL,
        telegram_local_mode=telegram_local_mode,
        telegram_base_url=telegram_base_url,
        admin_user_ids=env_str('ADMIN_USER_IDS', '-', env=source),
        allowed_user_ids=env_str('ALLOWED_TELEGRAM_USER_IDS', '*', env=source),
        allow_group_members_via_authorized_user=_env_bool_soft(
            'ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER', True, env=source,
        ),
        enable_quoting=_env_bool_soft('ENABLE_QUOTING', True, env=source),
        enable_image_generation=_env_bool_soft('ENABLE_IMAGE_GENERATION', True, env=source),
        enable_transcription=_env_bool_soft('ENABLE_TRANSCRIPTION', True, env=source),
        enable_vision=_env_bool_soft('ENABLE_VISION', True, env=source),
        enable_tts_generation=_env_bool_soft('ENABLE_TTS_GENERATION', True, env=source),
        budget_period=env_str('BUDGET_PERIOD', 'monthly', env=source).lower(),
        user_budgets=source.get('USER_BUDGETS', source.get('MONTHLY_USER_BUDGETS', '*')),
        guest_budget=env_float('GUEST_BUDGET', guest_budget_default, env=source),
        proxy=proxy_env or source.get('TELEGRAM_PROXY', None),
        voice_reply_transcript=_env_bool_soft('VOICE_REPLY_WITH_TRANSCRIPT_ONLY', False, env=source),
        voice_reply_prompts=parse_semicolon_list_env('VOICE_REPLY_PROMPTS', env=source),
        ignore_group_transcriptions=_env_bool_soft('IGNORE_GROUP_TRANSCRIPTIONS', True, env=source),
        ignore_group_vision=_env_bool_soft('IGNORE_GROUP_VISION', True, env=source),
        group_trigger_keyword=env_str('GROUP_TRIGGER_KEYWORD', '', env=source),
        token_price=env_float('TOKEN_PRICE', 0.002, env=source),
        model_token_prices=load_model_token_prices(env_str('MODEL_TOKEN_PRICES', '', env=source)),
        image_prices=_parse_numeric_list_env('IMAGE_PRICES', [0.016, 0.018, 0.02], float, env=source),
        vision_token_price=env_float('VISION_TOKEN_PRICE', 0.01, env=source),
        image_receive_mode=env_str('IMAGE_FORMAT', 'photo', env=source),
        tts_prices=_parse_numeric_list_env('TTS_PRICES', [0.015, 0.030], float, env=source),
        transcription_price=env_float('TRANSCRIPTION_PRICE', 0.006, env=source),
        telegram_download_bot_id=env_str('TELEGRAM_DOWNLOAD_BOT_ID', '', env=source),
        telegram_download_dir=env_str('TELEGRAM_DOWNLOAD_DIR', 'media', env=source),
        retention_cleanup_interval_seconds=env_int(
            'RETENTION_CLEANUP_INTERVAL_SECONDS', 3600, minimum=0, env=source,
        ),
        tool_call_event_retention_days=env_int(
            'TOOL_CALL_EVENT_RETENTION_DAYS', 30, minimum=0, env=source,
        ),
        image_retention_days=env_int('IMAGE_RETENTION_DAYS', 7, minimum=0, env=source),
        usage_retention_days=env_int('USAGE_RETENTION_DAYS', 30, minimum=0, env=source),
    )

    plugins = [p.strip() for p in env_str('PLUGINS', '', env=source).split(',') if p.strip()]

    return BotRuntimeConfig(
        shared=shared,
        openai=openai_cfg,
        telegram=telegram_cfg,
        plugins=plugins,
        functions_available=functions_available,
    )
