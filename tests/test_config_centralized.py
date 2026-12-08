"""Tests for centralized typed configuration in ``bot.config``."""
from __future__ import annotations

import logging

import pytest

from bot.config import (
    DEFAULT_TELEGRAM_BASE_URL,
    BotRuntimeConfig,
    OpenAIConfig,
    SharedConfig,
    TelegramConfig,
    env_float,
    env_int,
    env_str,
    load_runtime_config,
    parse_bool_env,
    parse_model_list_env,
    parse_telegram_rich_mode_env,
    validate_telegram_base_url,
)


def _minimal_env(**overrides: str) -> dict[str, str]:
    base = {
        'TELEGRAM_BOT_TOKEN': '123456:test-token',
        'OPENAI_API_KEY': 'sk-test-key',
        'OPENAI_MODEL': 'llmgateway/high',
    }
    base.update(overrides)
    return base


class TestParseBoolEnv:
    @pytest.mark.parametrize('raw', ['1', 'true', 'TRUE', 'True', 'yes', 'YES', 'y', 'on', '  On  '])
    def test_truthy_values(self, raw: str) -> None:
        assert parse_bool_env('FLAG', False, env={'FLAG': raw}) is True

    @pytest.mark.parametrize('raw', ['0', 'false', 'FALSE', 'False', 'no', 'NO', 'n', 'off', '  Off  '])
    def test_falsy_values(self, raw: str) -> None:
        assert parse_bool_env('FLAG', True, env={'FLAG': raw}) is False

    def test_unset_returns_default(self) -> None:
        assert parse_bool_env('FLAG', True, env={}) is True
        assert parse_bool_env('FLAG', False, env={}) is False

    @pytest.mark.parametrize('raw', ['', 'maybe', '2', 'truthy'])
    def test_invalid_raises_value_error(self, raw: str) -> None:
        with pytest.raises(ValueError, match='FLAG must be a boolean value'):
            parse_bool_env('FLAG', False, env={'FLAG': raw})


class TestNumericAndStrHelpers:
    def test_env_str_default_and_value(self) -> None:
        assert env_str('MISSING', 'fallback', env={}) == 'fallback'
        assert env_str('PRESENT', 'fallback', env={'PRESENT': 'hello'}) == 'hello'

    def test_env_int_valid_and_defaults(self) -> None:
        assert env_int('COUNT', 7, env={}) == 7
        assert env_int('COUNT', 7, env={'COUNT': '   '}) == 7
        assert env_int('COUNT', 7, env={'COUNT': ' 42 '}) == 42

    def test_env_int_invalid_strict_raises(self) -> None:
        with pytest.raises(ValueError, match='COUNT must be a valid int'):
            env_int('COUNT', 7, strict=True, env={'COUNT': 'abc'})
        with pytest.raises(ValueError, match='COUNT must be >= 1'):
            env_int('COUNT', 7, minimum=1, strict=True, env={'COUNT': '0'})

    def test_env_int_invalid_non_strict_warns_and_falls_back(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert env_int('COUNT', 7, env={'COUNT': 'not-an-int'}) == 7
            assert env_int('COUNT', 7, minimum=1, env={'COUNT': '0'}) == 7
        assert 'Invalid COUNT' in caplog.text

    def test_env_float_valid_and_defaults(self) -> None:
        assert env_float('RATE', 1.5, env={}) == 1.5
        assert env_float('RATE', 1.5, env={'RATE': ''}) == 1.5
        assert env_float('RATE', 1.5, env={'RATE': '0.25'}) == 0.25

    @pytest.mark.parametrize('raw', ['abc', 'nan', 'inf', '-inf'])
    def test_env_float_invalid_strict_raises(self, raw: str) -> None:
        with pytest.raises(ValueError, match='RATE'):
            env_float('RATE', 1.0, strict=True, env={'RATE': raw})

    def test_env_float_below_minimum_strict_raises(self) -> None:
        with pytest.raises(ValueError, match='RATE must be >= 0.1'):
            env_float('RATE', 1.0, minimum=0.1, strict=True, env={'RATE': '0.05'})

    def test_env_float_invalid_non_strict_falls_back(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert env_float('RATE', 1.5, env={'RATE': 'nan'}) == 1.5
        assert 'Invalid RATE' in caplog.text

    def test_parse_telegram_rich_mode_env(self) -> None:
        assert parse_telegram_rich_mode_env(env={}) == 'auto'
        assert parse_telegram_rich_mode_env(env={'TELEGRAM_RICH_MESSAGES': 'required'}) == 'required'
        assert parse_telegram_rich_mode_env(env={'TELEGRAM_RICH_MESSAGES': 'true'}) == 'required'
        assert parse_telegram_rich_mode_env(env={'TELEGRAM_RICH_MESSAGES': '0'}) == 'off'
        with pytest.raises(ValueError, match='TELEGRAM_RICH_MESSAGES'):
            parse_telegram_rich_mode_env(env={'TELEGRAM_RICH_MESSAGES': 'bogus'})

    def test_validate_telegram_base_url(self) -> None:
        assert validate_telegram_base_url('') == ''
        assert validate_telegram_base_url('https://api.example.com/bot') == 'https://api.example.com/bot'
        with pytest.raises(ValueError, match='TELEGRAM_BASE_URL'):
            validate_telegram_base_url('ftp://bad.example.com')

    def test_parse_model_list_env_required(self) -> None:
        assert parse_model_list_env('OPENAI_MODEL', required=True, env={'OPENAI_MODEL': 'a, b'}) == ['a', 'b']
        with pytest.raises(ValueError, match='OPENAI_MODEL must contain at least one model'):
            parse_model_list_env('OPENAI_MODEL', required=True, env={'OPENAI_MODEL': ' , '})


class TestLoadRuntimeConfig:
    def test_minimal_env_produces_valid_typed_config_and_dicts(self) -> None:
        runtime = load_runtime_config(
            env=_minimal_env(),
            are_functions_available_fn=lambda model: True,
            default_max_tokens_fn=lambda model: 4096,
        )

        assert isinstance(runtime, BotRuntimeConfig)
        assert isinstance(runtime.shared, SharedConfig)
        assert isinstance(runtime.openai, OpenAIConfig)
        assert isinstance(runtime.telegram, TelegramConfig)
        assert runtime.plugins == []
        assert runtime.functions_available is True

        openai_cfg, telegram_cfg = runtime.to_dicts()

        # Shared fields present in both dicts
        assert openai_cfg['api_key'] == 'sk-test-key'
        assert telegram_cfg['api_key'] == 'sk-test-key'
        assert openai_cfg['max_sessions'] == 5
        assert telegram_cfg['max_sessions'] == 5
        assert openai_cfg['stream'] is True
        assert telegram_cfg['stream'] is True
        assert openai_cfg['telegram_rich_messages'] == 'auto'
        assert telegram_cfg['telegram_rich_drafts'] is True

        # OpenAI defaults
        assert openai_cfg['model'] == 'llmgateway/high'
        assert openai_cfg['model_choices'] == ['llmgateway/high']
        assert openai_cfg['max_tokens'] == 4096
        assert openai_cfg['max_history_size'] == 15
        assert openai_cfg['max_conversation_age_minutes'] == 180
        assert openai_cfg['temperature'] == 1.0
        assert openai_cfg['enable_functions'] is True
        assert openai_cfg['functions_max_consecutive_calls'] == 10
        assert openai_cfg['tool_loop_compact_threshold_tokens'] == 28000
        assert openai_cfg['tool_loop_compact_keep_recent_rounds'] == 2
        assert openai_cfg['summary_enabled'] is True
        assert openai_cfg['tool_router_enabled'] is True
        assert openai_cfg['tool_router_threshold'] == 0.35
        assert openai_cfg['tool_router_min_plugins'] == 15
        assert openai_cfg['session_log_enabled'] is False
        assert openai_cfg['session_log_otel_insecure'] is True

        # Telegram defaults
        assert telegram_cfg['token'] == '123456:test-token'
        assert telegram_cfg['telegram_local_mode'] is True
        assert telegram_cfg['telegram_base_url'] == DEFAULT_TELEGRAM_BASE_URL
        assert telegram_cfg['admin_user_ids'] == '-'
        assert telegram_cfg['allowed_user_ids'] == '*'
        assert telegram_cfg['allow_group_members_via_authorized_user'] is True
        assert telegram_cfg['budget_period'] == 'monthly'
        assert telegram_cfg['guest_budget'] == 100.0
        assert telegram_cfg['image_prices'] == [0.016, 0.018, 0.02]
        assert telegram_cfg['tts_prices'] == [0.015, 0.030]
        assert telegram_cfg['retention_cleanup_interval_seconds'] == 3600

    def test_missing_required_vars_raises(self) -> None:
        with pytest.raises(ValueError, match='TELEGRAM_BOT_TOKEN'):
            load_runtime_config(env={'OPENAI_API_KEY': 'k', 'OPENAI_MODEL': 'm'})
        with pytest.raises(ValueError, match='OPENAI_API_KEY'):
            load_runtime_config(env={'TELEGRAM_BOT_TOKEN': 't', 'OPENAI_MODEL': 'm'})
        with pytest.raises(ValueError, match='OPENAI_MODEL'):
            load_runtime_config(env={'TELEGRAM_BOT_TOKEN': 't', 'OPENAI_API_KEY': 'k'})

    def test_custom_overrides_and_shallow_copy_isolation(self) -> None:
        env = _minimal_env(
            OPENAI_MODEL='model-a, model-b',
            MODEL_CONTEXT_WINDOWS='model-a=32000',
            TELEGRAM_LOCAL_MODE='false',
            PLUGINS='agent_tools, hindsight_memory',
            PROXY='http://proxy.local:8080',
            VOICE_REPLY_PROMPTS='a; b',
            TOOL_LOOP_COMPACT_THRESHOLD_TOKENS='0',
            TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS='4',
        )
        runtime = load_runtime_config(
            env=env,
            are_functions_available_fn=lambda model: True,
            default_max_tokens_fn=lambda model: 4096,
        )
        assert runtime.plugins == ['agent_tools', 'hindsight_memory']
        openai_cfg, telegram_cfg = runtime.to_dicts()
        assert openai_cfg['max_tokens'] == 32000
        assert openai_cfg['proxy'] == 'http://proxy.local:8080'
        assert openai_cfg['tool_loop_compact_threshold_tokens'] == 0
        assert openai_cfg['tool_loop_compact_keep_recent_rounds'] == 4
        assert telegram_cfg['proxy'] == 'http://proxy.local:8080'
        assert telegram_cfg['telegram_local_mode'] is False
        assert telegram_cfg['telegram_base_url'] == ''
        assert telegram_cfg['voice_reply_prompts'] == ['a', 'b']

        # Mutating returned lists does not mutate typed config
        openai_cfg['model_choices'].append('mutated')
        assert runtime.openai.model_choices == ['model-a', 'model-b']
