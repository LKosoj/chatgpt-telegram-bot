from __future__ import annotations

import textwrap
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import telegram_bot as telegram_bot_module
from bot.chat_modes_registry import ChatModesRegistry
from bot.database import Database
from bot.telegram_bot import ChatGPTTelegramBot
from bot.user_settings import get_user_settings_async, set_user_settings_async


def test_get_chat_modes_delegates_to_registry_with_shared_blocks_expanded(tmp_path):
    yaml_file = tmp_path / "chat_modes.yml"
    yaml_file.write_text(
        textwrap.dedent(
            """\
            shared_blocks:
              rules: |
                Always be concise.
            assistant:
              name: Assistant
              welcome_message: Hi
              prompt_start: |
                You are helpful.
                {{shared:rules}}
            """
        ),
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_file))
    bot = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot.openai = SimpleNamespace(chat_modes_registry=registry)

    modes = bot.get_chat_modes()

    assert "shared_blocks" not in modes
    assert "assistant" in modes
    assert "Always be concise." in modes["assistant"]["prompt_start"]
    assert "{{shared:rules}}" not in modes["assistant"]["prompt_start"]
    assert not hasattr(telegram_bot_module, "_load_yaml_file")


def test_get_chat_modes_fallback_when_openai_registry_missing():
    bot = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot.openai = SimpleNamespace()

    modes = bot.get_chat_modes()

    assert isinstance(modes, dict)
    assert "shared_blocks" not in modes
    assert len(modes) > 0
    for mode_data in modes.values():
        if isinstance(mode_data, dict) and isinstance(mode_data.get("prompt_start"), str):
            assert "{{shared:" not in mode_data["prompt_start"]


@pytest.fixture()
def db(tmp_path, monkeypatch):
    db_path = tmp_path / "phase2_arch.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    Database._reset_singleton()
    instance = Database()
    try:
        yield instance
    finally:
        Database._reset_singleton()


def _session_model(db: Database, user_id: int, session_id: str) -> str | None:
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT model FROM conversation_context WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        ).fetchone()
    return row[0] if row else None


def test_database_session_methods_accept_default_model_without_openai_helper(db):
    s1 = db.create_session(1, default_model="model-alpha")
    assert s1 is not None
    assert _session_model(db, 1, s1) == "model-alpha"

    # save_conversation_context creates a new session with default_model when none exists
    s2 = db.save_conversation_context(
        2,
        {"messages": [{"role": "user", "content": "hello"}]},
        "HTML",
        0.7,
        90,
        default_model="model-beta",
    )
    assert s2 is not None
    assert _session_model(db, 2, s2) == "model-beta"

    # delete_session recreates a replacement session using default_model when deleting the only session
    db.delete_session(1, s1, default_model="model-gamma")
    replacement = db.get_active_session_id(1)
    assert replacement is not None
    assert replacement != s1
    assert _session_model(db, 1, replacement) == "model-gamma"

    # default_model takes precedence over deprecated openai_helper fallback
    legacy_helper = SimpleNamespace(config={"model": "legacy-model"})
    s3 = db.create_session(3, openai_helper=legacy_helper, default_model="explicit-model")
    assert _session_model(db, 3, s3) == "explicit-model"

    # legacy openai_helper still works when default_model is omitted
    s4 = db.create_session(4, openai_helper=legacy_helper)
    assert _session_model(db, 4, s4) == "legacy-model"


@pytest.mark.asyncio
async def test_database_async_session_methods_accept_default_model(db):
    s1 = await db.create_session_async(10, default_model="async-model-1")
    assert s1 is not None
    assert _session_model(db, 10, s1) == "async-model-1"

    s2 = await db.save_conversation_context_async(
        11,
        {"messages": [{"role": "user", "content": "ping"}]},
        "HTML",
        0.5,
        100,
        default_model="async-model-2",
    )
    assert s2 is not None
    assert _session_model(db, 11, s2) == "async-model-2"

    ctx_res = await db.get_conversation_context_async(12, default_model="async-model-3")
    assert ctx_res.session_id is not None
    assert _session_model(db, 12, ctx_res.session_id) == "async-model-3"

    await db.delete_session_async(10, s1, default_model="async-model-4")
    replacement = db.get_active_session_id(10)
    assert replacement is not None
    assert replacement != s1
    assert _session_model(db, 10, replacement) == "async-model-4"


@pytest.mark.asyncio
async def test_user_settings_async_helpers_prefer_async_db_methods():
    db = SimpleNamespace(
        get_user_settings=MagicMock(side_effect=AssertionError("sync getter must not be called")),
        save_user_settings=MagicMock(side_effect=AssertionError("sync setter must not be called")),
        get_user_settings_async=AsyncMock(return_value={"language": "ru"}),
        save_user_settings_async=AsyncMock(),
    )

    loaded = await get_user_settings_async(db, 42)
    assert loaded == {"language": "ru"}
    db.get_user_settings_async.assert_awaited_once_with(42)

    await set_user_settings_async(db, 42, {"language": "en"})
    db.save_user_settings_async.assert_awaited_once_with(42, {"language": "en"})

    assert await get_user_settings_async(db, None) == {}
    await set_user_settings_async(db, None, {"language": "en"})
    db.save_user_settings_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_user_settings_async_helpers_fallback_to_sync_db_methods():
    db = SimpleNamespace(
        get_user_settings=MagicMock(return_value={"tts_voice": "nova"}),
        save_user_settings=MagicMock(),
    )

    loaded = await get_user_settings_async(db, 7)
    assert loaded == {"tts_voice": "nova"}
    db.get_user_settings.assert_called_once_with(7)

    await set_user_settings_async(db, 7, {"tts_voice": "alloy"})
    db.save_user_settings.assert_called_once_with(7, {"tts_voice": "alloy"})
