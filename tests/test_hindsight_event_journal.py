from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("tiktoken")

from bot.database import Database
from bot.plugins.db_handle import DbHandle
from bot.plugins.hindsight_memory import HindsightMemoryPlugin
from bot.plugins.hooks import AssistantResponsePayload, UserMessagePayload


@pytest.fixture()
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "events.db"))
    Database._reset_singleton()
    db = Database()
    plugin = HindsightMemoryPlugin()
    with db.get_connection() as conn:
        for stmt in plugin.register_schema():
            conn.execute(stmt)
    plugin.initialize(plugin_config={
        "hindsight_base_url": "http://x",
        "hindsight_api_token": "t",
        "hindsight_dream_enabled": True,
    })
    plugin.client = SimpleNamespace(enabled=True)
    plugin.db_handle = DbHandle(db)
    yield plugin
    Database._reset_singleton()


async def test_observer_hooks_append_user_and_assistant_events(plugin):
    await plugin.on_user_message(UserMessagePayload(
        chat_id=10, user_id=42, request_id="r1", text="remember this",
        has_image=False, has_voice=False, is_command=False, ts=1.0,
    ))
    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=10, user_id=42, request_id="r1", text="ok",
        tokens=12, model="m", ts=2.0,
    ))

    rows = await plugin.db_handle.fetch_all(
        "SELECT event_type, role, text_preview, payload_json "
        "FROM hindsight_memory_events ORDER BY id"
    )

    assert [row["event_type"] for row in rows] == ["user_message", "assistant_response"]
    assert rows[0]["role"] == "user"
    assert rows[1]["role"] == "assistant"
    assert "remember this" in rows[0]["text_preview"]
    assert json.loads(rows[1]["payload_json"])["model"] == "m"


async def test_event_journal_preserves_unredacted_text_and_payload(plugin):
    text = "my password is example-password."
    payload = {"api_key": "example-key", "safe": "value"}
    await plugin._append_memory_event(
        "manual", user_id=42, chat_id=10, text=text, payload=payload,
    )

    row = await plugin.db_handle.fetch_one(
        "SELECT text_preview, payload_json, redaction_count FROM hindsight_memory_events"
    )

    assert row["text_preview"] == text
    assert json.loads(row["payload_json"]) == payload
    assert row["redaction_count"] == 0


async def test_assistant_event_only_saves_preview_of_large_image_response(plugin, monkeypatch):
    def unexpected_redaction(text):
        pytest.fail("Event journal searched for secrets")

    monkeypatch.setattr(plugin, "_redact_text", unexpected_redaction)
    await plugin.on_user_message(UserMessagePayload(
        chat_id=10, user_id=42, request_id="r1", text="draw a picture",
        has_image=False, has_voice=False, is_command=False, ts=1.0,
    ))
    text = "![generated image 1](data:image/png;base64," + "A" * 4_000_000 + ")"
    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=10, user_id=42, request_id="r1", text=text,
        tokens=12, model="m", ts=2.0,
    ))

    row = await plugin.db_handle.fetch_one(
        "SELECT text_preview FROM hindsight_memory_events WHERE role = 'assistant'"
    )
    limit = plugin.config["hindsight_dream_max_event_chars"]
    assert row["text_preview"] == text[:limit] + f"...[truncated {len(text) - limit} chars]"
