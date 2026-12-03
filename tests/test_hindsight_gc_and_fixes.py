"""Tests for Hindsight memory GC, stale dream run recovery, burst-buffer dedup,
split-brain clear fix, callback error handling, and package structure (P6)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram.error import BadRequest, TelegramError

pytest.importorskip("tiktoken")

import bot.plugins.hindsight_memory as hindsight_pkg
from bot.database import Database
from bot.plugins.db_handle import DbHandle
from bot.plugins.hindsight_memory import (
    HINDSIGHT_DREAM_RUN_STALE_SECONDS,
    HINDSIGHT_GC_INTERVAL_SECONDS,
    HINDSIGHT_GC_TTL_DAYS,
    HindsightError,
    HindsightMemoryPlugin,
)
from bot.plugins.hooks import (
    AssistantResponsePayload,
    SessionBeforeDeletePayload,
    UserMessagePayload,
)


@pytest.fixture()
def db_plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "gc_test.db"))
    Database._reset_singleton()
    db = Database()
    plugin = HindsightMemoryPlugin()
    with db.get_connection() as conn:
        for stmt in plugin.register_schema():
            conn.execute(stmt)
    plugin.initialize(
        db=DbHandle(db),
        plugin_config={
            "hindsight_base_url": "http://x",
            "hindsight_api_token": "t",
            "hindsight_dream_enabled": True,
        },
    )
    plugin.client = SimpleNamespace(
        enabled=True,
        clear_bank=AsyncMock(return_value={"success": True}),
        stats=AsyncMock(return_value={"memory_count": 0}),
        list_memories=AsyncMock(return_value={"items": []}),
    )
    yield plugin, db
    Database._reset_singleton()


def test_package_structure_and_module_identity():
    assert HindsightMemoryPlugin.__module__ == "bot.plugins.hindsight_memory"
    assert hasattr(hindsight_pkg, "time")
    assert hasattr(hindsight_pkg, "should_send_text_as_file")
    assert hasattr(hindsight_pkg, "render_markdown_message_entities")
    assert hasattr(hindsight_pkg, "send_long_response_as_file")
    assert hasattr(hindsight_pkg, "message_text")
    assert HINDSIGHT_GC_INTERVAL_SECONDS == 3600
    assert HINDSIGHT_GC_TTL_DAYS == 30
    assert HINDSIGHT_DREAM_RUN_STALE_SECONDS == 1800


def test_gc_config_defaults_and_background_task():
    plugin = HindsightMemoryPlugin()
    plugin.initialize(plugin_config={
        "hindsight_base_url": "http://x",
        "hindsight_api_token": "t",
    })
    assert plugin.gc_enabled is True
    assert plugin.config["hindsight_gc_interval_seconds"] == 3600
    assert plugin.config["hindsight_gc_ttl_days"] == 30
    assert plugin.config["hindsight_dream_run_stale_seconds"] == 1800

    tasks = {t.name: t for t in plugin.get_background_tasks()}
    assert "memory_gc" in tasks
    assert tasks["memory_gc"].interval_seconds == 3600
    assert tasks["memory_gc"].coroutine_factory == plugin._gc_tick

    # Min interval clamped to 60s
    plugin.config["hindsight_gc_interval_seconds"] = 10
    tasks_clamped = {t.name: t for t in plugin.get_background_tasks()}
    assert tasks_clamped["memory_gc"].interval_seconds == 60

    # Disabled removes memory_gc task
    plugin.config["hindsight_gc_enabled"] = False
    assert plugin.gc_enabled is False
    assert "memory_gc" not in {t.name for t in plugin.get_background_tasks()}


@pytest.mark.asyncio
async def test_gc_cleans_expired_rows_and_recovers_stale_dream_runs(db_plugin):
    plugin, db = db_plugin
    with db.get_connection() as conn:
        # 1. Dream runs: stale processing (should recover), fresh processing (keep),
        #    old completed/done/failed (should delete), recent completed (keep)
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at)
            VALUES (1, 'processing', datetime(CURRENT_TIMESTAMP, '-3600 seconds'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at)
            VALUES (1, 'processing', datetime(CURRENT_TIMESTAMP, '-60 seconds'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at, completed_at)
            VALUES (1, 'completed', datetime(CURRENT_TIMESTAMP, '-40 days'), datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at, completed_at)
            VALUES (1, 'done', datetime(CURRENT_TIMESTAMP, '-40 days'), datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at, completed_at)
            VALUES (1, 'failed', datetime(CURRENT_TIMESTAMP, '-40 days'), datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at, completed_at)
            VALUES (1, 'completed', datetime(CURRENT_TIMESTAMP, '-5 days'), datetime(CURRENT_TIMESTAMP, '-5 days'))
            """
        )

        # 2. Finalize jobs: old done/failed (delete), recent done (keep), old pending (keep)
        conn.execute(
            """
            INSERT INTO hindsight_finalize_jobs (user_id, session_id, messages, status, updated_at)
            VALUES (1, 's-old-done', '{}', 'done', datetime(CURRENT_TIMESTAMP, '-35 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_finalize_jobs (user_id, session_id, messages, status, updated_at)
            VALUES (1, 's-old-fail', '{}', 'failed', datetime(CURRENT_TIMESTAMP, '-35 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_finalize_jobs (user_id, session_id, messages, status, updated_at)
            VALUES (1, 's-new-done', '{}', 'done', datetime(CURRENT_TIMESTAMP, '-5 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_finalize_jobs (user_id, session_id, messages, status, updated_at)
            VALUES (1, 's-old-pending', '{}', 'pending', datetime(CURRENT_TIMESTAMP, '-35 days'))
            """
        )

        # 3. Memory events: user 1 has last_event_id=10; user 2 has no dream state
        conn.execute(
            "INSERT INTO hindsight_dream_state (user_id, last_event_id) VALUES (1, 10)"
        )
        # id=5 <= 10 and old -> delete
        conn.execute(
            """
            INSERT INTO hindsight_memory_events (id, user_id, event_type, created_at)
            VALUES (5, 1, 'user_message', datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        # id=10 <= 10 and recent -> keep
        conn.execute(
            """
            INSERT INTO hindsight_memory_events (id, user_id, event_type, created_at)
            VALUES (10, 1, 'user_message', datetime(CURRENT_TIMESTAMP, '-5 days'))
            """
        )
        # id=11 > 10 and old -> keep (not yet processed by dream)
        conn.execute(
            """
            INSERT INTO hindsight_memory_events (id, user_id, event_type, created_at)
            VALUES (11, 1, 'user_message', datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        # user 2 without dream_state and old -> keep
        conn.execute(
            """
            INSERT INTO hindsight_memory_events (id, user_id, event_type, created_at)
            VALUES (20, 2, 'user_message', datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )

        # 4. Memory documents: old superseded/discarded -> delete; approved/candidate/recent -> keep
        conn.execute(
            """
            INSERT INTO hindsight_memory_documents
            (user_id, path, kind, status, content, content_hash, version, created_at)
            VALUES (1, 'profile/a.md', 'profile', 'superseded', 'old', 'h1', 1, datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_memory_documents
            (user_id, path, kind, status, content, content_hash, version, created_at, discarded_at)
            VALUES (1, 'profile/b.md', 'profile', 'discarded', 'old', 'h2', 1,
                    datetime(CURRENT_TIMESTAMP, '-40 days'), datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_memory_documents
            (user_id, path, kind, status, content, content_hash, version, created_at, discarded_at)
            VALUES (1, 'profile/c.md', 'profile', 'discarded', 'recent', 'h3', 1,
                    datetime(CURRENT_TIMESTAMP, '-40 days'), datetime(CURRENT_TIMESTAMP, '-5 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_memory_documents
            (user_id, path, kind, status, content, content_hash, version, created_at)
            VALUES (1, 'profile/d.md', 'profile', 'approved', 'keep', 'h4', 1, datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_memory_documents
            (user_id, path, kind, status, content, content_hash, version, created_at)
            VALUES (1, 'profile/e.md', 'profile', 'candidate', 'keep', 'h5', 1, datetime(CURRENT_TIMESTAMP, '-40 days'))
            """
        )

    await plugin._gc_tick(application=None)

    with db.get_connection() as conn:
        runs = conn.execute(
            "SELECT status, error, completed_at FROM hindsight_dream_runs ORDER BY id"
        ).fetchall()
        # 3 old runs deleted; remaining: recovered failed, fresh processing, recent completed
        assert len(runs) == 3
        assert runs[0]["status"] == "failed"
        assert runs[0]["error"] == "stale processing run recovered"
        assert runs[0]["completed_at"] is not None
        assert runs[1]["status"] == "processing"
        assert runs[2]["status"] == "completed"

        jobs = [
            r["session_id"]
            for r in conn.execute("SELECT session_id FROM hindsight_finalize_jobs ORDER BY id").fetchall()
        ]
        assert jobs == ["s-new-done", "s-old-pending"]

        event_ids = [
            r["id"]
            for r in conn.execute("SELECT id FROM hindsight_memory_events ORDER BY id").fetchall()
        ]
        assert event_ids == [10, 11, 20]

        doc_paths = [
            r["path"]
            for r in conn.execute("SELECT path FROM hindsight_memory_documents ORDER BY path").fetchall()
        ]
        assert doc_paths == ["profile/c.md", "profile/d.md", "profile/e.md"]


def test_startup_recovers_stale_dream_runs_and_handles_missing_table(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "startup.db"))
    Database._reset_singleton()
    db = Database()

    # 1. Before register_schema (table does not exist yet): must not raise
    plugin_before = HindsightMemoryPlugin()
    plugin_before.initialize(db=DbHandle(db), plugin_config={})

    # 2. Create schema and seed one stale + one fresh processing run
    with db.get_connection() as conn:
        for stmt in plugin_before.register_schema():
            conn.execute(stmt)
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at)
            VALUES (1, 'processing', datetime(CURRENT_TIMESTAMP, '-4000 seconds'))
            """
        )
        conn.execute(
            """
            INSERT INTO hindsight_dream_runs (user_id, status, created_at)
            VALUES (1, 'processing', datetime(CURRENT_TIMESTAMP, '-30 seconds'))
            """
        )

    plugin_after = HindsightMemoryPlugin()
    plugin_after.initialize(db=DbHandle(db), plugin_config={})

    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT status, error, completed_at FROM hindsight_dream_runs ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0]["status"] == "failed"
    assert rows[0]["error"] == "stale processing run recovered"
    assert rows[0]["completed_at"] is not None
    assert rows[1]["status"] == "processing"

    Database._reset_singleton()


@pytest.mark.asyncio
async def test_session_before_delete_discards_only_matching_live_buffer():
    plugin = HindsightMemoryPlugin()
    plugin.initialize(plugin_config={
        "hindsight_base_url": "http://x",
        "hindsight_api_token": "t",
        "hindsight_burst_max_turns": 100,
    })
    plugin.db_handle = SimpleNamespace(fetch_one=AsyncMock(return_value={"session_id": "s-1"}))
    plugin._db_run_sync = AsyncMock(return_value=True)

    # Populate live chat 7, live chat 8, and autonomous chat 7 for user 42
    await plugin.on_user_message(UserMessagePayload(
        chat_id=7, user_id=42, request_id="r1", text="hi",
        has_image=False, has_voice=False, is_command=False, ts=0.0,
    ))
    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=7, user_id=42, request_id="r1", text="hello",
        tokens=1, model="m", ts=0.0, autonomous=False,
    ))
    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=7, user_id=42, request_id="r2", text="cron",
        tokens=1, model="m", ts=0.0, autonomous=True,
    ))
    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=8, user_id=42, request_id="r3", text="other chat",
        tokens=1, model="m", ts=0.0, autonomous=False,
    ))

    # Delete session for chat_id=7 -> only (42, 7, False) is discarded
    await plugin.on_session_before_delete(SessionBeforeDeletePayload(
        user_id=42,
        session_id="s-1",
        messages=({"role": "user", "content": "hi"},),
        chat_id=7,
    ))
    assert (42, 7, False) not in plugin._turn_buffers
    assert (42, 7, True) in plugin._turn_buffers
    assert (42, 8, False) in plugin._turn_buffers
    assert plugin._db_run_sync.await_count == 1

    # Delete active session with chat_id=None -> discards remaining live (42, 8, False), keeps autonomous
    plugin.db_handle.fetch_one.return_value = {"session_id": "s-2"}
    await plugin.on_session_before_delete(SessionBeforeDeletePayload(
        user_id=42,
        session_id="s-2",
        messages=({"role": "user", "content": "other"},),
        chat_id=None,
    ))
    assert (42, 8, False) not in plugin._turn_buffers
    assert (42, 7, True) in plugin._turn_buffers
    assert plugin._db_run_sync.await_count == 2


@pytest.mark.asyncio
async def test_active_session_id_for_burst_uses_limit_1():
    plugin = HindsightMemoryPlugin()
    plugin.initialize(plugin_config={})
    fetch_one = AsyncMock(return_value={"session_id": "sess-1"})
    plugin.db_handle = SimpleNamespace(fetch_one=fetch_one)

    result = await plugin._active_session_id_for_burst(42)

    assert result == "sess-1"
    sql = fetch_one.call_args.args[0]
    assert "LIMIT 1" in sql.upper()


@pytest.mark.asyncio
async def test_clear_memory_failure_preserves_turn_buffers_and_local_db(db_plugin):
    plugin, db = db_plugin
    await plugin.db_handle.execute(
        """
        INSERT INTO hindsight_memory_documents
        (user_id, path, kind, status, content, content_hash, version)
        VALUES (42, 'profile/p.md', 'profile', 'candidate', 'fact', 'h', 1)
        """
    )
    plugin._turn_buffers[(42, 1, False)] = hindsight_pkg._TurnBuffer(
        messages=[{"role": "user", "content": "hello"}], turn_count=1,
    )
    plugin.client.clear_bank = AsyncMock(side_effect=HindsightError("server down"))

    with pytest.raises(HindsightError, match="server down"):
        await plugin._clear_memory(SimpleNamespace(), 42)

    assert (42, 1, False) in plugin._turn_buffers
    row = await plugin.db_handle.fetch_one(
        "SELECT COUNT(*) AS c FROM hindsight_memory_documents WHERE user_id = 42"
    )
    assert row["c"] == 1


@pytest.mark.asyncio
async def test_handle_memory_callback_error_handling_and_safe_edit(db_plugin):
    plugin, _db = db_plugin

    # 1. BadRequest("Message is not modified") is ignored by _safe_edit_message_text
    query_not_mod = SimpleNamespace(
        data="memory:status",
        answer=AsyncMock(side_effect=TelegramError("query expired")),
        edit_message_text=AsyncMock(side_effect=BadRequest("Message is not modified")),
        message=SimpleNamespace(delete=AsyncMock()),
    )
    update = SimpleNamespace(
        callback_query=query_not_mod,
        effective_user=SimpleNamespace(id=42),
    )
    await plugin.handle_memory_callback(update, SimpleNamespace())
    query_not_mod.edit_message_text.assert_awaited_once()

    # 2. clear_confirm failure shows error message with menu instead of raising
    plugin.client.clear_bank = AsyncMock(side_effect=HindsightError("503 unavailable"))
    query_clear = SimpleNamespace(
        data="memory:clear_confirm",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(delete=AsyncMock()),
    )
    await plugin.handle_memory_callback(
        SimpleNamespace(callback_query=query_clear, effective_user=SimpleNamespace(id=42)),
        SimpleNamespace(),
    )
    args, kwargs = query_clear.edit_message_text.call_args
    assert "Failed to clear memory" in args[0]
    assert "503 unavailable" in args[0]
    assert kwargs["reply_markup"] is not None

    # 3. close action ignores TelegramError from delete()
    query_close = SimpleNamespace(
        data="memory:close",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(delete=AsyncMock(side_effect=TelegramError("can't delete"))),
    )
    await plugin.handle_memory_callback(
        SimpleNamespace(callback_query=query_close, effective_user=SimpleNamespace(id=42)),
        SimpleNamespace(),
    )
    query_close.message.delete.assert_awaited_once()

    # 4. httpx.HTTPError in another branch is caught and displays friendly error with menu
    plugin._candidate_documents = AsyncMock(side_effect=httpx.ConnectError("network down"))
    query_cand = SimpleNamespace(
        data="memory:candidates",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        message=SimpleNamespace(delete=AsyncMock()),
    )
    await plugin.handle_memory_callback(
        SimpleNamespace(callback_query=query_cand, effective_user=SimpleNamespace(id=42)),
        SimpleNamespace(),
    )
    args, kwargs = query_cand.edit_message_text.call_args
    assert "Memory action failed" in args[0]
    assert kwargs["reply_markup"] is not None
