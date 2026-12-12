"""Tests for the mid-conversation burst turn-buffer in HindsightMemoryPlugin.

The buffer accumulates ``on_user_message``/``on_assistant_response`` turns per
(user_id, chat_id) and flushes them into the *same* finalize-job queue used by
``on_session_before_delete`` (see ``_enqueue_finalize_job_sync``), instead of
extracting memory itself. Extraction stays solely in ``_finalize_tick``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("tiktoken")

from bot.plugins.hindsight_memory import HindsightMemoryPlugin
from bot.plugins.hooks import (
    AssistantResponsePayload,
    SessionBeforeDeletePayload,
    SessionResetPayload,
    UserMessagePayload,
)


class FakeDbHandle:
    """Only ``fetch_one`` is exercised directly by the buffer (active-session
    lookup); ``_db_run_sync`` itself is mocked per-test so job inserts don't
    need a real connection."""

    def __init__(self, active_session_id: str | None = "sess-active"):
        self.active_session_id = active_session_id

    async def fetch_one(self, sql, params=()):
        if self.active_session_id is None:
            return None
        return {"session_id": self.active_session_id}


def _make_plugin(*, auto_save: bool = True, burst_enabled: bool = True, **overrides):
    plugin = HindsightMemoryPlugin()
    cfg = {
        'hindsight_base_url': 'http://x',
        'hindsight_api_token': 't',
        'hindsight_auto_save': auto_save,
        'hindsight_burst_enabled': burst_enabled,
        'hindsight_burst_max_turns': 3,
        'hindsight_burst_quiet_seconds': 100,
        **overrides,
    }
    plugin.initialize(plugin_config=cfg)
    plugin.db_handle = FakeDbHandle()
    plugin._db_run_sync = AsyncMock(return_value=True)
    return plugin


def _user_payload(user_id=1, chat_id=1, text="hi", session_id="sess-active"):
    return UserMessagePayload(
        chat_id=chat_id, user_id=user_id, request_id="r1", text=text,
        has_image=False, has_voice=False, is_command=False, ts=0.0, session_id=session_id,
    )


def _assistant_payload(user_id=1, chat_id=1, text="hello", session_id="sess-active"):
    return AssistantResponsePayload(
        chat_id=chat_id, user_id=user_id, request_id="r1", text=text,
        tokens=10, model="m", ts=0.0, session_id=session_id,
    )


async def _full_turn(plugin, user_id=1, chat_id=1, utext="hi", atext="hello", session_id="sess-active"):
    await plugin.on_user_message(_user_payload(user_id, chat_id, utext, session_id))
    await plugin.on_assistant_response(_assistant_payload(user_id, chat_id, atext, session_id))


# --- Accumulation without reaching the threshold ---------------------------

@pytest.mark.asyncio
async def test_accumulates_without_flush_below_max_turns():
    plugin = _make_plugin()  # max_turns=3
    await _full_turn(plugin)
    await _full_turn(plugin)

    key = (1, 1, False, "sess-active")
    buf = plugin._turn_buffers[key]
    assert buf.turn_count == 2
    assert [m["role"] for m in buf.messages] == ["user", "assistant", "user", "assistant"]
    plugin._db_run_sync.assert_not_awaited()


# --- Immediate flush on max_turns -------------------------------------------

@pytest.mark.asyncio
async def test_flushes_immediately_on_max_turns():
    plugin = _make_plugin()  # max_turns=3
    await _full_turn(plugin)
    await _full_turn(plugin)
    await _full_turn(plugin)

    key = (1, 1, False, "sess-active")
    assert key not in plugin._turn_buffers
    plugin._db_run_sync.assert_awaited_once()
    call = plugin._db_run_sync.call_args
    assert call.args[0] == plugin._enqueue_finalize_job_sync
    assert call.args[1] == 1  # user_id
    assert call.args[2] == "sess-active"  # active session_id
    assert len(call.args[3]) == 6  # 3 turns * (user + assistant)
    assert call.kwargs == {"kind": "burst", "session_owner_id": 1}


# --- Quiet-timeout flush via sweep, not earlier -----------------------------

@pytest.mark.asyncio
async def test_sweep_flushes_only_after_quiet_seconds(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_quiet_seconds=100, hindsight_burst_max_turns=100)
    await _full_turn(plugin)

    clock["now"] = 50.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_not_awaited()
    assert (1, 1, False, "sess-active") in plugin._turn_buffers

    clock["now"] = 150.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_awaited_once()
    assert (1, 1, False, "sess-active") not in plugin._turn_buffers


# --- auto_save_enabled=False disables buffering entirely --------------------

@pytest.mark.asyncio
async def test_no_buffering_when_auto_save_disabled():
    plugin = _make_plugin(auto_save=False)
    await _full_turn(plugin)
    await _full_turn(plugin)
    await _full_turn(plugin)  # would hit max_turns=3 if buffering were active

    assert plugin._turn_buffers == {}
    plugin._db_run_sync.assert_not_awaited()


# --- Concurrent turns for the same key: no lost messages, no double flush --

@pytest.mark.asyncio
async def test_concurrent_turns_same_key_no_lost_messages_no_double_flush():
    plugin = _make_plugin(hindsight_burst_max_turns=5)
    await asyncio.gather(*[_full_turn(plugin) for _ in range(5)])

    plugin._db_run_sync.assert_awaited_once()
    call = plugin._db_run_sync.call_args
    assert len(call.args[3]) == 10  # 5 turns * (user + assistant), nothing lost
    assert (1, 1, False, "sess-active") not in plugin._turn_buffers


# --- close_async drains every key -------------------------------------------

@pytest.mark.asyncio
async def test_close_async_drains_all_keys():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=1, chat_id=1)
    await _full_turn(plugin, user_id=2, chat_id=1)
    plugin.client = SimpleNamespace(close=AsyncMock())

    await plugin.close_async()

    assert plugin._turn_buffers == {}
    assert plugin._db_run_sync.await_count == 2
    plugin.client.close.assert_awaited_once()


# --- on_session_before_delete discards live buffer without duplicate burst ---

@pytest.mark.asyncio
async def test_on_session_before_delete_discards_live_buffer_without_duplicate_burst():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)

    payload = SessionBeforeDeletePayload(
        user_id=42, session_id="sess-active",
        messages=({"role": "user", "content": "remember"},),
        chat_id=7,
    )
    await plugin.on_session_before_delete(payload)

    assert (42, 7, False, "sess-active") not in plugin._turn_buffers
    # Only the session_close job is enqueued — no duplicate burst job.
    assert plugin._db_run_sync.await_count == 1
    assert plugin._db_run_sync.call_args.kwargs.get("kind") is None


def _delete_payload(session_id, *, is_deletion=True):
    return SessionBeforeDeletePayload(
        user_id=42, session_id=session_id,
        messages=({"role": "user", "content": "remember"},),
        chat_id=7, is_deletion=is_deletion,
    )


@pytest.mark.asyncio
async def test_on_session_before_delete_keeps_buffer_when_deleted_session_is_not_active():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)
    before = plugin._turn_buffers[(42, 7, False, "sess-active")]
    turn_count, messages = before.turn_count, list(before.messages)

    await plugin.on_session_before_delete(_delete_payload("s-old"))

    after = plugin._turn_buffers[(42, 7, False, "sess-active")]
    assert after.turn_count == turn_count
    assert after.messages == messages
    assert plugin._db_run_sync.await_count == 1
    assert plugin._db_run_sync.call_args.kwargs.get("kind") is None


@pytest.mark.asyncio
async def test_on_session_before_delete_keeps_autonomous_buffer_when_active_session_deleted():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)
    await plugin.on_assistant_response(_autonomous_assistant_payload(user_id=42, chat_id=7))

    await plugin.on_session_before_delete(_delete_payload("sess-active"))

    assert (42, 7, False, "sess-active") not in plugin._turn_buffers
    assert (42, 7, True, "sess-active") in plugin._turn_buffers


@pytest.mark.asyncio
async def test_on_session_before_delete_keeps_buffer_when_active_session_lookup_fails():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)
    plugin.db_handle.fetch_one = AsyncMock(side_effect=RuntimeError("db down"))

    await plugin.on_session_before_delete(_delete_payload("sess-active"))

    assert (42, 7, False, "sess-active") not in plugin._turn_buffers
    assert plugin._db_run_sync.await_count == 1


@pytest.mark.asyncio
async def test_on_session_before_delete_summarise_reset_of_active_session_discards_buffer():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)

    await plugin.on_session_before_delete(_delete_payload("sess-active", is_deletion=False))

    assert (42, 7, False, "sess-active") not in plugin._turn_buffers


# --- Regression: on_session_reset must not touch the buffer ----------------

@pytest.mark.asyncio
async def test_on_session_reset_does_not_touch_buffer():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin)
    before = plugin._turn_buffers[(1, 1, False, "sess-active")]
    snapshot_messages = list(before.messages)
    snapshot_turn_count = before.turn_count

    await plugin.on_session_reset(
        SessionResetPayload(chat_id=1, user_id=1, reason="request_start", terminal_only=False)
    )
    await plugin.on_session_reset(
        SessionResetPayload(chat_id=1, user_id=1, reason="final_delivery", terminal_only=False)
    )

    after = plugin._turn_buffers[(1, 1, False, "sess-active")]
    assert after.messages == snapshot_messages
    assert after.turn_count == snapshot_turn_count
    plugin._db_run_sync.assert_not_awaited()


# --- No active session: flush retains the buffer instead of losing it ------

@pytest.mark.asyncio
async def test_flush_uses_pinned_session_without_active_lookup():
    plugin = _make_plugin(hindsight_burst_max_turns=3)
    plugin.db_handle = FakeDbHandle(active_session_id=None)
    await _full_turn(plugin)
    await _full_turn(plugin)
    await _full_turn(plugin)
    assert plugin._db_run_sync.call_args.args[2] == "sess-active"


# --- Flush failure (DB exception): buffer retained and retried later -------

@pytest.mark.asyncio
async def test_sweep_retains_buffer_on_db_exception_and_retries_next_sweep(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_quiet_seconds=100, hindsight_burst_max_turns=100)
    plugin._db_run_sync = AsyncMock(side_effect=[RuntimeError("boom"), True])
    await _full_turn(plugin)

    clock["now"] = 150.0
    await plugin._burst_sweep_tick(application=None)
    assert plugin._db_run_sync.await_count == 1
    key = (1, 1, False, "sess-active")
    assert key in plugin._turn_buffers
    assert plugin._turn_buffers[key].turn_count == 1  # nothing lost

    clock["now"] = 300.0
    await plugin._burst_sweep_tick(application=None)
    assert plugin._db_run_sync.await_count == 2
    assert key not in plugin._turn_buffers


# --- Blocker 1: _clear_memory discards buffered turns, no stale burst job --

@pytest.mark.asyncio
async def test_clear_memory_discards_buffered_turns_prevents_stale_burst_job(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_max_turns=100, hindsight_burst_quiet_seconds=100)

    await _full_turn(plugin, user_id=1, chat_id=1)
    await _full_turn(plugin, user_id=1, chat_id=2)
    assert (1, 1, False, "sess-active") in plugin._turn_buffers
    assert (1, 2, False, "sess-active") in plugin._turn_buffers

    plugin.client = SimpleNamespace(clear_bank=AsyncMock(), enabled=True)
    await plugin._clear_memory(helper=None, user_id=1)

    assert plugin._turn_buffers == {}
    plugin.client.clear_bank.assert_awaited_once()
    plugin._db_run_sync.assert_awaited_once()  # only _clear_local_memory_sync

    # Sweep past the quiet window: the discarded pre-clear turns must not
    # resurface as a burst finalize job.
    clock["now"] = 250.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_awaited_once()  # still just the clear's DB call


# --- Defect 3: per-buffer message cap ---------------------------------------

@pytest.mark.asyncio
async def test_buffer_messages_trimmed_at_max_buffer_messages():
    plugin = _make_plugin(hindsight_burst_max_turns=1000, hindsight_burst_max_buffer_messages=4)
    await _full_turn(plugin, utext="t1a", atext="t1b")
    await _full_turn(plugin, utext="t2a", atext="t2b")
    await _full_turn(plugin, utext="t3a", atext="t3b")

    buf = plugin._turn_buffers[(1, 1, False, "sess-active")]
    assert len(buf.messages) == 4
    assert [m["content"] for m in buf.messages] == ["t2a", "t2b", "t3a", "t3b"]
    assert buf.turn_count == 3  # turn_count itself is not trimmed


# --- Defect 3: dict-size cap on number of distinct buffers ------------------

@pytest.mark.asyncio
async def test_dict_size_capped_at_max_buffers_evicts_oldest(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_max_turns=1000, hindsight_burst_max_buffers=2)

    clock["now"] = 1.0
    await _full_turn(plugin, user_id=1, chat_id=1)
    clock["now"] = 2.0
    await _full_turn(plugin, user_id=2, chat_id=1)
    assert len(plugin._turn_buffers) == 2

    clock["now"] = 3.0
    await _full_turn(plugin, user_id=3, chat_id=1)  # dict full -> evicts oldest (user 1)

    assert len(plugin._turn_buffers) == 2
    assert (1, 1, False, "sess-active") not in plugin._turn_buffers
    assert (2, 1, False, "sess-active") in plugin._turn_buffers
    assert (3, 1, False, "sess-active") in plugin._turn_buffers


# --- Autonomous capture: on_assistant_response(autonomous=True) uses a buffer key
# separate from live turns, so a burst flush never mixes cron-triggered content
# with real chat history for the same (user_id, chat_id). ------------------

def _autonomous_assistant_payload(user_id=1, chat_id=1, text="auto-hello"):
    return AssistantResponsePayload(
        chat_id=chat_id, user_id=user_id, request_id="r1", text=text,
        tokens=10, model="m", ts=0.0, session_id="sess-active", autonomous=True,
    )


@pytest.mark.asyncio
async def test_autonomous_response_uses_separate_buffer_key_from_live_turns():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=1, chat_id=1, utext="hi", atext="hello")
    # agent_cron only dispatches on_assistant_response (no on_user_message), so
    # exercise the hook directly the way it is actually fired in production.
    await plugin.on_assistant_response(_autonomous_assistant_payload(user_id=1, chat_id=1))

    live_key = (1, 1, False, "sess-active")
    autonomous_key = (1, 1, True, "sess-active")
    assert live_key in plugin._turn_buffers
    assert autonomous_key in plugin._turn_buffers
    assert plugin._turn_buffers[live_key].messages == [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
    ]
    assert plugin._turn_buffers[autonomous_key].messages == [
        {"role": "assistant", "content": "auto-hello"},
    ]


@pytest.mark.asyncio
async def test_autonomous_buffer_flush_enqueues_job_with_autonomous_flag():
    plugin = _make_plugin(hindsight_burst_max_turns=1)
    await plugin.on_assistant_response(_autonomous_assistant_payload(user_id=1, chat_id=1))

    assert (1, 1, True, "sess-active") not in plugin._turn_buffers  # flushed immediately, max_turns=1
    plugin._db_run_sync.assert_awaited_once()
    call = plugin._db_run_sync.call_args
    assert call.kwargs == {"kind": "burst", "session_owner_id": 1, "autonomous": True}


# --- Integration: an autonomous burst flush reaches _finalize_tick, which passes
# autonomous=True to the real extractor and its addendum shows up in the prompt --

@pytest.mark.asyncio
async def test_autonomous_burst_flush_extraction_includes_addendum(tmp_path, monkeypatch):
    from bot.database import Database
    from bot.plugins.db_handle import DbHandle
    from bot.plugins.hindsight_memory import AUTONOMOUS_EXTRACTION_ADDENDUM

    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    Database._reset_singleton()
    database = Database()
    plugin_for_ddl = HindsightMemoryPlugin()
    with database.get_connection() as conn:
        cursor = conn.cursor()
        for stmt in plugin_for_ddl.register_schema():
            cursor.execute(stmt)

    calls = []

    async def _chat_completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[]}'))],
        )

    fake_openai = SimpleNamespace(config={'light_model': 'fake-light'}, chat_completion=_chat_completion)

    plugin = HindsightMemoryPlugin()
    plugin.initialize(
        openai=fake_openai,
        plugin_config={
            'hindsight_base_url': 'http://x',
            'hindsight_api_token': 't',
            'hindsight_auto_save': True,
            'hindsight_burst_max_turns': 1,
        },
    )
    plugin.client = SimpleNamespace(enabled=True)
    plugin.db_handle = DbHandle(database)
    session_id = database.create_session(9)

    await plugin.on_assistant_response(AssistantResponsePayload(
        chat_id=9, user_id=9, request_id="r1", text="did the scheduled thing",
        tokens=1, model="m", ts=0.0, autonomous=True, session_id=session_id,
    ))

    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT kind, autonomous, session_id FROM hindsight_finalize_jobs"
        ).fetchone()
    assert row is not None
    assert row["kind"] == "burst"
    assert row["autonomous"] == 1
    assert row["session_id"] == session_id

    await plugin._finalize_tick(application=None)

    assert len(calls) == 1
    system_content = calls[0]["messages"][0]["content"]
    assert AUTONOMOUS_EXTRACTION_ADDENDUM in system_content

    Database._reset_singleton()


# --- Integration: a real-sqlite burst flush is picked up by _finalize_tick --

@pytest.mark.asyncio
async def test_burst_flush_writes_kind_burst_row_and_finalize_tick_claims_it(tmp_path, monkeypatch):
    from bot.database import Database
    from bot.plugins.db_handle import DbHandle

    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    Database._reset_singleton()
    database = Database()
    plugin_for_ddl = HindsightMemoryPlugin()
    with database.get_connection() as conn:
        cursor = conn.cursor()
        for stmt in plugin_for_ddl.register_schema():
            cursor.execute(stmt)

    plugin = HindsightMemoryPlugin()
    plugin.initialize(plugin_config={
        'hindsight_base_url': 'http://x',
        'hindsight_api_token': 't',
        'hindsight_auto_save': True,
        'hindsight_burst_max_turns': 2,
    })
    plugin.client = SimpleNamespace(enabled=True)
    plugin.db_handle = DbHandle(database)
    session_id = database.create_session(7)

    await _full_turn(plugin, user_id=7, chat_id=7, utext="hi", atext="hello", session_id=session_id)
    await _full_turn(plugin, user_id=7, chat_id=7, utext="bye", atext="see ya", session_id=session_id)

    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT id, kind, session_id, status FROM hindsight_finalize_jobs"
        ).fetchone()
    assert row is not None
    assert row["kind"] == "burst"
    assert row["session_id"] == session_id
    assert row["status"] == "pending"
    job_id = row["id"]

    plugin._extract_session_memory_items = AsyncMock(return_value=[{"content": "fact"}])
    plugin._retain_session_memory_items = AsyncMock(return_value=1)

    await plugin._finalize_tick(application=None)

    plugin._retain_session_memory_items.assert_awaited_once_with(
        7, session_id, [{"content": "fact"}],
        async_store=False, document_id_suffix=f"burst-{job_id}",
    )
    with database.get_connection() as conn:
        row = conn.execute(
            "SELECT status, saved_count FROM hindsight_finalize_jobs WHERE id = ?", (job_id,),
        ).fetchone()
    assert row["status"] == "done"
    assert row["saved_count"] == 1

    Database._reset_singleton()


@pytest.mark.asyncio
async def test_sweep_waits_for_assistant_reply_when_turn_count_zero(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.workers.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_quiet_seconds=100, hindsight_burst_max_turns=100)
    await plugin.on_user_message(_user_payload(1, 1, "long task"))

    # Past quiet_seconds, but assistant hasn't replied yet (turn_count == 0): do not split the turn
    clock["now"] = 150.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_not_awaited()
    assert (1, 1, False, "sess-active") in plugin._turn_buffers

    # Once assistant replies and quiet_seconds passes, flush the complete pair
    clock["now"] = 160.0
    await plugin.on_assistant_response(_assistant_payload(1, 1, "done"))
    clock["now"] = 265.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_awaited_once()
    flushed_messages = plugin._db_run_sync.call_args.args[3]
    assert [m["role"] for m in flushed_messages] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_on_user_message_skips_commands_and_blank_text_for_burst():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    plugin._append_memory_event = AsyncMock()

    await plugin.on_user_message(UserMessagePayload(
        chat_id=1, user_id=1, request_id="r1", text="/stats",
        has_image=False, has_voice=False, is_command=True, ts=0.0,
    ))
    await plugin.on_user_message(UserMessagePayload(
        chat_id=1, user_id=1, request_id="r2", text="   \n\t  ",
        has_image=False, has_voice=False, is_command=False, ts=0.0, session_id="sess-active",
    ))

    assert plugin._turn_buffers == {}
    assert plugin._append_memory_event.await_count == 2

    await plugin.on_user_message(_user_payload(1, 1, "hello"))
    assert (1, 1, False, "sess-active") in plugin._turn_buffers
    assert plugin._turn_buffers[(1, 1, False, "sess-active")].messages == [{"role": "user", "content": "hello"}]
    assert plugin._append_memory_event.await_count == 3


@pytest.mark.asyncio
async def test_flush_drops_non_autonomous_assistant_only_buffer_without_db_insert():
    plugin = _make_plugin(hindsight_burst_max_turns=1)

    await plugin.on_assistant_response(_assistant_payload(1, 1, "unprompted reply"))

    assert (1, 1, False, "sess-active") not in plugin._turn_buffers
    plugin._db_run_sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_sweep_waits_for_trailing_user_even_when_turn_count_positive(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.workers.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_quiet_seconds=100, hindsight_burst_max_turns=100)
    await _full_turn(plugin, 1, 1, utext="turn 1", atext="reply 1")
    assert plugin._turn_buffers[(1, 1, False, "sess-active")].turn_count == 1

    clock["now"] = 10.0
    await plugin.on_user_message(_user_payload(1, 1, "turn 2 long task"))

    # Past quiet_seconds, but trailing user message has no assistant reply yet
    clock["now"] = 150.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_not_awaited()
    assert (1, 1, False, "sess-active") in plugin._turn_buffers

    # Once assistant replies and quiet_seconds passes, flush all 4 messages together
    clock["now"] = 160.0
    await plugin.on_assistant_response(_assistant_payload(1, 1, "reply 2"))
    clock["now"] = 265.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_awaited_once()
    flushed_messages = plugin._db_run_sync.call_args.args[3]
    assert [m["role"] for m in flushed_messages] == ["user", "assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_sweep_flushes_trailing_user_after_fallback_window(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "bot.plugins.hindsight_memory.workers.time.monotonic", lambda: clock["now"],
    )
    plugin = _make_plugin(hindsight_burst_quiet_seconds=100, hindsight_burst_max_turns=100)
    await plugin.on_user_message(_user_payload(1, 1, "orphaned user message"))

    # Still within 4x quiet_seconds fallback window: keep waiting
    clock["now"] = 350.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_not_awaited()
    assert (1, 1, False, "sess-active") in plugin._turn_buffers

    # Past 4x quiet_seconds without assistant reply: fallback flushes the buffer
    clock["now"] = 405.0
    await plugin._burst_sweep_tick(application=None)
    plugin._db_run_sync.assert_awaited_once()
    assert (1, 1, False, "sess-active") not in plugin._turn_buffers
    flushed_messages = plugin._db_run_sync.call_args.args[3]
    assert flushed_messages == [{"role": "user", "content": "orphaned user message"}]


@pytest.mark.parametrize("was_active", [True, False])
@pytest.mark.asyncio
async def test_replacement_uses_saved_active_status_without_touching_other_buffers(was_active):
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)
    await _full_turn(plugin, user_id=42, chat_id=8)
    await _full_turn(plugin, user_id=43, chat_id=7)
    await plugin.on_assistant_response(_autonomous_assistant_payload(user_id=42, chat_id=7))
    plugin.db_handle.fetch_one = AsyncMock(side_effect=AssertionError("active session was already replaced"))
    payload = SessionBeforeDeletePayload(
        user_id=42, session_id="old", chat_id=7, was_active=was_active,
        messages=({"role": "user", "content": "remember"},),
    )
    await plugin.on_session_before_delete(payload)
    assert (42, 7, False, "sess-active") in plugin._turn_buffers
    assert (42, 7, True, "sess-active") in plugin._turn_buffers
    assert (42, 8, False, "sess-active") in plugin._turn_buffers
    assert (43, 7, False, "sess-active") in plugin._turn_buffers
    plugin.db_handle.fetch_one.assert_not_awaited()


@pytest.mark.parametrize("was_active,cleared", [(True, True), (False, False), (None, False)])
@pytest.mark.asyncio
async def test_rejected_replacement_discards_only_known_active_buffer(was_active, cleared):
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7)
    await _full_turn(plugin, user_id=42, chat_id=8)
    await plugin.on_assistant_response(_autonomous_assistant_payload(user_id=42, chat_id=7))
    plugin._db_run_sync = AsyncMock(return_value=False)
    await plugin.on_session_before_delete(SessionBeforeDeletePayload(
        user_id=42, session_id="old", chat_id=7, was_active=was_active,
        messages=({"role": "user", "content": "remember"},),
    ))
    assert (42, 7, False, "sess-active") in plugin._turn_buffers
    assert (42, 7, True, "sess-active") in plugin._turn_buffers
    assert (42, 8, False, "sess-active") in plugin._turn_buffers

@pytest.mark.asyncio
async def test_group_author_buffers_keep_their_pinned_sessions():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=-7, session_id="group-old")
    await _full_turn(plugin, user_id=42, chat_id=-7, session_id="group-new")
    await _full_turn(plugin, user_id=42, chat_id=42, session_id="private")
    await plugin._drain_user_turn_buffers(42)
    assert [(call.args[1], call.args[2]) for call in plugin._db_run_sync.await_args_list] == [
        (42, "group-old"), (42, "group-new"), (42, "private")
    ]


@pytest.mark.asyncio
async def test_deleting_one_session_preserves_other_session_buffer():
    plugin = _make_plugin(hindsight_burst_max_turns=100)
    await _full_turn(plugin, user_id=42, chat_id=7, session_id="old")
    await _full_turn(plugin, user_id=42, chat_id=7, session_id="new")
    await plugin.on_session_before_delete(_delete_payload("old"))
    assert (42, 7, False, "old") not in plugin._turn_buffers
    assert (42, 7, False, "new") in plugin._turn_buffers

@pytest.mark.asyncio
async def test_group_session_created_after_author_clear_is_saved(tmp_path, monkeypatch):
    from bot.database import Database
    from bot.plugins.db_handle import DbHandle

    monkeypatch.setenv("DB_PATH", str(tmp_path / "group.db"))
    Database._reset_singleton()
    db = Database()
    plugin = HindsightMemoryPlugin()
    with db.get_connection() as conn:
        for statement in plugin.register_schema():
            conn.execute(statement)
        conn.execute("INSERT INTO hindsight_memory_clear_state (user_id, clear_generation, cleared_at) VALUES (?, 1, '2000-01-01')", (42,))
    plugin.initialize(plugin_config={"hindsight_base_url": "http://x", "hindsight_api_token": "t", "hindsight_burst_max_turns": 1})
    plugin.client = SimpleNamespace(enabled=True)
    plugin.db_handle = DbHandle(db)
    session_id = db.create_session(-7)
    await _full_turn(plugin, user_id=42, chat_id=-7, session_id=session_id)
    with db.get_connection() as conn:
        row = conn.execute("SELECT user_id, session_id FROM hindsight_finalize_jobs").fetchone()
    assert (row["user_id"], row["session_id"]) == (42, session_id)
    Database._reset_singleton()

@pytest.mark.asyncio
async def test_deleted_group_session_flushes_author_with_snapshot_date(tmp_path, monkeypatch):
    from bot.database import Database
    from bot.plugins.db_handle import DbHandle

    monkeypatch.setenv("DB_PATH", str(tmp_path / "deleted-group.db"))
    Database._reset_singleton()
    db = Database()
    plugin = HindsightMemoryPlugin()
    with db.get_connection() as conn:
        for statement in plugin.register_schema():
            conn.execute(statement)
        conn.execute("INSERT INTO hindsight_memory_clear_state (user_id, clear_generation, cleared_at) VALUES (?, 1, '2000-01-01')", (42,))
    plugin.initialize(plugin_config={"hindsight_base_url": "http://x", "hindsight_api_token": "t", "hindsight_burst_max_turns": 10})
    plugin.client = SimpleNamespace(enabled=True)
    plugin.db_handle = DbHandle(db)
    session_id = db.create_session(-7)
    created_at = db.get_session_details(-7, session_id)["created_at"]
    await _full_turn(plugin, user_id=42, chat_id=-7, session_id=session_id)
    db.delete_session(-7, session_id)
    await plugin.on_session_before_delete(SessionBeforeDeletePayload(
        user_id=-7, chat_id=-7, session_id=session_id, was_active=True,
        session_created_at=created_at, messages=({"role": "user", "content": "group"},),
    ))
    with db.get_connection() as conn:
        rows = conn.execute("SELECT user_id, session_id FROM hindsight_finalize_jobs ORDER BY user_id").fetchall()
    assert [(row["user_id"], row["session_id"]) for row in rows] == [(-7, session_id), (42, session_id)]
    Database._reset_singleton()
