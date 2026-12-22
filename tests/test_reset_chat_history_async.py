"""Tests for the async ``reset_chat_history`` and its ``prune_old_sessions`` flag.

Stage 4C-3+5: ``reset_chat_history`` became ``async`` and gained an explicit
``prune_old_sessions`` parameter. When True (default), it must pre-dispatch
``on_session_before_delete`` for sessions that ``create_session`` is about to
prune; when False (summarise-overflow path), it must skip the pre-dispatch
and propagate the flag into ``Database.create_session``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("tiktoken")

from bot.database import ConversationContextError
from bot.openai_helper import OpenAIHelper


def _make_helper(saved_context=None):
    helper = object.__new__(OpenAIHelper)
    helper.conversations = {}
    helper.loaded_conversation_sessions = {}
    helper.config = {'max_sessions': 5}
    helper.plugin_manager = SimpleNamespace(dispatch_blocking=AsyncMock())
    if saved_context is None:
        saved_context = {"messages": []}
    helper.db = SimpleNamespace(
        create_session=MagicMock(side_effect=AssertionError("sync create_session must not be called")),
        create_session_async=AsyncMock(return_value="session-new"),
        get_conversation_context=MagicMock(
            side_effect=AssertionError("sync get_conversation_context must not be called")
        ),
        get_conversation_context_async=AsyncMock(return_value=(
            saved_context, "HTML", 0.1, 80, "session-new",
        )),
        get_mode_from_context=MagicMock(
            side_effect=AssertionError("sync get_mode_from_context must not be called")
        ),
        save_conversation_context=MagicMock(
            side_effect=AssertionError("sync save_conversation_context must not be called")
        ),
        save_conversation_context_async=AsyncMock(),
        get_oldest_session_ids_for_limit=MagicMock(
            side_effect=AssertionError("sync get_oldest_session_ids_for_limit must not be called")
        ),
        get_oldest_session_ids_for_limit_async=AsyncMock(return_value=[]),
    )
    return helper


@pytest.mark.asyncio
async def test_reset_chat_history_is_async():
    import inspect
    assert inspect.iscoroutinefunction(OpenAIHelper.reset_chat_history)


@pytest.mark.asyncio
async def test_reset_chat_history_with_prune_true_calls_pre_dispatch():
    helper = _make_helper()
    helper._dispatch_before_create_session_prune = AsyncMock()

    await helper.reset_chat_history(42)

    helper._dispatch_before_create_session_prune.assert_awaited_once_with(42)
    helper.db.create_session.assert_not_called()
    helper.db.create_session_async.assert_awaited_once()
    assert helper.db.create_session_async.call_args.kwargs["prune_old_sessions"] is True


@pytest.mark.asyncio
async def test_reset_chat_history_with_prune_false_skips_pre_dispatch():
    helper = _make_helper()
    helper._dispatch_before_create_session_prune = AsyncMock()

    await helper.reset_chat_history(42, prune_old_sessions=False)

    helper._dispatch_before_create_session_prune.assert_not_awaited()
    helper.db.create_session.assert_not_called()
    assert helper.db.create_session_async.call_args.kwargs["prune_old_sessions"] is False


@pytest.mark.asyncio
async def test_reset_chat_history_parses_system_message_without_db_mode_lookup():
    helper = _make_helper({"messages": [{"role": "system", "content": "sys"}]})
    helper._dispatch_before_create_session_prune = AsyncMock()

    await helper.reset_chat_history(42)

    helper.db.get_mode_from_context.assert_not_called()
    assert helper.conversations[42] == [{"role": "system", "content": "sys"}]


@pytest.mark.asyncio
async def test_reset_preserves_mode_only_when_preserving_its_prompt():
    helper = _make_helper({"messages": [{"role": "system", "content": "manual", "mode_key": "skills_agent"}]})
    await helper.reset_chat_history(42, session_id="existing")
    assert helper.conversations[42][0]["mode_key"] == "skills_agent"
    await helper.reset_chat_history(42, content="different", session_id="existing")
    assert "mode_key" not in helper.conversations[42][0]


@pytest.mark.asyncio
async def test_reset_chat_history_treats_malformed_messages_as_no_system_message():
    helper = _make_helper({"messages": None})
    helper._dispatch_before_create_session_prune = AsyncMock()

    await helper.reset_chat_history(42)

    helper.db.get_mode_from_context.assert_not_called()
    assert helper.conversations[42] == [{"role": "system", "content": ""}]


@pytest.mark.asyncio
async def test_reset_chat_history_with_explicit_session_skips_both():
    helper = _make_helper()
    helper._dispatch_before_create_session_prune = AsyncMock()

    # Providing session_id should bypass create_session entirely.
    await helper.reset_chat_history(42, session_id="existing")

    helper._dispatch_before_create_session_prune.assert_not_awaited()
    helper.db.create_session.assert_not_called()
    helper.db.create_session_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_pre_prune_dispatch_uses_async_db_facade():
    helper = object.__new__(OpenAIHelper)
    helper.config = {'max_sessions': 5}
    helper.plugin_manager = SimpleNamespace(dispatch_blocking=AsyncMock())
    helper.db = SimpleNamespace(
        get_oldest_session_ids_for_limit=MagicMock(
            side_effect=AssertionError("sync get_oldest_session_ids_for_limit must not be called")
        ),
        get_oldest_session_ids_for_limit_async=AsyncMock(return_value=["old-session"]),
        get_conversation_context=MagicMock(
            side_effect=AssertionError("sync get_conversation_context must not be called")
        ),
        get_conversation_context_async=AsyncMock(return_value=(
            {"messages": [{"role": "user", "content": "old"}]},
            "HTML",
            0.1,
            80,
            "old-session",
        )),
    )

    await helper._dispatch_before_create_session_prune(42)

    helper.db.get_oldest_session_ids_for_limit.assert_not_called()
    helper.db.get_oldest_session_ids_for_limit_async.assert_awaited_once_with(
        42,
        max_sessions=5,
    )
    helper.db.get_conversation_context.assert_not_called()
    helper.db.get_conversation_context_async.assert_awaited_once_with(42, "old-session")
    helper.plugin_manager.dispatch_blocking.assert_awaited_once()


def _with_async_db_facade(db):
    for method_name in (
        "create_session",
        "get_conversation_context",
        "save_conversation_context",
        "get_oldest_session_ids_for_limit",
    ):
        async def _call(*args, _method_name=method_name, **kwargs):
            return getattr(db, _method_name)(*args, **kwargs)

        setattr(db, f"{method_name}_async", AsyncMock(side_effect=_call))
    return db


@pytest.mark.asyncio
async def test_async_method_signatures():
    """get_conversation_stats, resolve_allowed_plugins, __add_to_history are async."""
    import inspect
    assert inspect.iscoroutinefunction(OpenAIHelper.get_conversation_stats)
    assert inspect.iscoroutinefunction(OpenAIHelper.resolve_allowed_plugins)
    add = OpenAIHelper._add_to_history
    assert inspect.iscoroutinefunction(add)


# ---------------------------------------------------------------------------
# Fix 1c: get_conversation_stats cold-cache behaviour
# ---------------------------------------------------------------------------

def _make_helper_stats(saved_context, session_id="s1"):
    """Helper with configurable DB context for stats tests."""
    helper = object.__new__(OpenAIHelper)
    helper.conversations = {}
    helper.loaded_conversation_sessions = {}
    helper.config = {'max_sessions': 5, 'model': 'llmgateway/light_model'}
    helper.plugin_manager = SimpleNamespace(dispatch_blocking=AsyncMock())
    helper.db = _with_async_db_facade(SimpleNamespace(
        create_session=MagicMock(return_value="session-new"),
        get_conversation_context=MagicMock(return_value=(
            saved_context, "HTML", 0.1, 80, session_id,
        )),
        get_mode_from_context=MagicMock(return_value={"role": "system", "content": "sys"}),
        save_conversation_context=MagicMock(),
        get_oldest_session_ids_for_limit=MagicMock(return_value=[]),
    ))
    helper._save_conversation_context = AsyncMock()
    helper._dispatch_before_create_session_prune = AsyncMock()
    return helper


@pytest.mark.asyncio
async def test_get_conversation_stats_cold_loads_from_db():
    """Cold /stats: loads messages from DB, must NOT call create_session."""
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    helper = _make_helper_stats({"messages": messages}, session_id="existing-s")

    msg_count, _ = await helper.get_conversation_stats(42)

    # Should have loaded into cache
    state_key = helper._chat_state_key(42)
    assert state_key in helper.conversations
    assert helper.loaded_conversation_sessions[state_key] == "existing-s"
    # create_session must NOT have been called
    helper.db.create_session.assert_not_called()
    assert msg_count == len(messages)


@pytest.mark.asyncio
async def test_get_conversation_stats_cold_no_db_context_resets():
    """Cold /stats with no DB context: falls back to reset_chat_history."""
    helper = _make_helper_stats(None, session_id="session-new")
    helper._dispatch_before_create_session_prune = AsyncMock()

    await helper.get_conversation_stats(42)

    # create_session called because there was no saved context
    helper.db.create_session.assert_called_once()


@pytest.mark.asyncio
async def test_get_conversation_stats_propagates_error_without_creating_session():
    """T11: a read error from get_conversation_context must propagate, not be
    treated as 'no context yet' -> reset_chat_history/create_session must not run."""
    helper = object.__new__(OpenAIHelper)
    helper.conversations = {}
    helper.loaded_conversation_sessions = {}
    helper.config = {'max_sessions': 5}
    helper.db = SimpleNamespace(
        create_session_async=AsyncMock(side_effect=AssertionError("must not be called")),
        get_conversation_context_async=AsyncMock(
            side_effect=ConversationContextError("db locked")
        ),
    )

    with pytest.raises(ConversationContextError):
        await helper.get_conversation_stats(42)

    helper.db.create_session_async.assert_not_called()


# ---------------------------------------------------------------------------
# Fix 1d: resolve_allowed_plugins must not reset a live session that has
#          user messages but no system message (auto_chat_modes=false)
# ---------------------------------------------------------------------------

def _make_helper_resolve():
    helper = object.__new__(OpenAIHelper)
    helper.conversations = {}
    helper.loaded_conversation_sessions = {}
    helper.config = {'max_sessions': 5}
    helper.plugin_manager = SimpleNamespace(
        dispatch_blocking=AsyncMock(),
        filter_allowed_plugins=MagicMock(side_effect=lambda x: x),
        disabled_plugins_for_user=MagicMock(return_value=set()),
    )
    helper.db = _with_async_db_facade(SimpleNamespace(
        create_session=MagicMock(return_value="session-new"),
        get_conversation_context=MagicMock(return_value=(
            {"messages": []}, "HTML", 0.1, 80, "session-new",
        )),
        get_mode_from_context=MagicMock(return_value={"role": "system", "content": "sys"}),
        save_conversation_context=MagicMock(),
        get_oldest_session_ids_for_limit=MagicMock(return_value=[]),
    ))
    helper._save_conversation_context = AsyncMock()
    helper._dispatch_before_create_session_prune = AsyncMock()
    helper._mode_from_system_message = MagicMock(return_value=None)
    helper._apply_user_disabled_plugins = MagicMock(side_effect=lambda plugins, _uid: plugins)
    return helper


@pytest.mark.asyncio
async def test_resolve_allowed_plugins_no_system_but_has_user_skips_reset():
    """Session without system but with user messages: reset must NOT be called."""
    helper = _make_helper_resolve()
    messages = [{"role": "user", "content": "hi"}]
    helper.db.get_conversation_context = MagicMock(return_value=(
        {"messages": messages}, "HTML", 0.1, 80, "s1",
    ))

    result = await helper.resolve_allowed_plugins(99)

    helper.db.create_session.assert_not_called()
    assert result == ['All']


@pytest.mark.asyncio
async def test_resolve_allowed_plugins_empty_context_does_reset():
    """Session with no messages at all (empty/corrupt): reset MUST be called."""
    helper = _make_helper_resolve()
    sys_ctx = ({"messages": [{"role": "system", "content": "sys"}]}, "HTML", 0.1, 80, "s1")
    # Calls: (1) resolve start, (2) inside reset_chat_history, (3) resolve after reset
    helper.db.get_conversation_context = MagicMock(side_effect=[
        ({"messages": []}, "HTML", 0.1, 80, "s1"),
        sys_ctx,
        sys_ctx,
    ])

    await helper.resolve_allowed_plugins(99)

    helper.db.create_session.assert_called_once()


# ---------------------------------------------------------------------------
# Fix 4g: ask() must not write to conversations when inside an active turn
# ---------------------------------------------------------------------------

def _make_helper_ask():
    helper = object.__new__(OpenAIHelper)
    helper.conversations = {}
    helper.loaded_conversation_sessions = {}
    # light_model is kept here on purpose: ask() must ignore it and pick 'model'.
    helper.config = {'max_sessions': 5, 'light_model': 'light-model', 'model': 'main-model'}
    helper.plugin_manager = SimpleNamespace(dispatch_blocking=AsyncMock())
    helper.db = _with_async_db_facade(SimpleNamespace(
        create_session=MagicMock(return_value="s1"),
        get_conversation_context=MagicMock(return_value=(
            {"messages": []}, "HTML", 0.1, 80, "s1",
        )),
        get_mode_from_context=MagicMock(return_value={"role": "system", "content": "sys"}),
        save_conversation_context=MagicMock(),
        get_oldest_session_ids_for_limit=MagicMock(return_value=[]),
    ))
    helper._save_conversation_context = AsyncMock()
    helper._dispatch_before_create_session_prune = AsyncMock()

    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer", tool_calls=None, function_call=None))],
        usage=SimpleNamespace(total_tokens=5),
    )
    helper.chat_completion = AsyncMock(return_value=fake_response)
    helper.get_current_model = MagicMock(return_value="test-model")
    helper.get_max_tokens = MagicMock(return_value=100)
    # Stub __add_to_history so we can count calls
    helper._add_to_history = AsyncMock()
    return helper


@pytest.mark.asyncio
async def test_ask_inside_active_turn_does_not_write_history():
    """ask() called with _CHAT_STATE_KEY set must not touch conversations."""
    from bot.llm.runtime_context import _CHAT_STATE_KEY
    helper = _make_helper_ask()

    token = _CHAT_STATE_KEY.set("some-active-state-key")
    try:
        await helper.ask("test prompt", user_id=7)
    finally:
        _CHAT_STATE_KEY.reset(token)

    helper._add_to_history.assert_not_called()
    # conversations dict should remain untouched
    assert 7 not in helper.conversations


@pytest.mark.asyncio
async def test_ask_outside_active_turn_writes_history_twice():
    """ask() with no active turn (_CHAT_STATE_KEY=None) writes user+assistant."""
    from bot.llm.runtime_context import _CHAT_STATE_KEY
    helper = _make_helper_ask()

    # Ensure contextvar is clear
    assert _CHAT_STATE_KEY.get() is None

    await helper.ask("test prompt", user_id=7)

    assert helper._add_to_history.await_count == 2
    calls = helper._add_to_history.call_args_list
    assert calls[0].kwargs.get('role') == 'user' or calls[0].args[1] == 'user'
    assert calls[1].kwargs.get('role') == 'assistant' or calls[1].args[1] == 'assistant'


@pytest.mark.asyncio
async def test_ask_defaults_to_the_main_model():
    """No model= argument means the main model, not light_model.

    ask() returns an answer meant for the user; callers that only need a cheap
    classification pass model= explicitly (see bot/plugins/chief.py).
    """
    helper = _make_helper_ask()

    await helper.ask("test prompt", user_id=7)

    assert helper.chat_completion.await_args.kwargs['model'] == 'main-model'


@pytest.mark.asyncio
async def test_ask_honours_an_explicit_model_argument():
    helper = _make_helper_ask()

    await helper.ask("test prompt", user_id=7, model='light-model')

    assert helper.chat_completion.await_args.kwargs['model'] == 'light-model'


@pytest.mark.asyncio
async def test_ask_places_current_time_at_end_not_in_system_prompt():
    helper = _make_helper_ask()

    await helper.ask("test prompt", user_id=7)

    sent_messages = helper.chat_completion.await_args.kwargs['messages']
    assert sent_messages[0]["role"] == "system"
    assert "Текущая дата и время:" not in sent_messages[0]["content"]
    assert sent_messages[-1]["role"] == "user"
    assert sent_messages[-1]["content"].startswith("test prompt\n\nТекущая дата и время: ")
    assert sent_messages[-1]["content"].endswith(":00 UTC")
    # History still records the original user prompt without the synthetic timestamp.
    first_history_call = helper._add_to_history.call_args_list[0]
    assert first_history_call.kwargs.get("content") == "test prompt"


@pytest.mark.asyncio
async def test_async_mutators_serialize_and_allow_reentry_without_deadlock():
    """reset_chat_history / replace_system_message / record_plugin_exchange /
    prepare_chat_mode acquire the per-chat lock, do not deadlock on nested
    re-entry (e.g. record_plugin_exchange -> reset_chat_history), and flush
    deferred evictions on release."""
    import asyncio

    helper = _make_helper(saved_context=None)
    helper.config['temperature'] = 0.2
    helper.config['max_conversation_age_minutes'] = 60
    helper.config['auto_chat_modes'] = False
    helper._dispatch_before_create_session_prune = AsyncMock()
    helper._maybe_apply_auto_chat_mode = AsyncMock()
    helper.should_force_non_stream_first_turn_async = AsyncMock(return_value=False)

    # 1. Re-entrant path: record_plugin_exchange -> reset_chat_history (no saved context)
    await asyncio.wait_for(
        helper.record_plugin_exchange(42, "u1", "a1"),
        timeout=2.0,
    )
    assert helper._get_chat_states().peek(42).message_seq == 2

    # 2. Re-entrant path: prepare_chat_mode -> reset_chat_history
    helper.evict(42)
    await asyncio.wait_for(
        helper.prepare_chat_mode(42, "hello", user_id=42),
        timeout=2.0,
    )
    assert 42 in helper.conversations

    # 3. Concurrency + deferred eviction flushed when mutator releases lock
    entered = asyncio.Event()
    release = asyncio.Event()
    original_save = helper.db.save_conversation_context_async

    async def slow_save(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original_save(*args, **kwargs)

    helper.db.save_conversation_context_async = slow_save
    task1 = asyncio.create_task(helper.replace_system_message(42, "new sys"))
    await entered.wait()

    # Evict while replace_system_message holds the lock -> must be deferred
    assert helper._get_chat_states().evict(42) is False
    assert helper._get_chat_states().peek(42).evict_pending is True

    # A concurrent reset_chat_history must wait until task1 finishes
    task2 = asyncio.create_task(helper.reset_chat_history(42, content="after"))
    await asyncio.sleep(0.02)
    assert not task2.done()

    release.set()
    await asyncio.wait_for(task1, timeout=2.0)
    await asyncio.wait_for(task2, timeout=2.0)
    assert helper.conversations[42] == [{"role": "system", "content": "after"}]
    assert helper._get_chat_states().peek(42).message_seq == 0


@pytest.mark.asyncio
async def test_hold_chat_lock_prevents_concurrent_entry_after_deferred_evict_with_three_tasks():
    """Regression for 3-task lock handoff race after deferred evict():
    Task 1 holds L1 -> evict(key) -> Task 2 queues on L1 -> Task 1 releases &
    flushes state1 -> Task 3 enters on new state2/L2. Task 2 must detect that
    L1 is orphaned, re-acquire L2, and NEVER overlap with Task 3."""
    import asyncio

    helper = _make_helper()
    state_key = 777
    t1_entered = asyncio.Event()
    t1_release = asyncio.Event()
    active = 0
    max_concurrent = 0
    entered_order = []

    async def task1():
        nonlocal active, max_concurrent
        async with helper._hold_chat_lock(state_key):
            active += 1
            max_concurrent = max(max_concurrent, active)
            entered_order.append("t1")
            t1_entered.set()
            await t1_release.wait()
            active -= 1

    async def worker(name: str):
        nonlocal active, max_concurrent
        async with helper._hold_chat_lock(state_key):
            active += 1
            max_concurrent = max(max_concurrent, active)
            entered_order.append(name)
            await asyncio.sleep(0.03)
            active -= 1

    c1 = asyncio.create_task(task1())
    await t1_entered.wait()

    # Defer eviction while Task 1 holds L1
    assert helper._get_chat_states().evict(state_key) is False

    # Queue Task 2 on L1 before Task 1 releases
    c2 = asyncio.create_task(worker("t2"))
    await asyncio.sleep(0.01)

    # Release Task 1 (which flushes state1) and immediately launch Task 3
    t1_release.set()
    c3 = asyncio.create_task(worker("t3"))

    await asyncio.wait_for(asyncio.gather(c1, c2, c3), timeout=2.0)
    assert max_concurrent == 1
    assert set(entered_order) == {"t1", "t2", "t3"}


@pytest.mark.asyncio
async def test_hold_chat_lock_uses_raw_state_key_inside_different_chat_state_scope():
    import asyncio

    helper = _make_helper()
    with helper.chat_state_scope("scope-a"):
        async def _enter():
            async with helper._hold_chat_lock("scope-b"):
                assert helper._get_chat_states().peek("scope-b").lock.locked()

        await asyncio.wait_for(_enter(), timeout=1.0)
