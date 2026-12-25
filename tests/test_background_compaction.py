"""Фоновая подготовка резюме истории: запуск после ответа, применение на пределе, отмена."""

from __future__ import annotations

import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("tiktoken")

from bot.config import load_runtime_config
from bot.context_compaction import PRIOR_SUMMARY_PREFIX
from bot.llm.runtime_context import _CHAT_STATE_KEY, _TURN_STATS, _USAGE_CONTEXT
from bot.openai_helper import OpenAIHelper
from bot.session_logger import clear_trace, get_trace, set_trace


class _Summarizer:
    """Заменяет запрос к модели: отвечает, когда открыт gate."""

    def __init__(self, result: str = "ready summary", *, open_: bool = True):
        self.result: str | Exception = result
        self.gate = asyncio.Event()
        if open_:
            self.gate.set()
        self.calls: list[dict] = []
        self.context: tuple = ()

    async def __call__(self, messages, *, timeout_seconds=None):
        self.calls.append({"messages": messages, "timeout": timeout_seconds})
        self.context = (_TURN_STATS.get(), _USAGE_CONTEXT.get(), get_trace(), _CHAT_STATE_KEY.get())
        await self.gate.wait()
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _history(count: int) -> list[dict]:
    return [{"role": "system", "content": "sys"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(count)
    ]


def _helper(count: int = 12, *, budget: int = 10_000, **config) -> OpenAIHelper:
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "summary_enabled": True,
        "summary_background_enabled": True,
        "summary_background_threshold": 0.8,
        "summary_max_tokens": 1500,
        "summary_min_messages_between_runs": 6,
        "summary_target_keep_ratio": 0.5,
        "max_history_size": 15,
        "max_conversation_age_minutes": 180,
        **config,
    }
    helper._background_tasks = set()
    helper._count_history_tokens = lambda messages, model=None: sum(len(str(m.get("content"))) for m in messages)
    helper._summarise_window = _Summarizer()
    _load(helper, _history(count), budget=budget)
    return helper


def _load(helper, history, *, key=1, session_id="s1", budget=10_000):
    state = helper._get_chat_states().get_or_create(key)
    state.history = history
    state.session_id = session_id
    state.compaction_limits = ("model", budget)
    return state


def _schedule(helper, key=1):
    helper._schedule_background_summary(key, chat_id=key, user_id=7)
    state = helper._get_chat_states().peek(key)
    return state.summary_jobs.get(state.session_id) if state is not None else None


async def _apply(helper, *, fits=None, session_id="s1"):
    return await helper._summarize_and_trim(1, chat_id=1, session_id=session_id, memory_user_id=7, fits=fits)


@pytest.mark.asyncio
async def test_starts_only_near_one_of_the_limits():
    assert _schedule(_helper(11)) is None
    by_count = _schedule(_helper(12))
    by_tokens = _schedule(_helper(8, budget=20))
    assert by_count is not None and by_tokens is not None
    assert _schedule(_helper(12, summary_background_enabled=False)) is None
    await asyncio.gather(by_count.task, by_tokens.task)


@pytest.mark.asyncio
async def test_one_request_per_chat_and_session():
    helper = _helper()
    helper._summarise_window = summarizer = _Summarizer(open_=False)
    first = _schedule(helper)
    assert _schedule(helper) is first

    _load(helper, _history(14), session_id="s2")
    second = _schedule(helper)

    summarizer.gate.set()
    await asyncio.gather(first.task, second.task)
    assert len(summarizer.calls) == 2
    assert summarizer.calls[0]["timeout"] == 90.0
    assert set(helper._get_chat_states().peek(1).summary_jobs) == {"s1", "s2"}


@pytest.mark.asyncio
async def test_stale_job_of_same_session_is_replaced_without_touching_others():
    helper = _helper()
    helper._summarise_window = _Summarizer(open_=False)
    stale = _schedule(helper)
    _load(helper, _history(14), session_id="s2")
    other = _schedule(helper)

    changed = _history(14)
    changed[1]["content"] = "edited"
    _load(helper, changed)
    fresh = _schedule(helper)

    await asyncio.wait({stale.task})
    assert stale.task.cancelled()
    assert fresh is not stale
    assert not other.task.done()


@pytest.mark.asyncio
async def test_ready_summary_is_applied_without_second_call():
    helper = _helper()
    job = _schedule(helper)
    await job.task
    history = helper._get_chat_states().peek(1).history
    history += [{"role": "user", "content": f"new{i}"} for i in range(4)]
    helper._get_chat_states().peek(1).message_seq = len(history)

    assert await _apply(helper)

    conv = helper.history_snapshot(1)
    assert conv[:2] == [
        {"role": "system", "content": "sys"},
        {"role": "system", "content": PRIOR_SUMMARY_PREFIX + "ready summary"},
    ]
    assert [m["content"] for m in conv[-4:]] == ["new0", "new1", "new2", "new3"]
    assert len(conv) == len(history) - job.cut + 1
    assert len(helper._summarise_window.calls) == 1
    assert helper._get_chat_states().peek(1).last_summary_at == job.seq


@pytest.mark.asyncio
async def test_compacted_tool_result_does_not_invalidate_summary():
    helper = _helper()
    history = _history(12)
    history[2:2] = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "search"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "full result"},
    ]
    _load(helper, history)
    await _schedule(helper).task
    history[3] = {**history[3], "content": "compacted"}

    assert await _apply(helper)
    assert len(helper._summarise_window.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["message", "session"])
async def test_mismatch_takes_usual_path(change):
    helper = _helper()
    await _schedule(helper).task
    if change == "message":
        helper._get_chat_states().peek(1).history[1]["content"] = "edited"
    helper._summarise_window.result = "fresh"

    assert await _apply(helper, session_id="s2" if change == "session" else "s1")

    assert helper.history_snapshot(1)[1]["content"] == PRIOR_SUMMARY_PREFIX + "fresh"
    assert len(helper._summarise_window.calls) == 2


@pytest.mark.asyncio
async def test_summary_that_frees_too_little_is_not_applied():
    helper = _helper()
    await _schedule(helper).task
    helper._summarise_window.result = "fresh"

    assert await _apply(helper, fits=lambda _history: False)

    assert helper.history_snapshot(1)[1]["content"] == PRIOR_SUMMARY_PREFIX + "fresh"


@pytest.mark.asyncio
async def test_limit_reached_while_preparing_waits_for_the_same_request():
    helper = _helper()
    helper._summarise_window = summarizer = _Summarizer(open_=False)
    job = _schedule(helper)

    cancelled_waiter = asyncio.create_task(_apply(helper))
    await asyncio.sleep(0)
    cancelled_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_waiter
    assert not job.task.done()

    waiter = asyncio.create_task(_apply(helper))
    await asyncio.sleep(0)
    assert not waiter.done()
    summarizer.gate.set()

    assert await waiter
    assert len(summarizer.calls) == 1


@pytest.mark.asyncio
async def test_pause_after_failure_ignores_fingerprint_and_removed_job():
    helper = _helper()
    helper._summarise_window.result = TimeoutError()
    await asyncio.wait({_schedule(helper).task})
    state = helper._get_chat_states().peek(1)
    state.history[1]["content"] = "edited"
    failed = state.summary_jobs["s1"]
    assert _schedule(helper) is failed

    state.summary_jobs.clear()
    assert _schedule(helper) is None
    state.message_seq = len(state.history) + 6
    helper._summarise_window.result = "fresh"
    assert await _schedule(helper).task == "fresh"


@pytest.mark.asyncio
async def test_awaited_failure_is_not_followed_by_second_request():
    helper = _helper()
    helper._summarise_window = summarizer = _Summarizer(TimeoutError(), open_=False)
    _schedule(helper)
    history = list(helper.history_snapshot(1))

    waiter = asyncio.create_task(_apply(helper))
    await asyncio.sleep(0)
    summarizer.gate.set()

    assert await waiter is False
    assert len(summarizer.calls) == 1
    assert helper.history_snapshot(1) == history


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["summary", TimeoutError()])
@pytest.mark.parametrize("background", [True, False])
async def test_session_switched_while_waiting_is_not_overwritten(background, result):
    helper = _helper()
    helper._summarise_window = summarizer = _Summarizer(result, open_=False)
    if background:
        _schedule(helper)
    waiter = asyncio.create_task(_apply(helper))
    await asyncio.sleep(0)
    helper.load_session(1, "s2", _history(4))
    summarizer.gate.set()

    assert await waiter is True  # запасной обрезке чужой сессии тоже не место
    assert helper.history_snapshot(1) == _history(4)


@pytest.mark.asyncio
async def test_messages_added_during_synchronous_request_are_kept():
    helper = _helper()
    helper._summarise_window = summarizer = _Summarizer(open_=False)
    waiter = asyncio.create_task(_apply(helper))
    await asyncio.sleep(0)
    helper.load_session(1, "s1", [*_history(12), {"role": "user", "content": "late"}])
    summarizer.gate.set()

    assert await waiter
    assert helper.history_snapshot(1)[-1]["content"] == "late"


@pytest.mark.parametrize("value", ["0", "-0.5", "1.5", "abc"])
def test_threshold_outside_range_is_rejected(value):
    with pytest.raises(ValueError, match="SUMMARY_BACKGROUND_THRESHOLD"):
        load_runtime_config({
            "OPENAI_API_KEY": "k", "OPENAI_MODEL": "m", "TELEGRAM_BOT_TOKEN": "t", "SUMMARY_BACKGROUND_THRESHOLD": value,
        })


@pytest.mark.asyncio
async def test_failed_preparation_takes_usual_path_and_is_not_repeated_at_once():
    helper = _helper()
    helper._summarise_window.result = TimeoutError()
    job = _schedule(helper)
    await asyncio.wait({job.task})
    assert _schedule(helper) is job
    helper._summarise_window.result = "fresh"

    assert await _apply(helper)

    assert helper.history_snapshot(1)[1]["content"] == PRIOR_SUMMARY_PREFIX + "fresh"
    assert len(helper._summarise_window.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["reset", "evict", "locked_evict", "sweep", "close"])
async def test_job_is_cancelled(how):
    helper = _helper()
    helper._summarise_window = _Summarizer(open_=False)
    job = _schedule(helper)
    await asyncio.sleep(0)

    if how == "reset":
        helper._db_call = AsyncMock(side_effect=lambda method, *a, **kw: ({"messages": []}, None, 0.5, 80, "s1"))
        helper._persist_conversation_context = AsyncMock()
        await helper.reset_chat_history(1, session_id="s1")
    elif how == "evict":
        helper.evict(1)
    elif how == "locked_evict":
        async with helper._hold_chat_lock(1):
            helper.evict(1)
            assert not job.task.cancelling()
    elif how == "sweep":
        state = helper._get_chat_states().peek(1)
        state.last_updated = datetime.datetime.now() - datetime.timedelta(days=1)
        helper._get_chat_states().sweep(datetime.datetime.now(), max_age_minutes=1)
    else:
        await helper.close()

    await asyncio.wait({job.task})
    assert job.task.cancelled()


@pytest.mark.asyncio
async def test_task_does_not_inherit_turn_context():
    helper = _helper()
    stats = {"round_trips": 0, "llm_ms": 0}
    tokens = (_TURN_STATS.set(stats), _USAGE_CONTEXT.set((99, "chat")), _CHAT_STATE_KEY.set(1))
    trace = set_trace(99, "s1", "turn")
    try:
        await _schedule(helper).task
    finally:
        clear_trace(trace)
        _TURN_STATS.reset(tokens[0])
        _USAGE_CONTEXT.reset(tokens[1])
        _CHAT_STATE_KEY.reset(tokens[2])

    assert helper._summarise_window.context == (None, (7, "utility"), None, None)


@pytest.mark.asyncio
async def test_long_model_summary_is_not_cut_by_fallback_limit():
    for fallback_limit in (4000, 0):
        helper = _helper(summary_deterministic_max_chars=fallback_limit)
        helper._summarise_window.result = "x" * 6000
        assert await _schedule(helper).task == "x" * 6000


def _with_turn(helper):
    helper._emit_turn_end = lambda *args: _TURN_STATS.reset(args[0])
    helper._schedule_background_summary = MagicMock(
        side_effect=lambda key, **_kw: helper.scheduled_locked.append(
            helper._get_chat_states().get_or_create(key).lock.locked()
        )
    )
    helper.scheduled_locked = []
    return helper


def _request_context(token_budget):
    return MagicMock(chat_id=1, user_id=7, session_id="s1", autonomous=False, token_budget=token_budget, token_usage={})


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_turn_schedules_after_releasing_the_lock(stream):
    helper = _with_turn(_helper())
    fail = False

    async def locked(**_kwargs):
        if fail:
            raise RuntimeError("boom")
        return "answer", "1"

    async def locked_stream(**_kwargs):
        yield await locked()

    helper._get_chat_response_locked = locked
    helper._get_chat_response_stream_locked = locked_stream

    async def turn(**kwargs):
        if not stream:
            return await helper.get_chat_response(1, "q", **kwargs)
        return [chunk async for chunk in helper.get_chat_response_stream(1, "q", **kwargs)]

    await turn()
    assert helper.scheduled_locked == [False]

    await turn(request_context=_request_context(1000))
    fail = True
    with pytest.raises(RuntimeError):
        await turn()
    assert helper.scheduled_locked == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["interpret_image", "interpret_images", "interpret_image_stream"])
async def test_vision_turn_schedules_after_releasing_the_lock(entry):
    helper = _with_turn(_helper())

    async def locked_stream(*_args, **_kwargs):
        yield "answer", "1"

    helper._interpret_image_locked = AsyncMock(return_value=("answer", 1))
    helper._interpret_images_locked = AsyncMock(return_value=("answer", 1))
    helper._interpret_image_stream_locked = locked_stream

    if entry == "interpret_image_stream":
        assert [c async for c in helper.interpret_image_stream(1, object())] == [("answer", "1")]
    else:
        assert await getattr(helper, entry)(1, object()) == ("answer", 1)

    assert helper.scheduled_locked == [False]


@pytest.mark.asyncio
async def test_chat_turn_applies_ready_summary_and_fires_hook_once():
    helper = _helper(16, big_model_to_use=None, bot_language="en", n_choices=1, temperature=0.5,
                     presence_penalty=0.0, frequency_penalty=0.0, enable_functions=False)
    await _schedule(helper).task
    helper._db_call = AsyncMock(return_value=({"messages": []}, None, 0.5, 80, "s1"))
    helper._restore_saved_response_images = AsyncMock()
    helper._maybe_apply_auto_chat_mode = AsyncMock()
    helper._add_to_history = AsyncMock()
    helper.get_current_model_async = AsyncMock(return_value="model")
    helper.get_max_tokens = lambda *_args: 100
    helper._context_window = lambda _model: 100_000
    helper._dispatch_before_summarise_reset = AsyncMock()
    helper._apply_before_chat_request_mutators = AsyncMock(return_value=[])
    helper.check_chat_request_budget = lambda _messages, _tools, _model, max_tokens: max_tokens
    helper._create_chat_response_completion = AsyncMock()
    helper._dispatch_before_summarise_reset.assert_not_awaited()

    await helper._common_get_chat_response(1, "q", session_id="s1", user_id=7)

    helper._dispatch_before_summarise_reset.assert_awaited_once()
    assert helper.history_snapshot(1)[1]["content"] == PRIOR_SUMMARY_PREFIX + "ready summary"
    assert len(helper._summarise_window.calls) == 1
    assert helper._get_chat_states().peek(1).compaction_limits == ("model", 94_900)
