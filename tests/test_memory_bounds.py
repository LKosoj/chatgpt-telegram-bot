from __future__ import annotations

import asyncio
import datetime
import json
import logging
from types import SimpleNamespace

import pytest

from bot.conversation_state import ChatStateRegistry, _FieldView
from bot.openai_helper import OpenAIHelper
from bot.session_logger import (
    DEFAULT_MAX_STATS_ENTRIES,
    DEFAULT_QUEUE_MAXSIZE,
    SessionLogger,
)
from bot.session_otel import (
    MAX_ACTIVE_TURN_SPANS,
    TURN_SPAN_TTL_SECONDS,
    _OtelBridge,
)


# ---------------------------------------------------------------------------
# 1. SessionLogger: bounded queue & bounded _stats
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_logger_queue_drops_gracefully_on_overflow(tmp_path, caplog, monkeypatch):
    """When the writer cannot keep up, record() drops events instead of raising or growing unbounded."""
    import threading
    import bot.session_logger as session_logger_mod

    real_write_line = session_logger_mod._write_line
    loop = asyncio.get_running_loop()
    gate = threading.Event()
    write_started = asyncio.Event()

    def slow_write_line(path: str, line: str, max_file_bytes: int = 0) -> None:
        loop.call_soon_threadsafe(write_started.set)
        gate.wait(timeout=5.0)
        real_write_line(path, line, max_file_bytes)

    monkeypatch.setattr(session_logger_mod, "_write_line", slow_write_line)

    slog = SessionLogger(True, str(tmp_path), queue_maxsize=2)
    assert slog.queue_maxsize == 2

    with caplog.at_level(logging.WARNING, logger="bot.session_logger"):
        # First event wakes writer and blocks inside slow_write_line
        slog.record({"type": "custom", "user_id": 1, "session_id": "s1", "seq": 0})
        await asyncio.wait_for(write_started.wait(), timeout=2.0)

        # Next 2 events fill the bounded queue (maxsize=2)
        slog.record({"type": "custom", "user_id": 1, "session_id": "s1", "seq": 1})
        slog.record({"type": "custom", "user_id": 1, "session_id": "s1", "seq": 2})
        assert slog._dropped_events == 0

        # Subsequent events overflow the queue: dropped without raising
        for seq in range(3, 8):
            slog.record({"type": "custom", "user_id": 1, "session_id": "s1", "seq": seq})

        assert slog._dropped_events == 5
        assert slog._queue is not None
        assert slog._queue.qsize() == 2

        # Warning is rate-limited (only 1 warning emitted for the burst)
        drop_warnings = [r for r in caplog.records if "queue full" in r.message]
        assert len(drop_warnings) == 1

    # Release writer and verify queued events flush cleanly on close()
    gate.set()
    await slog.close()

    jsonl_path = tmp_path / "1" / "s1.jsonl"
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert [entry["seq"] for entry in lines] == [0, 1, 2]


def test_session_logger_stats_bounded_lru(tmp_path):
    """_stats evicts the oldest unflushed session keys once max_stats_entries is reached."""
    slog = SessionLogger(True, str(tmp_path), max_stats_entries=3)
    assert slog.max_stats_entries == 3

    slog.record({"type": "turn_end", "user_id": 1, "session_id": "s1", "wall_ms": 10})
    slog.record({"type": "turn_end", "user_id": 1, "session_id": "s2", "wall_ms": 10})
    slog.record({"type": "turn_end", "user_id": 1, "session_id": "s3", "wall_ms": 10})
    assert list(slog._stats.keys()) == [("1", "s1"), ("1", "s2"), ("1", "s3")]

    # Touch s1 so s2 becomes the least-recently-used key
    slog.record({"type": "turn_end", "user_id": 1, "session_id": "s1", "wall_ms": 20})
    slog.record({"type": "turn_end", "user_id": 1, "session_id": "s4", "wall_ms": 10})

    assert len(slog._stats) == 3
    assert ("1", "s2") not in slog._stats
    assert list(slog._stats.keys()) == [("1", "s3"), ("1", "s1"), ("1", "s4")]
    assert slog._stats[("1", "s1")].turns == 2


def test_session_logger_default_bounds(tmp_path):
    slog = SessionLogger(False, str(tmp_path))
    assert slog.queue_maxsize == DEFAULT_QUEUE_MAXSIZE
    assert slog.max_stats_entries == DEFAULT_MAX_STATS_ENTRIES


# ---------------------------------------------------------------------------
# 2. _OtelBridge: bounded _turn_spans (capacity + stale TTL eviction)
# ---------------------------------------------------------------------------


class _FakeSpan:
    def __init__(self, name: str, start_time: int):
        self.name = name
        self.start_time = start_time
        self.attributes: dict = {}
        self.status = None
        self.ended = False
        self.end_time: int | None = None

    def set_attribute(self, key: str, value) -> None:
        self.attributes[key] = value

    def set_status(self, status) -> None:
        self.status = status

    def add_event(self, name: str, attributes=None, timestamp=None) -> None:
        pass

    def end(self, end_time=None) -> None:
        self.ended = True
        self.end_time = end_time


class _FakeTracer:
    def __init__(self):
        self.spans: list[_FakeSpan] = []

    def start_span(self, name: str, context=None, start_time=None) -> _FakeSpan:
        span = _FakeSpan(name, start_time)
        self.spans.append(span)
        return span


class _FakeStatusCode:
    ERROR = "ERROR"


class _FakeStatus:
    def __init__(self, code, description=""):
        self.code = code
        self.description = description


def _make_otel_bridge(**kwargs) -> tuple[_OtelBridge, _FakeTracer]:
    tracer = _FakeTracer()
    provider = SimpleNamespace(force_flush=lambda timeout_ms=5000: True, shutdown=lambda: None)
    bridge = _OtelBridge(
        provider=provider,
        tracer=tracer,
        set_span_in_context=lambda span: span,
        status_cls=_FakeStatus,
        status_code_cls=_FakeStatusCode,
        **kwargs,
    )
    return bridge, tracer


def test_otel_bridge_evicts_excess_turn_spans_by_capacity():
    bridge, tracer = _make_otel_bridge(max_active_turn_spans=3, turn_span_ttl_seconds=3600.0)

    for i in range(5):
        bridge.on_event({"type": "turn_start"}, user_id=1, session_id="s1", turn_id=f"t{i}")

    assert len(bridge._turn_spans) == 3
    assert list(bridge._turn_spans.keys()) == ["t2", "t3", "t4"]

    # Evicted spans t0 and t1 were cleanly closed and marked orphaned with ERROR status
    for idx in (0, 1):
        span = tracer.spans[idx]
        assert span.ended is True
        assert span.attributes.get("orphaned") is True
        assert span.status is not None
        assert span.status.code == _FakeStatusCode.ERROR
        assert span.status.description == "turn_span_capacity_exceeded"

    # Active spans t2..t4 remain open
    for idx in (2, 3, 4):
        assert tracer.spans[idx].ended is False


def test_otel_bridge_evicts_stale_turn_spans_by_ttl(monkeypatch):
    now_ns = 1_000_000_000_000
    monkeypatch.setattr("bot.session_otel.time.time_ns", lambda: now_ns)

    bridge, tracer = _make_otel_bridge(max_active_turn_spans=10, turn_span_ttl_seconds=60.0)

    bridge.on_event({"type": "turn_start"}, user_id=1, session_id="s1", turn_id="t-old")
    now_ns += 30 * 1_000_000_000
    bridge.on_event({"type": "turn_start"}, user_id=1, session_id="s1", turn_id="t-fresh")

    # Advance past t-old's 60s TTL (total 65s since t-old, 35s since t-fresh)
    now_ns += 35 * 1_000_000_000
    bridge.on_event({"type": "turn_start"}, user_id=1, session_id="s1", turn_id="t-new")

    assert "t-old" not in bridge._turn_spans
    assert "t-fresh" in bridge._turn_spans
    assert "t-new" in bridge._turn_spans

    old_span = tracer.spans[0]
    assert old_span.ended is True
    assert old_span.end_time == now_ns
    assert old_span.attributes.get("orphaned") is True
    assert old_span.status is not None
    assert old_span.status.description == "turn_span_ttl_exceeded"
    assert tracer.spans[1].ended is False
    assert tracer.spans[2].ended is False


def test_otel_bridge_default_bounds():
    bridge, _ = _make_otel_bridge()
    assert bridge._max_active_turn_spans == MAX_ACTIVE_TURN_SPANS
    assert bridge._turn_span_ttl_ns == int(TURN_SPAN_TTL_SECONDS * 1_000_000_000)


# ---------------------------------------------------------------------------
# 3. ChatStateRegistry & OpenAIHelper: tool_routing consolidated into state
# ---------------------------------------------------------------------------


def test_chat_state_registry_evicts_tool_routing():
    registry = ChatStateRegistry(max_states=2, sweep_min_interval_seconds=0.0)
    view = _FieldView(registry, "tool_routing", None)
    sentinel = SimpleNamespace(active_plugins=["web"])

    view[100] = sentinel
    assert registry.peek(100).tool_routing is sentinel
    assert view[100] is sentinel
    assert 100 in view

    # Direct evict drops tool_routing together with the rest of the record
    assert registry.evict(100) is True
    assert 100 not in view
    assert view.get(100) is None

    # Sweep evicts over-capacity / idle entries including tool_routing
    now = datetime.datetime(2026, 1, 1, 12, 0, 0)
    for cid in (1, 2, 3):
        state = registry.get_or_create(cid)
        state.last_updated = now
        view[cid] = SimpleNamespace(active_plugins=[f"p{cid}"])

    evicted = registry.sweep(now, max_age_minutes=60.0)
    assert evicted == 1
    assert 1 not in view
    assert 2 in view and 3 in view


def test_openai_helper_tool_routing_uses_chat_state_registry():
    helper = object.__new__(OpenAIHelper)
    routing = SimpleNamespace(active_plugins=["agent_tools"])

    store = helper._tool_routing_store()
    assert isinstance(store, _FieldView)
    store[42] = routing
    helper._chat_request_models[42] = "gpt-test"

    assert helper._get_chat_states().peek(42).tool_routing is routing
    assert helper._chat_request_tool_routing[42] is routing

    # _clear_chat_state evicts tool_routing along with request_model
    helper._clear_chat_state(42)
    assert 42 not in helper._chat_request_tool_routing
    assert 42 not in helper._chat_request_models
    assert helper._tool_routing_store().pop(42, None) is None

    # Whole-dict assignment via setter stays backed by ChatStateRegistry
    other = SimpleNamespace(active_plugins=["memory"])
    helper._chat_request_tool_routing = {99: other}
    assert helper._get_chat_states().peek(99).tool_routing is other
    assert helper._tool_routing_store().pop(99, None) is other
    assert 99 not in helper._chat_request_tool_routing
