import ast
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


class _FakeEncoding:
    def encode(self, value):
        return list(value)


_tiktoken = types.ModuleType("tiktoken")
_tiktoken.encoding_for_model = lambda _model: _FakeEncoding()
_tiktoken.get_encoding = lambda _name: _FakeEncoding()
_install_module_if_missing("tiktoken", _tiktoken)

_markdown2 = types.ModuleType("markdown2")
_markdown2.markdown = lambda text, *args, **kwargs: text
_install_module_if_missing("markdown2", _markdown2)


def _retry(*args, **kwargs):
    def decorator(func):
        return func

    return decorator


_tenacity = types.ModuleType("tenacity")
_tenacity.retry = _retry
_tenacity.stop_after_attempt = lambda *args, **kwargs: None
_tenacity.wait_fixed = lambda *args, **kwargs: None
_tenacity.retry_if_exception_type = lambda *args, **kwargs: None
_install_module_if_missing("tenacity", _tenacity)

from bot import telegram_bot  # noqa: E402
from bot import usage_tracker  # noqa: E402
from bot.telegram_bot import ChatGPTTelegramBot, _BoundedLRU  # noqa: E402
from bot.usage_tracker import UsageTracker, _UsageSQLiteStore, _clear_store_cache  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


def _fake_to_thread_factory(calls):
    async def fake_to_thread(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", repr(func)))
        return func(*args, **kwargs)

    return fake_to_thread


def test_sqlite_store_shared_across_trackers_for_same_db_path(tmp_path, monkeypatch):
    _clear_store_cache()
    init_calls = []
    orig_init_schema = _UsageSQLiteStore._init_schema

    def tracked_init_schema(self):
        init_calls.append(self.db_path)
        return orig_init_schema(self)

    monkeypatch.setattr(_UsageSQLiteStore, "_init_schema", tracked_init_schema)

    t1 = UsageTracker(101, "alice", logs_dir=str(tmp_path))
    t2 = UsageTracker(102, "bob", logs_dir=str(tmp_path))
    # Relative / non-normalized path to the same directory should also hit cache
    t3 = UsageTracker(103, "carol", logs_dir=str(tmp_path / "." / ""))

    assert t1.store is t2.store
    assert t2.store is t3.store
    assert len(init_calls) == 1

    # Different directory gets its own store
    other_dir = tmp_path / "other"
    t4 = UsageTracker(104, "dave", logs_dir=str(other_dir))
    assert t4.store is not t1.store
    assert len(init_calls) == 2

    # Clearing cache causes a fresh store to be constructed
    _clear_store_cache()
    t5 = UsageTracker(105, "eve", logs_dir=str(tmp_path))
    assert t5.store is not t1.store
    assert len(init_calls) == 3


@pytest.mark.asyncio
async def test_usage_tracker_read_async_methods_match_sync_and_use_to_thread(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(usage_tracker.asyncio, "to_thread", _fake_to_thread_factory(calls))

    tracker = UsageTracker(42, "user", logs_dir=str(tmp_path))
    tracker.add_chat_tokens(1234, cost=0.25)
    tracker.add_image_request("1024x1024")
    tracker.add_transcription_seconds(95)
    tracker.add_vision_tokens(456)
    tracker.add_tts_request(789, "tts-1")

    assert await tracker.get_current_token_usage_async() == tracker.get_current_token_usage()
    assert await tracker.get_current_image_count_async() == tracker.get_current_image_count()
    assert (
        await tracker.get_current_transcription_duration_async()
        == tracker.get_current_transcription_duration()
    )
    assert await tracker.get_current_vision_tokens_async() == tracker.get_current_vision_tokens()
    assert await tracker.get_current_tts_usage_async() == tracker.get_current_tts_usage()

    assert calls == [
        "get_current_token_usage",
        "get_current_image_count",
        "get_current_transcription_duration",
        "get_current_vision_tokens",
        "get_current_tts_usage",
    ]


def test_bot_usage_and_plugin_menu_entries_are_bounded_lru():
    config = {
        "bot_language": "en",
        "enable_image_generation": False,
        "enable_tts_generation": False,
    }
    openai = MagicMock()
    openai.plugin_manager = MagicMock()
    db = MagicMock()

    bot = ChatGPTTelegramBot(config=config, openai=openai, db=db)

    assert isinstance(bot.usage, _BoundedLRU)
    assert bot.usage._maxsize == 4096
    assert isinstance(bot._user_plugin_menu_entries, _BoundedLRU)
    assert bot._user_plugin_menu_entries._maxsize == 4096

    # Verify LRU eviction works on a small _BoundedLRU
    small = _BoundedLRU(2)
    small[1] = "a"
    small[2] = "b"
    assert small.get(1) == "a"  # touches 1 -> 2 becomes LRU
    small[3] = "c"
    assert list(small.keys()) == [1, 3]


@pytest.mark.asyncio
async def test_ensure_usage_tracker_uses_to_thread_and_caches(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(telegram_bot.asyncio, "to_thread", _fake_to_thread_factory(calls))
    monkeypatch.setattr(
        telegram_bot,
        "make_usage_tracker",
        lambda cfg, uid, name: UsageTracker(uid, name, logs_dir=str(tmp_path)),
    )

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {}
    bot.usage = _BoundedLRU(4096)

    tracker1 = await bot._ensure_usage_tracker(77, "alice")
    tracker2 = await bot._ensure_usage_tracker(77, "alice")

    assert tracker1 is tracker2
    assert bot.usage[77] is tracker1
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_stats_uses_async_usage_queries(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(usage_tracker.asyncio, "to_thread", _fake_to_thread_factory(calls))
    monkeypatch.setattr(telegram_bot.asyncio, "to_thread", _fake_to_thread_factory(calls))
    monkeypatch.setattr(
        telegram_bot,
        "make_usage_tracker",
        lambda cfg, uid, name: UsageTracker(uid, name, logs_dir=str(tmp_path)),
    )

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {
        "allowed_user_ids": "*",
        "admin_user_ids": "-",
        "user_budgets": "*",
        "budget_period": "monthly",
        "guest_budget": 0.0,
        "bot_language": "en",
        "enable_image_generation": True,
        "enable_vision": True,
        "enable_tts_generation": True,
        "enable_transcription": True,
        "enable_quoting": False,
        "max_sessions": 5,
    }
    bot.usage = _BoundedLRU(4096)
    bot.db = SimpleNamespace(list_user_sessions=lambda uid: [])
    bot._db_call = AsyncMock(return_value=[])
    bot.openai = SimpleNamespace(
        plugin_manager=SimpleNamespace(collect_fragments=AsyncMock(return_value=[])),
    )

    message = SimpleNamespace(
        from_user=SimpleNamespace(id=55, name="alice"),
        message_id=1,
        is_topic_message=False,
        message_thread_id=None,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        message=message,
        effective_message=message,
        effective_chat=SimpleNamespace(id=55, type="private"),
        effective_user=message.from_user,
        callback_query=None,
        inline_query=None,
        edited_message=None,
    )

    await bot.stats(update, SimpleNamespace())

    assert calls.count("get_current_stats") == 1
    message.reply_text.assert_awaited_once()


def test_no_direct_sync_make_usage_tracker_calls_in_async_defs():
    source_path = pathlib.Path(__file__).resolve().parent.parent / "bot" / "telegram_bot.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    offenders = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self):
            self._async_stack = []

        def visit_AsyncFunctionDef(self, node):
            self._async_stack.append(node.name)
            self.generic_visit(node)
            self._async_stack.pop()

        def visit_FunctionDef(self, node):
            # Sync nested def inside async def is not directly on the event loop
            self._async_stack.append(None)
            self.generic_visit(node)
            self._async_stack.pop()

        def visit_Call(self, node):
            if self._async_stack and self._async_stack[-1] is not None:
                func = node.func
                if isinstance(func, ast.Name) and func.id == "make_usage_tracker":
                    offenders.append((self._async_stack[-1], node.lineno))
                elif isinstance(func, ast.Attribute) and func.attr == "make_usage_tracker":
                    offenders.append((self._async_stack[-1], node.lineno))
            self.generic_visit(node)

    _Visitor().visit(tree)
    assert offenders == [], f"Direct sync make_usage_tracker calls in async def: {offenders}"


def test_stats_uses_one_snapshot_without_changing_tracker(tmp_path, monkeypatch):
    tracker = UsageTracker(77, 'alice', logs_dir=str(tmp_path))
    tracker.add_chat_tokens(100)
    original_usage = tracker.usage
    snapshot = tracker._snapshot_usage
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return snapshot(*args, **kwargs)
    monkeypatch.setattr(tracker, '_snapshot_usage', counted)
    tokens, _, _, _, _, cost = tracker.get_current_stats()
    assert len(calls) == 1
    assert tracker.usage is original_usage
    assert tokens == (100, 100)
    assert cost['cost_today'] > 0


def test_stats_keeps_writers_out_between_cost_and_history(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    tracker = UsageTracker(77, 'alice', logs_dir=str(tmp_path))
    load_history = tracker.store.load_usage_history

    def writer_can_start():
        if not tracker._file_lock.acquire(blocking=False):
            return False
        tracker._file_lock.release()
        return True

    with ThreadPoolExecutor(max_workers=1) as writer:
        def read_history(*args, **kwargs):
            assert not writer.submit(writer_can_start).result()
            return load_history(*args, **kwargs)

        monkeypatch.setattr(tracker.store, 'load_usage_history', read_history)
        tracker.get_current_stats()
        assert writer.submit(writer_can_start).result()
