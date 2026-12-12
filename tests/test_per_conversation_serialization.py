import asyncio
import importlib.util
import io
import sys
import types
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image


_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


_tiktoken = types.ModuleType("tiktoken")
_tiktoken.encoding_for_model = lambda _model: FakeEncoding()
_tiktoken.get_encoding = lambda _name: FakeEncoding()
_install_module_if_missing("tiktoken", _tiktoken)

_pydub = types.ModuleType("pydub")
_pydub.AudioSegment = object
_install_module_if_missing("pydub", _pydub)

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
from bot.request_context import RequestContext  # noqa: E402
from bot.telegram_bot import ChatGPTTelegramBot  # noqa: E402
from tests.fakes import FakeEncoding  # noqa: E402

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


class FakePluginManager:
    db = None

    def get_plugin(self, name):
        return None

    def set_db(self, db):
        self.db = db

    def disabled_plugins_for_user(self, user_id):
        return set()

    def is_plugin_disabled_for_user(self, plugin_name, user_id):
        return False

    async def dispatch_observe(self, event_name, payload, *, user_id=None):
        return None

    async def dispatch_blocking(self, event_name, payload, *, user_id=None):
        return []


class SequencingDB:
    def __init__(self):
        self.active_by_chat = defaultdict(int)
        self.overlaps = []
        self.load_calls = []
        self.save_calls = []
        self.created_sessions = []
        self.active_session_id = "session-1"
        self.create_session_result = "session-new"
        self.oldest_session_ids = []
        self.oldest_session_requests = []
        self.oldest_session_excludes = []
        self.deleted_session_ids = []

    def get_active_session_id(self, user_id):
        return self.active_session_id

    async def get_active_session_id_async(self, user_id):
        return self.get_active_session_id(user_id)

    def get_conversation_context(self, chat_id, session_id=None, *args, **kwargs):
        self.load_calls.append(chat_id)
        if self.active_by_chat[chat_id]:
            self.overlaps.append(chat_id)
        self.active_by_chat[chat_id] += 1
        return {"messages": []}, "HTML", 0.8, 100, session_id or self.active_session_id

    async def get_conversation_context_async(self, chat_id, session_id=None, *args, **kwargs):
        return self.get_conversation_context(chat_id, session_id, *args, **kwargs)

    def save_conversation_context(self, chat_id, *args, **kwargs):
        self.save_calls.append(chat_id)
        self.active_by_chat[chat_id] -= 1

    async def save_conversation_context_async(self, chat_id, *args, **kwargs):
        return self.save_conversation_context(chat_id, *args, **kwargs)

    def get_user_images(self, user_id, chat_id, limit=1):
        return []

    async def get_user_images_async(self, user_id, chat_id, limit=1):
        return self.get_user_images(user_id, chat_id, limit=limit)

    def get_oldest_session_ids_for_limit(self, user_id, max_sessions=None, exclude_session_ids=None):
        excluded = set(exclude_session_ids or [])
        self.oldest_session_requests.append({
            "user_id": user_id,
            "max_sessions": max_sessions,
            "exclude_session_ids": tuple(exclude_session_ids or ()),
        })
        self.oldest_session_excludes.append(tuple(exclude_session_ids or ()))
        return [session_id for session_id in self.oldest_session_ids if session_id not in excluded]

    async def get_oldest_session_ids_for_limit_async(self, user_id, max_sessions=None, exclude_session_ids=None):
        return self.get_oldest_session_ids_for_limit(
            user_id,
            max_sessions=max_sessions,
            exclude_session_ids=exclude_session_ids,
        )

    def delete_sessions_by_ids(self, user_id, session_ids):
        self.deleted_session_ids.append((user_id, list(session_ids)))
        deleted = set(session_ids)
        self.oldest_session_ids = [
            session_id for session_id in self.oldest_session_ids
            if session_id not in deleted
        ]
        return True

    async def delete_sessions_by_ids_async(self, user_id, session_ids):
        return self.delete_sessions_by_ids(user_id, session_ids)

    def create_session(self, user_id, **kwargs):
        self.created_sessions.append({"user_id": user_id, **kwargs})
        if self.create_session_result:
            self.active_session_id = self.create_session_result
        return self.create_session_result

    async def create_session_async(self, user_id, *args, **kwargs):
        return self.create_session(user_id, **kwargs)


class DelayedOpenAI:
    def __init__(self, db):
        self.db = db
        self.plugin_manager = FakePluginManager()
        self.active_calls = 0
        self.max_parallel_calls = 0
        self.parallel_start = None
        self.started = asyncio.Event()
        self.requests = []
        self.model_calls = []
        self.cleared_states = []

    def get_current_model(self, user_id, session_id=None):
        self.model_calls.append((user_id, session_id))
        return "gpt-test"

    async def get_current_model_async(self, user_id, session_id=None):
        return self.get_current_model(user_id, session_id=session_id)

    async def should_force_non_stream_first_turn_async(self, chat_id, user_id):
        return False

    async def prepare_chat_mode(self, chat_id, query, user_id, session_id=None, conversation_state_key=None):
        return False

    async def get_chat_response(self, *, chat_id, query, **kwargs):
        self.requests.append({"chat_id": chat_id, "query": query, **kwargs})
        self.active_calls += 1
        self.max_parallel_calls = max(self.max_parallel_calls, self.active_calls)
        self.started.set()
        self.db.get_conversation_context(chat_id)
        try:
            if self.parallel_start is not None:
                await asyncio.wait_for(self.parallel_start.wait(), timeout=5)
            else:
                await asyncio.sleep(0.05)
            return f"response for {query}", 1
        finally:
            self.db.save_conversation_context(chat_id)
            self.active_calls -= 1

    def _clear_chat_state(self, state_key):
        self.cleared_states.append(state_key)

    def evict(self, state_key):
        self._clear_chat_state(state_key)

    @contextmanager
    def chat_state_scope(self, state_key):
        yield

    async def interpret_images(self, chat_id, fileobjs, *, prompt=None, user_id=None,
                               image_file_ids=None, session_id=None):
        self.requests.append({
            "chat_id": chat_id,
            "query": prompt,
            "image_file_ids": image_file_ids,
            "session_id": session_id,
        })
        self.active_calls += 1
        self.max_parallel_calls = max(self.max_parallel_calls, self.active_calls)
        self.started.set()
        self.db.get_conversation_context(chat_id)
        try:
            await asyncio.sleep(0.05)
            return f"vision response for {prompt}", 1
        finally:
            self.db.save_conversation_context(chat_id)
            self.active_calls -= 1


class FakeMessage:
    def __init__(self, chat_id, user_id, message_id, text):
        self.chat_id = chat_id
        self.message_id = message_id
        self.text = text
        self.via_bot = None
        self.reply_to_message = None
        self.from_user = SimpleNamespace(id=user_id, name=f"User {user_id}")
        self.is_topic_message = False
        self.message_thread_id = None
        self.reply_text_calls = []

    async def reply_text(self, **kwargs):
        self.reply_text_calls.append(kwargs)
        return SimpleNamespace(chat_id=self.chat_id, message_id=900 + len(self.reply_text_calls))

    def parse_entities(self, types=None):
        return {}


class FakeUpdate:
    def __init__(self, message):
        self.edited_message = None
        self.message = message
        self.effective_message = message
        self.effective_chat = SimpleNamespace(id=message.chat_id, type="private")
        self.effective_user = message.from_user
        self.callback_query = None


class FakeCallbackQuery:
    def __init__(self, data, chat_id=1234, user_id=42):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id, name=f"User {user_id}")
        self.message = SimpleNamespace(chat_id=chat_id)
        self.answer_calls = []
        self.edit_message_text_calls = []

    async def answer(self, *args, **kwargs):
        self.answer_calls.append({"args": args, "kwargs": kwargs})

    async def edit_message_text(self, **kwargs):
        self.edit_message_text_calls.append(kwargs)


class FakeCallbackUpdate:
    def __init__(self, data, chat_id=1234, user_id=42):
        self.callback_query = FakeCallbackQuery(data, chat_id=chat_id, user_id=user_id)
        self.message = None
        self.effective_message = self.callback_query.message
        self.effective_chat = SimpleNamespace(id=chat_id, type="private")
        self.effective_user = self.callback_query.from_user


def _make_context():
    return SimpleNamespace(bot=SimpleNamespace(id=999))


def _make_bot():
    db = SequencingDB()
    openai = DelayedOpenAI(db)
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {
        "allowed_user_ids": "*",
        "bot_language": "en",
        "enable_image_generation": False,
        "enable_quoting": False,
        "enable_vision": False,
        "stream": False,
        "token_price": 0.0,
        "max_sessions": 5,
    }
    bot.db = db
    bot.openai = openai
    bot.last_message = {}
    bot.usage = {}
    bot.buffer_lock = asyncio.Lock()
    bot.message_buffer = {}
    bot._conversation_locks = {}
    bot._conversation_locks_guard = asyncio.Lock()
    return bot, db, openai


async def _run_without_indicator(update, context, coroutine, chat_action, is_inline=False):
    return await coroutine()


@pytest.mark.asyncio
async def test_reentrant_process_buffer_does_not_clear_active_processing_flag():
    bot = object.__new__(ChatGPTTelegramBot)
    bot.buffer_lock = asyncio.Lock()
    bot.message_buffer = {
        1234: {
            "messages": [],
            "processing": True,
            "timer": None,
        }
    }

    await bot.process_buffer(1234)

    assert bot.message_buffer[1234]["processing"] is True


@pytest.mark.asyncio
async def test_same_conversation_key_updates_are_serialized(monkeypatch):
    monkeypatch.setattr(telegram_bot, "wrap_with_indicator", _run_without_indicator)
    bot, db, openai = _make_bot()
    first = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=1, text="first"))
    second = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=2, text="second"))

    await asyncio.gather(
        bot.process_message("first", first, _make_context()),
        bot.process_message("second", second, _make_context()),
    )

    assert db.overlaps == []
    request_contexts = [request["request_context"] for request in openai.requests]
    assert all(isinstance(context, RequestContext) for context in request_contexts)
    assert {
        (context.message_id, context.user_id)
        for context in request_contexts
    } == {(1, 42), (2, 42)}


@pytest.mark.asyncio
async def test_different_conversation_keys_can_process_independently(monkeypatch):
    monkeypatch.setattr(telegram_bot, "wrap_with_indicator", _run_without_indicator)
    bot, db, openai = _make_bot()
    openai.parallel_start = asyncio.Barrier(2)
    first = FakeUpdate(FakeMessage(chat_id=1001, user_id=101, message_id=1, text="first"))
    second = FakeUpdate(FakeMessage(chat_id=2002, user_id=202, message_id=1, text="second"))

    await asyncio.gather(
        bot.process_message("first", first, _make_context()),
        bot.process_message("second", second, _make_context()),
    )

    assert db.overlaps == []
    assert set(db.load_calls) == {1001, 2002}
    assert set(db.save_calls) == {1001, 2002}
    assert openai.max_parallel_calls >= 2


@pytest.mark.asyncio
async def test_process_message_pins_active_session_before_later_session_change(monkeypatch):
    monkeypatch.setattr(telegram_bot, "wrap_with_indicator", _run_without_indicator)
    bot, db, openai = _make_bot()

    async def switch_session_mid_turn(*args, **kwargs):
        db.active_session_id = "session-new"
        return False

    bot._try_handle_plugin_prompt = AsyncMock(side_effect=switch_session_mid_turn)
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=3, text="first"))

    await bot.process_message("first", update, _make_context())

    request = openai.requests[0]
    assert request["session_id"] == "session-1"
    assert request["request_context"].session_id == "session-1"
    assert openai.model_calls == [(42, "session-1")]


def test_inflight_session_protection_is_reference_counted():
    bot, _db, _openai = _make_bot()

    bot._remember_inflight_session(42, "session-1")
    bot._remember_inflight_session(42, "session-1")
    bot._forget_inflight_session(42, "session-1")

    assert bot._protected_session_ids(42) == {"session-1"}

    bot._forget_inflight_session(42, "session-1")

    assert not bot._protected_session_ids(42)


@pytest.mark.asyncio
async def test_parallel_session_keeps_early_plugin_prompt_route_enabled():
    bot, _db, openai = _make_bot()
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=11, text="plugin prompt"))
    bot._try_handle_plugin_prompt = AsyncMock(return_value=True)

    await bot.process_message(
        "plugin prompt",
        update,
        _make_context(),
        session_id="session-new",
        conversation_lock_key=(42, "session-new"),
        conversation_state_key=(42, "session-new"),
    )

    bot._try_handle_plugin_prompt.assert_awaited_once()
    assert openai.requests == []


@pytest.mark.asyncio
async def test_early_plugin_prompt_route_does_not_create_empty_session():
    bot, db, openai = _make_bot()
    db.active_session_id = None
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=12, text="plugin prompt"))
    bot._try_handle_plugin_prompt = AsyncMock(return_value=True)

    await bot.process_message("plugin prompt", update, _make_context())

    bot._try_handle_plugin_prompt.assert_awaited_once()
    assert db.load_calls == []
    assert db.created_sessions == []
    assert openai.requests == []


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (1, 1)).save(buf, format="PNG")
    return buf.getvalue()


class FakeInlineCallbackQuery:
    def __init__(self, data, user_id=42, name="User 42"):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id, name=name)
        self.inline_message_id = "inline-msg-1"
        self.message = None
        self.answer = AsyncMock()


class FakeInlineCallbackUpdate:
    def __init__(self, data, user_id=42, name="User 42"):
        self.callback_query = FakeInlineCallbackQuery(data, user_id=user_id, name=name)
        self.message = None
        self.effective_chat = None
        self.effective_user = self.callback_query.from_user
        self.effective_message = None


@pytest.mark.asyncio
async def test_vision_media_group_serializes_with_process_message(monkeypatch):
    # T13 §3.1: _process_vision_media_group must take the same per-conversation lock
    # as process_message, otherwise a concurrent text prompt from the same user races
    # it over self.openai.conversations. Repro is db.overlaps staying non-empty.
    monkeypatch.setattr(telegram_bot, "wrap_with_indicator", _run_without_indicator)
    bot, db, openai = _make_bot()
    bot.config["enable_vision"] = True
    bot.config["enable_vision_follow_up_questions"] = False
    bot.application = None
    db.save_image_async = AsyncMock()

    png_bytes = _make_png_bytes()

    async def get_file(file_id):
        return SimpleNamespace(download_as_bytearray=AsyncMock(return_value=png_bytes))

    vision_context = SimpleNamespace(bot=SimpleNamespace(id=999, get_file=get_file))
    vision_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=5, text=None))
    item = {
        "update": vision_update,
        "context": vision_context,
        "chat_id": 1234,
        "user_id": 42,
        "message_id": 5,
        "message_timestamp": 1000.0,
        "caption": "Describe this",
        "is_forwarded": False,
        "file_id": "file-1",
    }
    text_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=6, text="hello"))

    await asyncio.gather(
        bot._process_vision_media_group([item]),
        bot.process_message("hello", text_update, _make_context()),
    )

    assert db.overlaps == []


@pytest.mark.asyncio
async def test_inline_callback_is_independent_of_private_process_message(monkeypatch):
    # Both requests belong to the same user. Only the private turn touches the conversation.
    monkeypatch.setattr(telegram_bot, "wrap_with_indicator", _run_without_indicator)
    bot, db, openai = _make_bot()
    bot.check_allowed_and_within_budget = AsyncMock(return_value=True)
    bot.inline_queries_cache = {"unique-1": "inline question"}
    openai.config = {"model": "test"}
    openai.chat_completion = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="isolated answer"))], usage=None,
    ))

    inline_update = FakeInlineCallbackUpdate("gpt:unique-1", user_id=42)
    inline_context = SimpleNamespace(bot=SimpleNamespace(id=999, edit_message_text=AsyncMock()))
    # Same chat_id as user_id reproduces the private-chat conversation key collision
    # (get_conversation_key returns effective_user.id for non-group chats).
    text_update = FakeUpdate(FakeMessage(chat_id=42, user_id=42, message_id=7, text="hello"))

    await asyncio.gather(
        bot.handle_callback_inline_query(inline_update, inline_context),
        bot.process_message("hello", text_update, _make_context()),
    )

    assert openai.chat_completion.await_args.kwargs["messages"] == [{"role": "user", "content": "inline question"}]
    assert "isolated answer" in inline_context.bot.edit_message_text.await_args.kwargs["text"]
    assert db.overlaps == []


@pytest.mark.asyncio
async def test_first_text_binds_active_turn_and_protects_session(monkeypatch):
    bot, db, openai = _make_bot()
    db.active_session_id = None
    db.create_session_result = "first-session"
    openai.parallel_start = asyncio.Event()
    monkeypatch.setattr("bot.telegram_bot.wrap_with_indicator", _run_without_indicator)
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=23, text="hello"))
    task = asyncio.create_task(bot.process_message("hello", update, _make_context()))
    try:
        await asyncio.wait_for(openai.started.wait(), timeout=5)
        _, turn = bot._find_active_turn_for_chat(1234)
        assert turn["session_id"] == "first-session"
        assert "first-session" in bot._protected_session_ids(42)
    finally:
        openai.parallel_start.set()
        await task
    assert "first-session" not in bot._protected_session_ids(42)
