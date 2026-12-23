import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import openai_tool_handler
from bot.i18n import localized_text
from bot.openai_helper import OpenAIHelper
from bot.request_context import RequestContext
from bot.steering import SteeringMessage, SteeringQueue
from bot.telegram_bot import ChatGPTTelegramBot
from bot.telegram import media_controller


@pytest.fixture(autouse=True)
def restore_session_activity():
    from bot.session_activity import _active_sessions, session_activity_lock
    with session_activity_lock:
        before = _active_sessions.copy()
    yield
    with session_activity_lock:
        _active_sessions.clear()
        _active_sessions.update(before)


# ---------------------------------------------------------------------------
# Minimal fakes
# ---------------------------------------------------------------------------

class FakeUser:
    def __init__(self, user_id: int, name: str = "tester"):
        self.id = user_id
        self.name = name


class FakeChat:
    def __init__(self, chat_id: int, chat_type: str = "private"):
        self.id = chat_id
        self.type = chat_type


class FakeMessage:
    def __init__(
        self,
        *,
        chat_id: int = 1234,
        user_id: int = 42,
        message_id: int = 1,
        text: str = "hello",
        chat_type: str = "private",
        reply_to_message=None,
        timestamp: float = 1000.0,
        caption: str | None = None,
        photo=None,
        effective_attachment=None,
    ):
        self.chat_id = chat_id
        self.from_user = FakeUser(user_id)
        self.message_id = message_id
        self.text = text
        self.caption = caption
        self.photo = photo if photo is not None else []
        self.document = None
        self.effective_attachment = effective_attachment
        self.reply_to_message = reply_to_message
        self.via_bot = None
        self.is_topic_message = False
        self.message_thread_id = None
        self.forward_origin = None
        self.forward_date = None
        self.forward_from = None
        self.forward_from_chat = None
        self.forward_sender_name = None
        self.media_group_id = None
        self.chat = FakeChat(chat_id, chat_type=chat_type)
        self.date = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        self.reply_text_calls = []

    def parse_entities(self, types=None):
        return {}

    async def reply_text(self, **kwargs):
        self.reply_text_calls.append(kwargs)
        return SimpleNamespace(message_id=kwargs.get("reply_to_message_id") or 999)


class FakeUpdate:
    def __init__(self, message: FakeMessage):
        self.message = message
        self.effective_message = message
        self.effective_chat = message.chat
        self.effective_user = message.from_user
        self.edited_message = None


def _make_context(bot_id: int = 777):
    return SimpleNamespace(
        bot=SimpleNamespace(
            id=bot_id,
            send_chat_action=AsyncMock(),
            send_message=AsyncMock(),
            get_file=AsyncMock(),
        )
    )


def _make_bot(openai=None):
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {
        "bot_language": "en",
        "group_trigger_keyword": "@bot",
        "show_usage": False,
        "enable_image_generation": False,
        "enable_vision": True,
        "enable_vision_follow_up_questions": False,
        "enable_transcription": True,
        "ignore_group_transcriptions": True,
        "ignore_group_vision": False,
        "enable_quoting": False,
        "n_choices": 1,
        "stream": False,
        "token_price": 0.0,
        "max_sessions": 5,
    }
    bot.db = SimpleNamespace(
        get_active_session_id=MagicMock(return_value="session-1"),
        get_active_session_id_async=AsyncMock(return_value="session-1"),
        get_session_details_async=AsyncMock(return_value={"session_name": "Test session"}),
        get_user_images=MagicMock(return_value=[]),
        get_user_images_async=AsyncMock(return_value=[]),
        cleanup_old_images=MagicMock(),
        cleanup_old_images_async=AsyncMock(),
        save_image=MagicMock(),
        save_image_async=AsyncMock(),
    )
    if openai is None:
        helper = object.__new__(OpenAIHelper)
        helper.config = {"model": "gpt-4o", "max_sessions": 5}
        helper.plugin_manager = SimpleNamespace(get_plugin=MagicMock(return_value=None))
        openai = helper
    bot.openai = openai
    bot.last_message = {}
    bot.usage = {}
    bot.buffer_lock = asyncio.Lock()
    bot.buffer_timeout = 0.01
    bot.message_buffer = {}
    bot._conversation_locks = {}
    bot._conversation_locks_guard = asyncio.Lock()
    bot._inflight_session_ids = {}
    bot.check_allowed_and_within_budget = AsyncMock(return_value=True)
    bot._get_user_language_async = AsyncMock(return_value="en")
    return bot


# ---------------------------------------------------------------------------
# 1. SteeringQueue unit tests
# ---------------------------------------------------------------------------

def test_steering_queue_fifo_and_session_filtering():
    q = SteeringQueue()
    m1 = SteeringMessage(text="first", raw_text="first", chat_id=10, session_id="s1")
    m2 = SteeringMessage(text="other", raw_text="other", chat_id=10, session_id="s2")
    m3 = SteeringMessage(text="any", raw_text="any", chat_id=10, session_id=None)
    m4 = SteeringMessage(text="second", raw_text="second", chat_id=10, session_id="s1")

    assert q.enqueue(10, m1) == 1
    assert q.enqueue(10, m2) == 2
    assert q.enqueue(10, m3) == 3
    assert q.enqueue(10, m4) == 4

    assert q.has_pending(10, session_id="s1") is True
    assert q.has_pending(10, session_id="s2") is True
    assert q.has_pending(999) is False

    drained_s1 = q.drain(10, session_id="s1")
    assert [m.text for m in drained_s1] == ["first", "any", "second"]
    # s2 item remains in place
    assert q.has_pending(10, session_id="s1") is False
    assert q.has_pending(10, session_id="s2") is True

    # Draining with session_id=None drains remaining items and cleans empty key
    drained_rest = q.drain(10)
    assert [m.text for m in drained_rest] == ["other"]
    assert q.has_pending(10) is False
    assert 10 not in q._queues


def test_steering_queue_clear():
    q = SteeringQueue()
    q.enqueue(10, SteeringMessage(text="a", raw_text="a", chat_id=10))
    assert q.has_pending(10) is True
    q.clear(10)
    assert q.has_pending(10) is False
    assert q.drain(10) == []


# ---------------------------------------------------------------------------
# 2. OpenAIHelper public steering API
# ---------------------------------------------------------------------------

def test_openai_helper_steering_api_and_append_to_history():
    helper = object.__new__(OpenAIHelper)
    helper.config = {"model": "gpt-4o"}

    count = helper.enqueue_steering_message(
        100,
        "use metric units",
        raw_text="@bot use metric units",
        user_id=42,
        session_id="s1",
    )
    assert count == 1
    items = helper.drain_steering_messages(100, session_id="s1")
    assert len(items) == 1
    assert items[0].text == "use metric units"
    assert items[0].raw_text == "@bot use metric units"

    helper.append_steering_to_history(100, ["  first note  ", "", "   ", "second note"])
    history = helper.history_snapshot(100)
    assert history == [
        {"role": "user", "content": "first note"},
        {"role": "user", "content": "second note"},
    ]
    assert helper._get_chat_states().get_or_create(100).message_seq == 2


@pytest.mark.asyncio
async def test_openai_helper_reset_chat_history_preserves_steering_unless_explicit():
    helper = object.__new__(OpenAIHelper)
    helper.config = {"model": "gpt-4o", "max_sessions": 5}
    helper.db = SimpleNamespace(
        get_conversation_context=MagicMock(return_value=({"messages": [{"role": "system", "content": "sys"}]}, "MARKDOWN", 0.7, 80, 1)),
        get_conversation_context_async=AsyncMock(return_value=({"messages": [{"role": "system", "content": "sys"}]}, "MARKDOWN", 0.7, 80, 1)),
        save_conversation_context=MagicMock(),
        save_conversation_context_async=AsyncMock(),
    )
    helper._persist_conversation_context = AsyncMock()
    helper.enqueue_steering_message(100, "active clarification", session_id="s1")

    # Mid-turn reset_chat_history() must NOT wipe pending steering
    await helper.reset_chat_history(100, session_id="s1")
    assert helper._get_steering_queue().has_pending(100, session_id="s1") is True

    # Explicit reset (clear_steering=True) MUST clear pending steering
    await helper.reset_chat_history(100, session_id="s1", clear_steering=True)
    assert helper.drain_steering_messages(100) == []


# ---------------------------------------------------------------------------
# 3. prompt() when busy: private + group chats
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_prompt_when_busy_private_chat_enqueues_steering_without_buttons():
    bot = _make_bot()
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=7, text="actually use Python"))

    await bot.prompt(update, _make_context())

    assert bot.message_buffer[1234]["messages"] == []
    drained = bot.openai.drain_steering_messages(1234, session_id="session-1")
    assert len(drained) == 1
    assert drained[0].text == "actually use Python"
    assert drained[0].raw_text == "actually use Python"
    assert len(update.message.reply_text_calls) == 1
    reply = update.message.reply_text_calls[0]
    assert reply["text"] == localized_text("steering_message_accepted", "en")
    assert "reply_markup" not in reply


@pytest.mark.asyncio
async def test_prompt_when_busy_group_chat_filters_unaddressed_and_accepts_addressed():
    bot = _make_bot()
    bot.message_buffer[-100] = {"messages": [], "processing": True, "timer": None}
    ctx = _make_context(bot_id=777)

    # 1) Unaddressed chatter in group -> silently ignored
    chatter_update = FakeUpdate(
        FakeMessage(chat_id=-100, user_id=42, message_id=10, text="hey everyone", chat_type="group")
    )
    await bot.prompt(chatter_update, ctx)
    assert bot.openai.drain_steering_messages(-100) == []
    assert chatter_update.message.reply_text_calls == []

    # 2) Trigger keyword in group -> accepted with stripped text, raw_text preserved
    triggered_update = FakeUpdate(
        FakeMessage(chat_id=-100, user_id=42, message_id=11, text="@bot make it shorter", chat_type="group")
    )
    await bot.prompt(triggered_update, ctx)
    drained = bot.openai.drain_steering_messages(-100)
    assert len(drained) == 1
    assert drained[0].text == "make it shorter"
    assert drained[0].raw_text == "@bot make it shorter"
    assert triggered_update.message.reply_text_calls[0]["text"] == localized_text("steering_message_accepted", "en")
    assert "reply_markup" not in triggered_update.message.reply_text_calls[0]

    # 3) Reply to bot in group -> accepted
    reply_to_bot = SimpleNamespace(from_user=FakeUser(777), text="working on it")
    reply_update = FakeUpdate(
        FakeMessage(
            chat_id=-100,
            user_id=42,
            message_id=12,
            text="also add examples",
            chat_type="group",
            reply_to_message=reply_to_bot,
        )
    )
    await bot.prompt(reply_update, ctx)
    drained = bot.openai.drain_steering_messages(-100)
    assert len(drained) == 1
    assert drained[0].text == "also add examples"
    assert reply_update.message.reply_text_calls[0]["text"] == localized_text("steering_message_accepted", "en")

    # 4) Bare trigger keyword with empty body -> rejected silently
    empty_trigger_update = FakeUpdate(
        FakeMessage(chat_id=-100, user_id=42, message_id=13, text="@bot   ", chat_type="group")
    )
    await bot.prompt(empty_trigger_update, ctx)
    assert bot.openai.drain_steering_messages(-100) == []
    assert empty_trigger_update.message.reply_text_calls == []

    # 5) Reply with bot_id=None and from_user.id=None must NOT match via None == None
    none_bot_ctx = _make_context(bot_id=None)
    reply_none = SimpleNamespace(from_user=SimpleNamespace(id=None), text="someone")
    none_update = FakeUpdate(
        FakeMessage(
            chat_id=-100,
            user_id=42,
            message_id=14,
            text="random chatter",
            chat_type="group",
            reply_to_message=reply_none,
        )
    )
    await bot.prompt(none_update, none_bot_ctx)
    assert bot.openai.drain_steering_messages(-100) == []
    assert none_update.message.reply_text_calls == []


# ---------------------------------------------------------------------------
# 4. Mid-run tool-loop injection (non-streaming & streaming)
# ---------------------------------------------------------------------------

def _make_tool_loop_helper(*, stream: bool):
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "model": "gpt-4o",
        "max_tokens": 1000,
        "functions_max_consecutive_calls": 5,
        "bot_language": "en",
    }
    helper._steering_queue = SteeringQueue()
    helper.chat_modes_registry = SimpleNamespace(
        get_mode_by_key=lambda _k: None,
        get_mode_by_system_prompt=lambda _p: None,
    )
    helper.db = SimpleNamespace(
        get_active_session_id=MagicMock(return_value="session-1"),
        get_active_session_id_async=AsyncMock(return_value="session-1"),
        get_conversation_context=MagicMock(return_value=({"messages": []}, "MARKDOWN", 0.7, 80, "session-1")),
        get_conversation_context_async=AsyncMock(return_value=({"messages": []}, "MARKDOWN", 0.7, 80, "session-1")),
    )
    helper._get_current_model = AsyncMock(return_value="gpt-4o")
    helper._uses_structured_tool_history = MagicMock(return_value=True)
    helper._defer_direct_tool_results = MagicMock(return_value=False)

    # Seed initial history
    state = helper._get_chat_states().get_or_create(1234)
    state.history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "original task"},
    ]
    state.session_id = "session-1"

    def _add_assistant_tool_calls(chat_id, tool_calls):
        helper._mutable_history(chat_id).append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in tool_calls
            ],
        })

    def _add_tool_result(chat_id, function_name, content, tool_call_id=None, model_to_use=None):
        helper._mutable_history(chat_id).append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": function_name,
            "content": str(content),
        })

    helper._add_assistant_tool_calls_to_history = _add_assistant_tool_calls
    helper._add_function_call_to_history = _add_tool_result

    async def _apply_mutators(*, chat_id, user_id=None, session_id=None, request_id=None, persist=False):
        return list(helper._mutable_history(chat_id))

    helper._apply_before_chat_request_mutators = _apply_mutators

    recorded_events = []
    helper.session_logger = SimpleNamespace(record=lambda event: recorded_events.append(event))

    async def call_function(name, _helper, args, request_context=None):
        # Simulate user sending steering message while tool is running
        helper.enqueue_steering_message(
            1234,
            "focus only on Q4 numbers",
            user_id=42,
            session_id="session-1",
        )
        return '{"result": "raw_data"}'

    helper.plugin_manager = SimpleNamespace(
        filter_allowed_plugins=lambda allowed: allowed,
        is_function_allowed=lambda name, allowed: True,
        get_functions_specs=MagicMock(return_value=[{
            "type": "function",
            "function": {"name": "demo.fetch", "parameters": {"type": "object", "properties": {}}},
        }]),
        call_function=AsyncMock(side_effect=call_function),
        get_plugin=MagicMock(return_value=None),
    )

    captured_calls = []

    if not stream:
        final_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Here is Q4.", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

        async def chat_completion(**kwargs):
            captured_calls.append(kwargs)
            return final_response

        helper.chat_completion = AsyncMock(side_effect=chat_completion)
    else:
        async def _final_stream():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Streamed Q4.", tool_calls=None), finish_reason="stop")]
            )

        async def chat_completion(**kwargs):
            captured_calls.append(kwargs)
            return _final_stream()

        helper.chat_completion = AsyncMock(side_effect=chat_completion)

    return helper, captured_calls, recorded_events


@pytest.mark.asyncio
async def test_mid_run_steering_injected_in_non_streaming_tool_loop(monkeypatch):
    helper, captured_calls, recorded_events = _make_tool_loop_helper(stream=False)
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    initial_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    response, tools_used = await openai_tool_handler.handle_function_call(
        helper,
        1234,
        initial_response,
        stream=False,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        model_to_use="gpt-4o",
    )

    assert response.choices[0].message.content == "Here is Q4."
    assert tools_used == ("demo.fetch",)
    assert len(captured_calls) == 1

    # Persisted history must have exact assistant -> tool -> user ordering (no ephemeral prompt)
    persisted = helper.history_snapshot(1234)
    roles = [m["role"] for m in persisted]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert persisted[-1]["content"] == "focus only on Q4 numbers"

    # Reentry call messages must include ephemeral STEERING_REENTRY_PROMPT at the end
    sent_messages = captured_calls[0]["messages"]
    assert [m["role"] for m in sent_messages] == ["system", "user", "assistant", "tool", "user", "user"]
    assert sent_messages[-2]["content"] == "focus only on Q4 numbers"
    assert sent_messages[-1]["content"] == openai_tool_handler.STEERING_REENTRY_PROMPT

    # Session event recorded
    steering_events = [e for e in recorded_events if e.get("type") == "steering_injected"]
    assert len(steering_events) == 1
    assert steering_events[0]["count"] == 1
    assert steering_events[0]["messages"] == ["focus only on Q4 numbers"]


@pytest.mark.asyncio
async def test_mid_run_steering_injected_in_streaming_tool_loop(monkeypatch):
    helper, captured_calls, _recorded_events = _make_tool_loop_helper(stream=True)
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    async def _initial_stream():
        yield SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        index=0,
                        id="call_stream_1",
                        function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                    )],
                ),
                finish_reason="tool_calls",
            )]
        )

    stream_resp, tools_used = await openai_tool_handler.handle_function_call(
        helper,
        1234,
        _initial_stream(),
        stream=True,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        model_to_use="gpt-4o",
    )
    chunks = [chunk async for chunk in stream_resp]
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "Streamed Q4."
    assert tools_used == ("demo.fetch",)

    persisted = helper.history_snapshot(1234)
    assert [m["role"] for m in persisted] == ["system", "user", "assistant", "tool", "user"]
    assert persisted[-1]["content"] == "focus only on Q4 numbers"

    sent_messages = captured_calls[0]["messages"]
    assert sent_messages[-1]["content"] == openai_tool_handler.STEERING_REENTRY_PROMPT


# ---------------------------------------------------------------------------
# 5. Post-turn follow-up drain in process_message()
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_message_drains_leftover_steering_as_followup_turn():
    bot = _make_bot()
    calls = []

    followup_update = FakeUpdate(
        FakeMessage(chat_id=1234, user_id=42, message_id=20, text="also translate to French", timestamp=2000.0)
    )
    followup_ctx = _make_context()

    async def fake_locked(prompt, update, context, **kwargs):
        calls.append((prompt, update.message.message_id, kwargs["session_id"], kwargs["request_started_at"]))
        if len(calls) == 1:
            # User sent two clarifications while the non-tool turn was finishing
            bot.openai.enqueue_steering_message(
                1234,
                "make it brief",
                raw_text="make it brief",
                user_id=42,
                session_id="session-1",
                update=FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=19, text="make it brief", timestamp=1999.0)),
                context=_make_context(),
                message_id=19,
                message_timestamp=1999.0,
            )
            bot.openai.enqueue_steering_message(
                1234,
                "also translate to French",
                raw_text="also translate to French",
                user_id=42,
                session_id="session-1",
                update=followup_update,
                context=followup_ctx,
                message_id=20,
                message_timestamp=2000.0,
            )

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    initial_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=18, text="hello", timestamp=1000.0))
    await bot.process_message("hello", initial_update, _make_context(), request_started_at=1000.0)

    assert len(calls) == 2
    assert calls[0] == ("hello", 18, "session-1", 1000.0)
    assert calls[1] == ("make it brief\nalso translate to French", 20, "session-1", 2000.0)
    assert bot.openai.drain_steering_messages(1234) == []


# ---------------------------------------------------------------------------
# 6. 0.1s buffer gap flush in process_buffer()
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_buffer_flushes_steering_arriving_during_sleep_gap(monkeypatch):
    bot = _make_bot()
    scheduled = []

    def fake_track_task(coro, name=None):
        scheduled.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot.process_message = AsyncMock()

    gap_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=31, text="late steering", timestamp=1500.0))
    gap_ctx = _make_context()

    real_sleep = asyncio.sleep

    async def sleep_and_enqueue(delay):
        if delay == 0.1:
            bot.openai.enqueue_steering_message(
                1234,
                "late steering",
                raw_text="late steering",
                user_id=42,
                session_id="session-1",
                update=gap_update,
                context=gap_ctx,
                message_id=31,
                message_timestamp=1500.0,
            )
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep_and_enqueue)

    initial_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=30, text="first", timestamp=1000.0))
    bot.message_buffer[1234] = {
        "messages": [{
            "text": "first",
            "update": initial_update,
            "context": _make_context(),
            "message_id": 30,
            "message_timestamp": 1000.0,
        }],
        "processing": False,
        "timer": None,
    }

    await bot.process_buffer(1234)

    assert bot.message_buffer[1234]["processing"] is False
    assert len(bot.message_buffer[1234]["messages"]) == 1
    assert bot.message_buffer[1234]["messages"][0]["text"] == "late steering"
    assert bot.message_buffer[1234]["messages"][0]["session_id"] == "session-1"
    assert scheduled == ["message_buffer_1234"]
    assert bot.openai.drain_steering_messages(1234) == []


# ---------------------------------------------------------------------------
# 7. Voice & Vision flush steering to buffer after lock release
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_transcribe_flushes_steering_to_buffer_after_lock_release(monkeypatch):
    bot = _make_bot()
    scheduled = []

    def fake_track_task(coro, name=None):
        scheduled.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task

    steering_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=51, text="after voice", timestamp=2000.0))

    async def fake_wrap(update, context, coro, action, is_inline=False):
        # Simulate steering arriving while transcribe holds conversation_lock
        bot.openai.enqueue_steering_message(
            1234,
            "after voice",
            raw_text="after voice",
            user_id=42,
            session_id="session-1",
            update=steering_update,
            context=_make_context(),
            message_id=51,
            message_timestamp=2000.0,
        )

    monkeypatch.setattr(media_controller, "wrap_with_indicator", fake_wrap)

    voice_msg = FakeMessage(
        chat_id=1234,
        user_id=42,
        message_id=50,
        text="",
        effective_attachment=SimpleNamespace(file_unique_id="u1", file_id="f1"),
    )
    await bot.transcribe(FakeUpdate(voice_msg), _make_context())

    assert len(bot.message_buffer[1234]["messages"]) == 1
    assert bot.message_buffer[1234]["messages"][0]["text"] == "after voice"
    assert scheduled == ["message_buffer_1234"]


@pytest.mark.asyncio
async def test_vision_flushes_steering_to_buffer_after_lock_release(monkeypatch):
    bot = _make_bot()
    scheduled = []

    def fake_track_task(coro, name=None):
        scheduled.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot._dispatch_user_message = AsyncMock()
    bot._dispatch_session_reset = AsyncMock()

    steering_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=61, text="after photo", timestamp=2000.0))

    async def fake_wrap(update, context, coro, action, is_inline=False):
        bot.openai.enqueue_steering_message(
            1234,
            "after photo",
            raw_text="after photo",
            user_id=42,
            session_id="session-1",
            update=steering_update,
            context=_make_context(),
            message_id=61,
            message_timestamp=2000.0,
        )

    monkeypatch.setattr(media_controller, "wrap_with_indicator", fake_wrap)

    photo_msg = FakeMessage(
        chat_id=1234,
        user_id=42,
        message_id=60,
        text="",
        caption="describe this",
        photo=[SimpleNamespace(file_id="img1")],
    )
    await bot.vision(FakeUpdate(photo_msg), _make_context())

    assert len(bot.message_buffer[1234]["messages"]) == 1
    assert bot.message_buffer[1234]["messages"][0]["text"] == "after photo"
    assert scheduled == ["message_buffer_1234"]


@pytest.mark.asyncio
async def test_vision_media_group_flushes_steering_to_buffer_after_lock_release():
    bot = _make_bot()
    scheduled = []

    def fake_track_task(coro, name=None):
        scheduled.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot._dispatch_user_message = AsyncMock()
    bot._dispatch_session_reset = AsyncMock()
    bot.application = None

    steering_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=71, text="after album", timestamp=2000.0))

    class FakeBusyStatus:
        async def start(self):
            bot.openai.enqueue_steering_message(
                1234,
                "after album",
                raw_text="after album",
                user_id=42,
                session_id="session-1",
                update=steering_update,
                context=_make_context(),
                message_id=71,
                message_timestamp=2000.0,
            )

        async def stop(self):
            pass

    bot._build_busy_status = MagicMock(return_value=FakeBusyStatus())
    ctx = _make_context()
    ctx.bot.get_file = AsyncMock(side_effect=RuntimeError("stop early"))

    album_msg = FakeMessage(chat_id=1234, user_id=42, message_id=70, text="", caption="compare these")
    items = [{
        "update": FakeUpdate(album_msg),
        "context": ctx,
        "chat_id": 1234,
        "user_id": 42,
        "message_id": 70,
        "message_timestamp": 1000.0,
        "file_id": "img_album_1",
        "caption": "compare these",
        "is_forwarded": False,
    }]

    await bot._process_vision_media_group(items)

    assert len(bot.message_buffer[1234]["messages"]) == 1
    assert bot.message_buffer[1234]["messages"][0]["text"] == "after album"
    assert scheduled == ["message_buffer_1234"]


# ---------------------------------------------------------------------------
# 8. Additional edge cases (max calls tool_choice=none, direct_result, group mixed followups)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mid_run_steering_injected_when_max_consecutive_calls_reached_tool_choice_none(monkeypatch):
    helper, captured_calls, _recorded_events = _make_tool_loop_helper(stream=False)
    helper.config["functions_max_consecutive_calls"] = 1
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    initial_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="call_last",
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    response, tools_used = await openai_tool_handler.handle_function_call(
        helper,
        1234,
        initial_response,
        stream=False,
        times=1,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        model_to_use="gpt-4o",
    )

    assert response.choices[0].message.content == "Here is Q4."
    assert tools_used == ("demo.fetch",)
    assert len(captured_calls) == 1
    assert captured_calls[0]["tool_choice"] == "none"
    assert captured_calls[0]["tools"] is None
    sent_messages = captured_calls[0]["messages"]
    assert sent_messages[-2] == {"role": "user", "content": "focus only on Q4 numbers"}
    assert sent_messages[-1] == {"role": "user", "content": openai_tool_handler.STEERING_REENTRY_PROMPT}


@pytest.mark.asyncio
async def test_direct_result_short_circuit_leaves_steering_queued_for_followup(monkeypatch):
    helper, captured_calls, _recorded_events = _make_tool_loop_helper(stream=False)
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    async def direct_call(name, _helper, args, request_context=None):
        helper.enqueue_steering_message(
            1234,
            "explain the image too",
            user_id=42,
            session_id="session-1",
        )
        return '{"direct_result": {"kind": "text", "value": "done directly"}}'

    helper.plugin_manager.call_function = AsyncMock(side_effect=direct_call)

    initial_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="call_direct",
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    response, _tools_used = await openai_tool_handler.handle_function_call(
        helper,
        1234,
        initial_response,
        stream=False,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        model_to_use="gpt-4o",
    )

    assert "direct_result" in str(response)
    # No reentry completion occurred, so steering stays queued for _run_with_steering()
    assert captured_calls == []
    remaining = helper.drain_steering_messages(1234, session_id="session-1")
    assert [m.text for m in remaining] == ["explain the image too"]


@pytest.mark.asyncio
async def test_group_chat_mixed_steering_followups_preserved_without_recheck():
    bot = _make_bot()
    ctx = _make_context(bot_id=777)
    received = []

    reply_to_bot = SimpleNamespace(from_user=FakeUser(777), text="working")
    u1 = FakeUpdate(
        FakeMessage(
            chat_id=-100,
            user_id=42,
            message_id=81,
            text="first via reply",
            chat_type="group",
            reply_to_message=reply_to_bot,
            timestamp=1001.0,
        )
    )
    u2 = FakeUpdate(
        FakeMessage(
            chat_id=-100,
            user_id=42,
            message_id=82,
            text="@bot second via trigger",
            chat_type="group",
            timestamp=1002.0,
        )
    )

    async def fake_locked(prompt, update, context, **kwargs):
        received.append((prompt, kwargs.get("skip_group_trigger_check", False)))
        if len(received) == 1:
            # Enqueue via real prompt() while locked (simulating mixed group steering)
            bot.message_buffer[-100] = {"messages": [], "processing": True, "timer": None}
            await bot.prompt(u1, ctx)
            await bot.prompt(u2, ctx)

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    initial_update = FakeUpdate(
        FakeMessage(chat_id=-100, user_id=42, message_id=80, text="@bot start task", chat_type="group", timestamp=1000.0)
    )
    await bot.process_message("@bot start task", initial_update, ctx, request_started_at=1000.0)

    assert len(received) == 2
    assert received[0] == ("@bot start task", False)
    # Both mixed steering items are joined as cleaned text (no @bot prefix) and skip group re-check
    assert received[1] == ("first via reply\nsecond via trigger", True)


# ---------------------------------------------------------------------------
# 8. Застревание буфера, background-контекст, flush после кнопок меню
# ---------------------------------------------------------------------------

def _steering_item_kwargs(text: str, message_id: int, chat_id: int = 1234):
    return dict(
        chat_id=chat_id,
        text=text,
        raw_text=text,
        user_id=42,
        session_id="session-1",
        update=FakeUpdate(FakeMessage(chat_id=chat_id, user_id=42, message_id=message_id, text=text)),
        context=_make_context(),
        message_id=message_id,
        message_timestamp=1000.0 + message_id,
    )


@pytest.mark.asyncio
async def test_process_buffer_restarts_timer_for_steering_flushed_during_run():
    bot = _make_bot()
    bot._track_task = ChatGPTTelegramBot._track_task.__get__(bot)
    bot._wait_until_conversation_idle = AsyncMock()
    processed = []

    async def fake_process_message(text, update, context, **kwargs):
        processed.append(text)
        if text == "A":
            # Пока идёт A, обработчик медиа отпустил лок и переложил steering B в буфер
            bot._enqueue_steering_message(**_steering_item_kwargs("B", 2))
            await bot._flush_steering_to_buffer(1234)

    bot.process_message = fake_process_message

    first = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=1, text="A", timestamp=1000.0))
    bot.message_buffer[1234] = {
        "messages": [{
            "text": "A",
            "update": first,
            "context": _make_context(),
            "message_id": 1,
            "message_timestamp": 1000.0,
        }],
        "processing": False,
        "timer": None,
    }
    bot.message_buffer[1234]["timer"] = bot._track_task(
        bot._delayed_process_buffer(1234), name="message_buffer_1234"
    )

    await asyncio.sleep(0.5)

    assert processed == ["A", "B"]
    assert bot.message_buffer[1234]["messages"] == []
    assert bot.message_buffer[1234]["processing"] is False


@pytest.mark.asyncio
async def test_process_buffer_timer_not_restarted_when_buffer_empty():
    bot = _make_bot()
    tracked = []

    def fake_track_task(coro, name=None):
        tracked.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot._wait_until_conversation_idle = AsyncMock()
    bot.process_message = AsyncMock()

    first = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=1, text="A", timestamp=1000.0))
    bot.message_buffer[1234] = {
        "messages": [{
            "text": "A",
            "update": first,
            "context": _make_context(),
            "message_id": 1,
            "message_timestamp": 1000.0,
        }],
        "processing": False,
        "timer": None,
    }

    await bot.process_buffer(1234)

    assert bot.process_message.await_count == 1
    assert tracked == []
    assert bot.message_buffer[1234]["processing"] is False


@pytest.mark.asyncio
async def test_flush_steering_inside_timer_task_restarts_timer():
    bot = _make_bot()
    tracked = []

    def fake_track_task(coro, name=None):
        tracked.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot._enqueue_steering_message(**_steering_item_kwargs("B", 2))

    async def inside_timer():
        # Задача сама является «таймером» буфера: done() у неё ещё False
        bot.message_buffer[1234] = {
            "messages": [],
            "processing": False,
            "timer": asyncio.current_task(),
        }
        await bot._flush_steering_to_buffer(1234)

    await asyncio.create_task(inside_timer())

    assert tracked == ["message_buffer_1234"]
    assert [m["text"] for m in bot.message_buffer[1234]["messages"]] == ["B"]


@pytest.mark.asyncio
async def test_background_request_context_does_not_drain_steering(monkeypatch):
    assert RequestContext(chat_id=1, user_id=1).background is False

    helper, captured_calls, recorded_events = _make_tool_loop_helper(stream=False)
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    initial_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    await openai_tool_handler.handle_function_call(
        helper,
        1234,
        initial_response,
        stream=False,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(
            chat_id=1234, user_id=42, session_id="session-1", background=True
        ),
        model_to_use="gpt-4o",
    )

    assert len(captured_calls) == 1
    assert len(helper.drain_steering_messages(1234)) == 1
    persisted = helper.history_snapshot(1234)
    assert all(m.get("content") != "focus only on Q4 numbers" for m in persisted)
    assert all(
        m.get("content") != openai_tool_handler.STEERING_REENTRY_PROMPT
        for m in captured_calls[0]["messages"]
    )
    assert [e for e in recorded_events if e.get("type") == "steering_injected"] == []


def _make_menu_bot():
    from tests.test_group_session_flow import _make_bot as make_group_bot

    bot = make_group_bot()
    bot.buffer_lock = asyncio.Lock()
    bot.buffer_timeout = 0.01
    bot.message_buffer = {}
    bot.tracked = []

    def fake_track_task(coro, name=None):
        bot.tracked.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: False)

    bot._track_task = fake_track_task
    return bot


def _menu_update(data):
    from tests.test_group_session_flow import _private_update

    return _private_update(data)


def _enqueue_menu_steering(bot, chat_id=42):
    bot._enqueue_steering_message(**_steering_item_kwargs("clarify", 7, chat_id=chat_id))


@pytest.mark.asyncio
async def test_session_menu_flushes_steering_to_buffer_after_lock_release():
    bot = _make_menu_bot()
    bot.db.switch_active_session.side_effect = lambda *a, **k: _enqueue_menu_steering(bot)

    await bot.handle_session_callback(_menu_update("session:switch:session-2"), _make_context())

    assert [m["text"] for m in bot.message_buffer[42]["messages"]] == ["clarify"]
    assert bot.tracked == ["message_buffer_42"]
    assert bot._drain_steering_messages(42) == []


@pytest.mark.asyncio
async def test_session_new_moves_pending_steering_to_buffer_instead_of_clearing():
    bot = _make_menu_bot()
    bot.openai.reset_chat_history.side_effect = lambda **kwargs: _enqueue_menu_steering(bot)

    await bot.handle_session_callback(_menu_update("session:new"), _make_context())

    bot.openai.reset_chat_history.assert_called_once_with(
        chat_id=42, content='', session_id="session-new"
    )
    assert [m["text"] for m in bot.message_buffer[42]["messages"]] == ["clarify"]
    assert bot.tracked == ["message_buffer_42"]


@pytest.mark.asyncio
async def test_prompt_selection_flushes_steering_to_buffer_after_lock_release():
    bot = _make_menu_bot()
    bot.db.list_user_sessions.return_value = [{"session_id": "session-active", "is_active": True}]
    bot.db.get_conversation_context.side_effect = lambda *a, **k: (_enqueue_menu_steering(bot), ({"messages": []}, "HTML", 0.1, 80, "session-active"))[1]

    await bot.handle_prompt_selection(_menu_update("prompt:d1c00b95b0af4bd6:a39a7ffad4a3013f"), _make_context())

    assert [m["text"] for m in bot.message_buffer[42]["messages"]] == ["clarify"]
    assert bot.tracked == ["message_buffer_42"]


@pytest.mark.asyncio
async def test_prompt_selection_flushes_steering_even_when_handler_fails():
    bot = _make_menu_bot()
    bot.db.list_user_sessions.return_value = [{"session_id": "session-active", "is_active": True}]

    def boom(*a, **k):
        _enqueue_menu_steering(bot)
        raise RuntimeError("db down")

    bot.db.get_conversation_context.side_effect = boom

    # Обработчик сам логирует ошибку и не пробрасывает её — flush всё равно обязан сработать
    await bot.handle_prompt_selection(_menu_update("prompt:d1c00b95b0af4bd6:a39a7ffad4a3013f"), _make_context())

    assert [m["text"] for m in bot.message_buffer[42]["messages"]] == ["clarify"]


@pytest.mark.asyncio
async def test_process_message_failure_flushes_pending_steering():
    bot = _make_bot()
    bot._track_task = lambda coro, name=None: (coro.close(), SimpleNamespace(done=lambda: False))[1]

    async def failing_locked(prompt, update, context, **kwargs):
        bot._enqueue_steering_message(**_steering_item_kwargs("late", 9))
        raise RuntimeError("model failed")

    bot._process_message_locked = AsyncMock(side_effect=failing_locked)

    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=8, text="hello"))
    with pytest.raises(RuntimeError, match="model failed"):
        await bot.process_message("hello", update, _make_context(), request_started_at=1000.0)

    assert [m["text"] for m in bot.message_buffer[1234]["messages"]] == ["late"]
    assert bot.openai.drain_steering_messages(1234) == []
    assert bot.message_buffer[1234]["processing"] is False


@pytest.mark.asyncio
async def test_process_message_followup_failure_flushes_second_steering_batch():
    bot = _make_bot()
    bot._track_task = lambda coro, name=None: (coro.close(), SimpleNamespace(done=lambda: False))[1]
    calls = []

    async def locked(prompt, update, context, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            bot._enqueue_steering_message(**_steering_item_kwargs("first", 9))
        else:
            bot._enqueue_steering_message(**_steering_item_kwargs("second", 10))
            raise RuntimeError("followup failed")

    bot._process_message_locked = AsyncMock(side_effect=locked)

    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=8, text="hello"))
    with pytest.raises(RuntimeError, match="followup failed"):
        await bot.process_message("hello", update, _make_context(), request_started_at=1000.0)

    assert len(calls) == 2
    assert [m["text"] for m in bot.message_buffer[1234]["messages"]] == ["second"]
    assert bot.openai.drain_steering_messages(1234) == []


@pytest.mark.asyncio
async def test_process_message_success_flushes_remaining_queue():
    bot = _make_bot()
    bot._flush_steering_to_buffer = AsyncMock()
    bot._process_message_locked = AsyncMock()

    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=8, text="hello"))
    await bot.process_message("hello", update, _make_context(), request_started_at=1000.0)

    bot._flush_steering_to_buffer.assert_awaited_once_with(1234)


# ---------------------------------------------------------------------------
# 9. Intelligent mid-run steering router integration tests
# ---------------------------------------------------------------------------

def _make_router_bot(classify_return_or_side_effect):
    from bot.steering_router import SteeringDecision

    bot = _make_bot()
    # Explicitly verify openai.config["steering_router_enabled"] works without bot.config having the key
    assert "steering_router_enabled" not in bot.config
    bot.openai.config["steering_router_enabled"] = True
    if callable(classify_return_or_side_effect) and not isinstance(classify_return_or_side_effect, SteeringDecision):
        bot.openai.classify_mid_run_message = AsyncMock(side_effect=classify_return_or_side_effect)
    else:
        bot.openai.classify_mid_run_message = AsyncMock(return_value=classify_return_or_side_effect)
    bot._spawned_tasks = []

    def track_real_task(coro, name=None):
        task = asyncio.create_task(coro, name=name)
        bot._spawned_tasks.append(task)
        return task

    bot._track_task = track_real_task
    return bot


@pytest.mark.asyncio
async def test_reentry_completion_drains_only_steer_and_leaves_queue_pending(monkeypatch):
    helper, captured_calls, _recorded_events = _make_tool_loop_helper(stream=False)
    monkeypatch.setattr(openai_tool_handler, "get_trace", lambda: SimpleNamespace(turn_id="turn-1"))

    async def call_function(name, _helper, args, request_context=None):
        helper.enqueue_steering_message(
            1234,
            "focus only on Q4 numbers",
            user_id=42,
            session_id="session-1",
            mode="steer",
        )
        helper.enqueue_steering_message(
            1234,
            "after this, update README",
            user_id=42,
            session_id="session-1",
            mode="queue",
        )
        return '{"result": "raw_data"}'

    helper.plugin_manager.call_function = AsyncMock(side_effect=call_function)

    initial_response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="demo.fetch", arguments="{}"),
                )],
            ),
            finish_reason="tool_calls",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    await openai_tool_handler.handle_function_call(
        helper,
        1234,
        initial_response,
        stream=False,
        times=0,
        tools_used=[],
        allowed_plugins=["All"],
        user_id=42,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        model_to_use="gpt-4o",
    )

    assert len(captured_calls) == 1
    persisted = helper.history_snapshot(1234)
    assert persisted[-1] == {"role": "user", "content": "focus only on Q4 numbers"}
    assert all(m.get("content") != "after this, update README" for m in persisted)

    # Queue item remains untouched for post-turn execution
    assert helper.drain_steering_messages(1234, session_id="session-1", mode="steer") == []
    queued = helper.drain_steering_messages(1234, session_id="session-1", mode="queue")
    assert [m.text for m in queued] == ["after this, update README"]


@pytest.mark.asyncio
async def test_prompt_router_side_question_runs_in_parallel_and_persists_on_turn_complete():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_question", reason="status check"))
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()
    replied_event = asyncio.Event()

    async def fake_answer_side_question(chat_id, question, user_id=None, session_id=None):
        return "Currently refactoring router."

    bot.openai.answer_side_question = AsyncMock(side_effect=fake_answer_side_question)

    main_entered = asyncio.Event()
    release_main = asyncio.Event()

    async def fake_locked(prompt, update, context, **kwargs):
        main_entered.set()
        await release_main.wait()

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    main_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=100, text="big task"))
    main_task = asyncio.create_task(
        bot.process_message("big task", main_update, _make_context(), request_started_at=1000.0)
    )
    await main_entered.wait()

    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    q_msg = FakeMessage(chat_id=1234, user_id=42, message_id=101, text="what are you doing?")
    orig_reply_text = q_msg.reply_text

    async def tracking_reply_text(**kwargs):
        res = await orig_reply_text(**kwargs)
        replied_event.set()
        return res

    q_msg.reply_text = tracking_reply_text
    q_update = FakeUpdate(q_msg)

    await bot.prompt(q_update, _make_context())
    # Side question answers and replies WHILE conversation_lock is still held by main_task
    await asyncio.wait_for(replied_event.wait(), timeout=1.0)
    assert not main_task.done()
    assert len(q_msg.reply_text_calls) == 1
    assert q_msg.reply_text_calls[0]["text"] == "Currently refactoring router."
    assert q_msg.reply_text_calls[0]["reply_to_message_id"] == 101
    assert q_msg.reply_text_calls[0]["text"] != localized_text("steering_message_accepted", "en")

    # Side exchange is buffered, not persisted yet while main_task holds conversation_lock
    await asyncio.sleep(0)
    bot.openai.record_plugin_exchange.assert_not_awaited()

    # Main turn completes -> flushes and persists the side exchange once
    release_main.set()
    await main_task
    await asyncio.gather(*bot._spawned_tasks)

    bot.openai.record_plugin_exchange.assert_awaited_once_with(
        1234,
        "what are you doing?",
        "Currently refactoring router.",
        session_id="session-1",
    )


@pytest.mark.asyncio
async def test_prompt_router_side_question_persists_when_main_turn_finishes_first():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_question", reason="status check"))
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()

    side_started = asyncio.Event()
    allow_side_finish = asyncio.Event()

    async def slow_answer_side_question(chat_id, question, user_id=None, session_id=None):
        side_started.set()
        await allow_side_finish.wait()
        return "Late side answer."

    bot.openai.answer_side_question = AsyncMock(side_effect=slow_answer_side_question)

    main_entered = asyncio.Event()
    release_main = asyncio.Event()

    async def fake_locked(prompt, update, context, **kwargs):
        main_entered.set()
        await release_main.wait()

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    main_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=110, text="big task"))
    main_task = asyncio.create_task(
        bot.process_message("big task", main_update, _make_context(), request_started_at=1000.0)
    )
    await main_entered.wait()

    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    q_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=111, text="eta?"))
    await bot.prompt(q_update, _make_context())
    await asyncio.wait_for(side_started.wait(), timeout=1.0)

    # Main turn finishes BEFORE answer_side_question returns
    release_main.set()
    await main_task
    bot.openai.record_plugin_exchange.assert_not_awaited()

    # Now side question finishes -> acquires conversation_lock and flushes itself
    allow_side_finish.set()
    await asyncio.gather(*bot._spawned_tasks)

    bot.openai.record_plugin_exchange.assert_awaited_once_with(
        1234,
        "eta?",
        "Late side answer.",
        session_id="session-1",
    )


@pytest.mark.asyncio
async def test_prompt_router_steer_during_active_tool_batch_does_not_cancel_turn():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="steer", reason="constraint"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}

    active_task = asyncio.create_task(asyncio.sleep(10))
    _turn_id, entry = bot._register_active_turn(
        chat_id=1234,
        user_id=42,
        conversation_key=1234,
        task=active_task,
        session_id="session-1",
        original_prompt="refactor module",
    )
    bot.openai.mark_tool_batch_start(1234)
    try:
        update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=120, text="don't touch tests"))
        await bot.prompt(update, _make_context())

        assert entry["cancelled"] is False
        assert not active_task.cancelled()
        assert update.message.reply_text_calls[0]["text"] == localized_text("steering_message_accepted", "en")
        drained = bot.openai.drain_steering_messages(1234, session_id="session-1", mode="steer")
        assert [m.text for m in drained] == ["don't touch tests"]
    finally:
        bot.openai.mark_tool_batch_end(1234)
        active_task.cancel()
        try:
            await active_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_prompt_router_steer_during_plain_text_cancels_and_runs_followup():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="steer", reason="redirect"))
    turn1_started = asyncio.Event()
    received_prompts = []
    busy_status = SimpleNamespace(detach_message=MagicMock())
    turn1_entry_holder = []

    async def fake_locked(prompt, update, context, **kwargs):
        received_prompts.append(prompt)
        turn_id, turn_entry = bot._register_active_turn(
            chat_id=1234,
            user_id=42,
            conversation_key=1234,
            session_id="session-1",
            original_prompt=prompt,
        )
        turn_entry["busy_status"] = busy_status
        try:
            if len(received_prompts) == 1:
                turn1_entry_holder.append(turn_entry)
                turn1_started.set()
                await asyncio.sleep(10)
        except asyncio.CancelledError:
            if turn_entry.get("cancelled"):
                return
            raise
        finally:
            bot._unregister_active_turn(turn_id)

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    initial_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=130, text="write in Go"))
    main_task = asyncio.create_task(
        bot.process_message("write in Go", initial_update, _make_context(), request_started_at=1000.0)
    )
    await turn1_started.wait()
    assert bot.openai.is_tool_batch_active(1234) is False

    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    steer_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=131, text="не, давай вот так"))
    await bot.prompt(steer_update, _make_context())

    await main_task

    assert turn1_entry_holder[0]["cancelled"] is True
    # detach_busy_status=False on redirect cancel
    busy_status.detach_message.assert_not_called()
    assert steer_update.message.reply_text_calls[0]["text"] == localized_text("steering_redirect_accepted", "en")
    # _run_with_steering executed the follow-up turn
    assert received_prompts == ["write in Go", "не, давай вот так"]


@pytest.mark.asyncio
async def test_prompt_router_queue_next_runs_after_steer_in_run_with_steering():
    from bot.steering_router import SteeringDecision

    decisions = iter([
        SteeringDecision(action="queue_next", reason="next task"),
        SteeringDecision(action="steer", reason="constraint"),
    ])
    bot = _make_router_bot(lambda **_kwargs: next(decisions))

    received_prompts = []

    async def fake_locked(prompt, update, context, **kwargs):
        received_prompts.append(prompt)
        if len(received_prompts) == 1:
            bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
            # Mark tool batch active so steer does not cancel turn 1
            bot.openai.mark_tool_batch_start(1234)
            try:
                q_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=141, text="update README", timestamp=1001.0))
                s_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=142, text="use snake_case", timestamp=1002.0))
                await bot.prompt(q_update, _make_context())
                await bot.prompt(s_update, _make_context())
                assert q_update.message.reply_text_calls[0]["text"] == (
                    localized_text("steering_queue_accepted", "en") + "\nSession: Test session\nWaiting: 1"
                )
                assert s_update.message.reply_text_calls[0]["text"] == localized_text("steering_message_accepted", "en")
            finally:
                bot.openai.mark_tool_batch_end(1234)

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)

    init_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=140, text="main task", timestamp=1000.0))
    await bot.process_message("main task", init_update, _make_context(), request_started_at=1000.0)

    # Steer item runs BEFORE queued item
    assert received_prompts == ["main task", "use snake_case", "update README"]


@pytest.mark.asyncio
async def test_prompt_router_interrupt_without_followup_cancels_and_clears_steering():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="interrupt", follow_up=False, reason="stop_keyword"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    bot.openai.enqueue_steering_message(1234, "earlier note", session_id="session-1", mode="steer")

    active_task = asyncio.create_task(asyncio.sleep(10))
    _turn_id, entry = bot._register_active_turn(
        chat_id=1234,
        user_id=42,
        conversation_key=1234,
        task=active_task,
        session_id="session-1",
        original_prompt="long task",
    )

    stop_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=150, text="стоп"))
    await bot.prompt(stop_update, _make_context())

    assert entry["cancelled"] is True
    assert bot.openai.drain_steering_messages(1234) == []
    assert stop_update.message.reply_text_calls[0]["text"] == localized_text("steering_stopped", "en")

    with pytest.raises(asyncio.CancelledError):
        await active_task


@pytest.mark.asyncio
async def test_prompt_router_interrupt_without_followup_when_turn_finishes_during_classify_not_buffered():
    from bot.steering_router import SteeringDecision

    async def finish_during_classify(**_kwargs):
        bot.message_buffer[1234]["processing"] = False
        return SteeringDecision(action="interrupt", follow_up=False, reason="stop_keyword")

    bot = _make_router_bot(finish_during_classify)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}

    stop_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=160, text="стоп"))
    await bot.prompt(stop_update, _make_context())

    assert bot.message_buffer[1234]["messages"] == []
    assert stop_update.message.reply_text_calls == []
    assert bot._spawned_tasks == []


@pytest.mark.asyncio
async def test_prompt_router_interrupt_with_followup_enqueues_steer_and_cancels_preserving_queue():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="interrupt", follow_up=True, reason="pivot"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}

    active_task = asyncio.create_task(asyncio.sleep(10))
    _turn_id, entry = bot._register_active_turn(
        chat_id=1234,
        user_id=42,
        conversation_key=1234,
        task=active_task,
        session_id="session-1",
        original_prompt="write in Go",
    )

    pivot_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=170, text="стоп, лучше сделай на Python"))
    await bot.prompt(pivot_update, _make_context())

    assert entry["cancelled"] is True
    assert pivot_update.message.reply_text_calls[0]["text"] == localized_text("steering_redirect_accepted", "en")
    drained = bot.openai.drain_steering_messages(1234, session_id="session-1", mode="steer")
    assert [m.text for m in drained] == ["стоп, лучше сделай на Python"]

    with pytest.raises(asyncio.CancelledError):
        await active_task


@pytest.mark.asyncio
async def test_prompt_router_race_turn_finishes_during_classify_buffers_normal_message():
    from bot.steering_router import SteeringDecision

    async def finish_during_classify(**_kwargs):
        bot.message_buffer[1234]["processing"] = False
        return SteeringDecision(action="steer", reason="adjustment")

    bot = _make_router_bot(finish_during_classify)
    scheduled = []

    def fake_track_task(coro, name=None):
        scheduled.append(name)
        coro.close()
        return SimpleNamespace(done=lambda: True)

    bot._track_task = fake_track_task
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}

    normal_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=180, text="also check edge cases"))
    await bot.prompt(normal_update, _make_context())

    assert [m["text"] for m in bot.message_buffer[1234]["messages"]] == ["also check edge cases"]
    assert scheduled == ["message_buffer_1234"]
    assert normal_update.message.reply_text_calls == []
    assert bot.openai.drain_steering_messages(1234) == []


@pytest.mark.asyncio
async def test_process_message_finally_sanitizes_incomplete_tool_calls_before_flushing_side_exchanges():
    bot = _make_bot()
    state_key = (1234, "session-1")

    async def failing_locked(_prompt, _update, _context, **_kwargs):
        state = bot.openai._get_chat_states().get_or_create(state_key)
        state.history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "run migration"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "shell.run", "arguments": "{}"}},
                ],
            },
        ]
        bot.openai.append_side_exchange(
            1234,
            "what are you doing?",
            "Running the migration.",
            session_id="session-1",
        )
        raise RuntimeError("tool execution aborted")

    bot._process_message_locked = AsyncMock(side_effect=failing_locked)

    init_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=190, text="run migration"))
    with pytest.raises(RuntimeError, match="tool execution aborted"):
        await bot.process_message(
            "run migration",
            init_update,
            _make_context(),
            request_started_at=1000.0,
            conversation_state_key=state_key,
        )

    state = bot.openai._get_chat_states().peek(state_key)
    assert state is not None
    assert state.history == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "run migration"},
        {"role": "user", "content": "what are you doing?"},
        {"role": "assistant", "content": "Running the migration."},
    ]
    assert all("tool_calls" not in msg for msg in state.history)
    assert bot.openai.drain_side_exchanges(1234) == []


@pytest.mark.asyncio
async def test_reentry_steering_notifies_policy_on_steering_injected():
    from bot.tool_loop_policies import ToolLoopPolicy

    helper = object.__new__(OpenAIHelper)
    helper.config = {"functions_max_consecutive_calls": 4}
    helper._steering_queue = SteeringQueue()
    helper.enqueue_steering_message(1234, "не, давай вот так", session_id="session-1", mode="steer")

    hook_calls = []

    class FakePlanPlugin:
        async def on_steering_injected(self, *, chat_id, user_id, session_id, steering_texts):
            hook_calls.append((chat_id, user_id, session_id, list(steering_texts)))

    helper.plugin_manager = SimpleNamespace(
        get_functions_specs=lambda *_args, **_kwargs: [],
        get_plugin_name_by_function_name=lambda _name: None,
        get_active_plugins=lambda **_kwargs: {"agent_tools": FakePlanPlugin()},
        plugins={"agent_tools": FakePlanPlugin()},
    )
    helper._apply_before_chat_request_mutators = AsyncMock(
        return_value=[{"role": "user", "content": "orig"}, {"role": "user", "content": "не, давай вот так"}]
    )
    helper._get_max_tokens_percent = AsyncMock(return_value=1.0)
    helper.chat_completion = AsyncMock(return_value=SimpleNamespace(choices=[], usage=None))

    state = openai_tool_handler.ToolLoopState(
        chat_id=1234,
        user_id=42,
        allowed_plugins=["All"],
        model_to_use="gpt-4o",
        times=1,
        request_context=RequestContext(chat_id=1234, user_id=42, session_id="session-1"),
        policy=ToolLoopPolicy(),
    )

    await openai_tool_handler._request_reentry_completion(helper, state)

    assert hook_calls == [(1234, 42, "session-1", ["не, давай вот так"])]


@pytest.mark.asyncio
async def test_agent_tools_on_steering_injected_schedules_replan_only_when_plan_active():
    from bot.plugins.agent_tools import AgentToolsPlugin
    from bot.plugins.agent_tools.plans import _REPLAN_TRIGGER_MARKER, compute_session_scope_key

    plugin = object.__new__(AgentToolsPlugin)
    plugin.db = object()
    plugin._pending_replan = {}
    plugin._replan_lock = None
    scope = compute_session_scope_key(1234, 42, "session-1")

    # Active plan with in_progress task -> schedules steering replan
    plugin._get_scope_plan = lambda _s: {
        "tasks": [
            {"id": "t1", "status": "completed"},
            {"id": "t2", "status": "in_progress"},
        ]
    }
    await plugin.on_steering_injected(
        chat_id=1234,
        user_id=42,
        session_id="session-1",
        steering_texts=["не, давай вот так"],
    )
    assert plugin._pending_replan.get(scope) == {"reason": "steering", "task_id": "t2"}
    body = plugin._replan_message_body("steering", "t2")
    assert body.startswith(_REPLAN_TRIGGER_MARKER)
    assert "manage_plan_tasks" in body

    # Closed plan (all completed/cancelled) -> does NOT schedule replan
    plugin._pending_replan.clear()
    plugin._get_scope_plan = lambda _s: {
        "tasks": [
            {"id": "t1", "status": "completed"},
            {"id": "t2", "status": "cancelled"},
        ]
    }
    await plugin.on_steering_injected(
        chat_id=1234,
        user_id=42,
        session_id="session-1",
        steering_texts=["ещё одно уточнение"],
    )
    assert scope not in plugin._pending_replan


@pytest.mark.asyncio
async def test_prompt_router_side_task_runs_plugin_runner_in_parallel_and_persists_on_turn_complete():
    from bot.plugins.hooks import SideTaskPayload
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_task", reason="subagent"))
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()
    runner_done = asyncio.Event()

    async def runner():
        runner_done.set()
        return "X checked: all good."

    collect_objects = AsyncMock(return_value=[runner])
    bot.openai.plugin_manager = SimpleNamespace(
        get_plugin=MagicMock(return_value=None), collect_objects=collect_objects,
    )

    main_entered = asyncio.Event()
    release_main = asyncio.Event()

    async def fake_locked(prompt, update, context, **kwargs):
        main_entered.set()
        await release_main.wait()

    bot._process_message_locked = AsyncMock(side_effect=fake_locked)
    main_update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=100, text="big task"))
    main_task = asyncio.create_task(
        bot.process_message("big task", main_update, _make_context(), request_started_at=1000.0)
    )
    await main_entered.wait()

    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    t_msg = FakeMessage(chat_id=1234, user_id=42, message_id=101, text="проверь X с помощью сабагента")
    await bot.prompt(FakeUpdate(t_msg), _make_context())
    await asyncio.wait_for(runner_done.wait(), timeout=1.0)
    for _ in range(5):
        await asyncio.sleep(0)

    # Основная задача продолжается: подтверждение запуска и результат пришли, пока она держит блокировку
    assert not main_task.done()
    texts = [call["text"] for call in t_msg.reply_text_calls]
    assert texts == [localized_text("side_task_started", "en"), "X checked: all good."]
    assert all(call["reply_to_message_id"] == 101 for call in t_msg.reply_text_calls)
    slot, payload = collect_objects.await_args.args
    assert slot == "side_task"
    assert payload == SideTaskPayload(
        chat_id=1234, user_id=42, session_id="session-1", message_id=101,
        task="проверь X с помощью сабагента",
    )
    bot.openai.record_plugin_exchange.assert_not_awaited()
    assert bot.openai.drain_steering_messages(1234) == []

    release_main.set()
    await main_task
    await asyncio.gather(*bot._spawned_tasks)
    bot.openai.record_plugin_exchange.assert_awaited_once_with(
        1234, "проверь X с помощью сабагента", "X checked: all good.", session_id="session-1",
    )


@pytest.mark.asyncio
async def test_prompt_router_side_task_failure_replies_with_failure_text():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_task"))
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()

    async def runner():
        return ""

    bot.openai.plugin_manager = SimpleNamespace(
        get_plugin=MagicMock(return_value=None), collect_objects=AsyncMock(return_value=[runner]),
    )
    bot._is_message_processing_locked = MagicMock(return_value=True)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    t_msg = FakeMessage(chat_id=1234, user_id=42, message_id=101, text="проверь X сабагентом")

    await bot.prompt(FakeUpdate(t_msg), _make_context())
    await asyncio.gather(*bot._spawned_tasks)

    texts = [call["text"] for call in t_msg.reply_text_calls]
    assert texts == [localized_text("side_task_started", "en"), localized_text("side_task_failed", "en")]
    bot.openai.record_plugin_exchange.assert_not_awaited()


@pytest.mark.asyncio
async def test_prompt_router_side_task_without_runner_falls_back_to_steer():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_task"))
    bot.openai.plugin_manager = SimpleNamespace(
        get_plugin=MagicMock(return_value=None), collect_objects=AsyncMock(return_value=[]),
    )
    bot._is_message_processing_locked = MagicMock(return_value=True)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    t_msg = FakeMessage(chat_id=1234, user_id=42, message_id=101, text="проверь X сабагентом")

    await bot.prompt(FakeUpdate(t_msg), _make_context())
    await asyncio.gather(*bot._spawned_tasks)

    assert [call["text"] for call in t_msg.reply_text_calls] == [
        localized_text("steering_message_accepted", "en")
    ]
    drained = bot.openai.drain_steering_messages(1234, mode="steer")
    assert [item.text for item in drained] == ["проверь X сабагентом"]


def _make_side_task_bot(decision_action="side_task"):
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action=decision_action))
    bot._active_turn_tasks = {}
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()
    runner_started = asyncio.Event()

    async def runner():
        runner_started.set()
        await asyncio.Event().wait()

    bot.openai.plugin_manager = SimpleNamespace(
        get_plugin=MagicMock(return_value=None), collect_objects=AsyncMock(return_value=[runner]),
    )
    return bot, runner_started


class _AckMessage:
    def __init__(self):
        self.edits = []

    async def edit_text(self, **kwargs):
        self.edits.append(("text", kwargs))

    async def edit_reply_markup(self, **kwargs):
        self.edits.append(("markup", kwargs))


async def _start_side_task(bot, runner_started, *, message_id=101):
    from bot.session_activity import protected_session_ids

    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    t_msg = FakeMessage(chat_id=1234, user_id=42, message_id=message_id, text="проверь X сабагентом")
    ack = _AckMessage()

    async def reply_text(**kwargs):
        t_msg.reply_text_calls.append(kwargs)
        return ack

    t_msg.reply_text = reply_text
    bot._is_message_processing_locked = MagicMock(return_value=True)
    await bot.prompt(FakeUpdate(t_msg), _make_context())
    await asyncio.wait_for(runner_started.wait(), timeout=1.0)
    assert "session-1" in protected_session_ids(42)
    return t_msg, ack


@pytest.mark.asyncio
async def test_side_task_ack_has_own_stop_button_that_cancels_only_side_task():
    from bot.session_activity import protected_session_ids

    bot, runner_started = _make_side_task_bot()
    main_task = asyncio.create_task(asyncio.Event().wait())
    main_turn_id, _ = bot._register_active_turn(
        chat_id=1234, user_id=42, conversation_key=1234, task=main_task, session_id="session-1", original_prompt="big task",
    )
    t_msg, ack = await _start_side_task(bot, runner_started)

    markup = t_msg.reply_text_calls[0]["reply_markup"]
    callback_data = markup.inline_keyboard[0][0].callback_data
    side_turn_id = callback_data.split(":", 1)[1]
    assert side_turn_id != main_turn_id
    # Отдельная задача не подменяет основную при поиске активного хода
    assert bot._find_active_turn_for_chat(1234)[0] == main_turn_id

    query = SimpleNamespace(
        data=callback_data, answer=AsyncMock(), edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=1234),
    )
    await bot.handle_stop_turn_callback(update, _make_context())
    results = await asyncio.gather(*bot._spawned_tasks, return_exceptions=True)

    assert isinstance(results[0], asyncio.CancelledError)
    assert not main_task.done()
    assert ("text", {"text": localized_text("side_task_stopped", "en"), "reply_markup": None}) in ack.edits
    assert side_turn_id not in bot._active_turn_tasks
    assert "session-1" not in protected_session_ids(42)
    bot.openai.record_plugin_exchange.assert_not_awaited()
    main_task.cancel()


@pytest.mark.asyncio
async def test_main_stop_button_also_cancels_side_task():
    bot, runner_started = _make_side_task_bot()
    main_task = asyncio.create_task(asyncio.Event().wait())
    main_turn_id, _ = bot._register_active_turn(
        chat_id=1234, user_id=42, conversation_key=1234, task=main_task, session_id="session-1",
    )
    _t_msg, ack = await _start_side_task(bot, runner_started)

    query = SimpleNamespace(
        data=f"stop_turn:{main_turn_id}", answer=AsyncMock(), edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=1234),
    )
    await bot.handle_stop_turn_callback(update, _make_context())
    results = await asyncio.gather(*bot._spawned_tasks, return_exceptions=True)
    await asyncio.gather(main_task, return_exceptions=True)

    assert main_task.cancelled()
    assert isinstance(results[0], asyncio.CancelledError)
    assert ack.edits[-1][0] == "text"


@pytest.mark.asyncio
async def test_interrupt_message_also_cancels_side_task():
    from bot.steering_router import SteeringDecision

    bot, runner_started = _make_side_task_bot()
    main_task = asyncio.create_task(asyncio.Event().wait())
    bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234, task=main_task, session_id="session-1")
    await _start_side_task(bot, runner_started)
    side_task = bot._spawned_tasks[0]

    bot.openai.classify_mid_run_message = AsyncMock(return_value=SteeringDecision(action="interrupt"))
    stop_msg = FakeMessage(chat_id=1234, user_id=42, message_id=102, text="хватит всё")
    await bot.prompt(FakeUpdate(stop_msg), _make_context())
    await asyncio.gather(side_task, main_task, return_exceptions=True)

    assert side_task.cancelled()
    assert main_task.cancelled()
    assert stop_msg.reply_text_calls[-1]["text"] == localized_text("steering_stopped", "en")


@pytest.mark.asyncio
async def test_steer_redirect_does_not_cancel_side_task():
    from bot.steering_router import SteeringDecision

    bot, runner_started = _make_side_task_bot()
    main_task = asyncio.create_task(asyncio.Event().wait())
    bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234, task=main_task, session_id="session-1")
    await _start_side_task(bot, runner_started)
    side_task = bot._spawned_tasks[0]
    bot._is_active_turn_in_tool_step = MagicMock(return_value=False)

    bot.openai.classify_mid_run_message = AsyncMock(return_value=SteeringDecision(action="steer"))
    await bot.prompt(FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=103, text="только без тестов")), _make_context())
    await asyncio.gather(main_task, return_exceptions=True)
    await asyncio.sleep(0)

    assert main_task.cancelled()
    assert not side_task.done()
    side_task.cancel()
    await asyncio.gather(side_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_side_task_files_are_delivered_as_session_files_and_referenced_in_history(monkeypatch):
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="side_task"))
    bot.config["plugin_storage_root"] = "/storage"
    bot.openai.db = object()
    bot.openai.record_plugin_exchange = AsyncMock()
    response = {"direct_result": {
        "kind": "final",
        "text": "Отчёт готов.",
        "artifacts": [{"kind": "file", "format": "path", "value": "/storage/out/report.csv"}],
    }}

    async def runner():
        return response

    bot.openai.plugin_manager = SimpleNamespace(
        get_plugin=MagicMock(return_value=None), collect_objects=AsyncMock(return_value=[runner]),
    )

    async def fake_send(bot_arg, **kwargs):
        # Регистрация в сессии пишет номер файла прямо в артефакт
        kwargs["response"]["direct_result"]["artifacts"][0]["session_file_short_id"] = "F3"
        return []

    send = AsyncMock(side_effect=fake_send)
    monkeypatch.setattr("bot.telegram.side_controller.send_agent_response", send)
    bot._is_message_processing_locked = MagicMock(return_value=True)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    t_msg = FakeMessage(chat_id=1234, user_id=42, message_id=101, text="сделай отчёт сабагентом")
    context = _make_context()
    await bot.prompt(FakeUpdate(t_msg), context)
    await asyncio.gather(*bot._spawned_tasks)

    send.assert_awaited_once()
    kwargs = send.await_args.kwargs
    assert send.await_args.args[0] is context.bot
    assert kwargs["response"] is response
    assert kwargs["chat_id"] == 1234 and kwargs["reply_to_message_id"] == 101
    assert kwargs["db"] is bot.db and kwargs["session_id"] == "session-1" and kwargs["user_id"] == 42
    assert kwargs["storage_root"] == "/storage"
    # Текст ушёл вместе с файлами, отдельным сообщением не дублируется
    assert [call["text"] for call in t_msg.reply_text_calls] == [localized_text("side_task_started", "en")]
    bot.openai.record_plugin_exchange.assert_awaited_once_with(
        1234, "сделай отчёт сабагентом", "Отчёт готов.\n\n[report.csv: F3]", session_id="session-1",
    )

@pytest.mark.asyncio
async def test_buffer_keeps_sessions_separate_and_combines_same_session():
    bot = _make_bot()
    bot.buffer_timeout = 1
    bot.process_message = AsyncMock()
    messages = []
    for i, (text, session) in enumerate([('one', 'a'), ('two', 'a'), ('three', 'b'), ('four', 'a')]):
        update = FakeUpdate(FakeMessage(message_id=i + 1, text=text, timestamp=1000 + i * 0.1))
        messages.append({'text': text, 'update': update, 'context': _make_context(), 'message_id': i + 1,
                         'message_timestamp': 1000 + i * 0.1, 'session_id': session})
    bot.message_buffer[1234] = {'messages': messages, 'processing': False, 'timer': None}
    await bot.process_buffer(1234)
    assert [(call.args[0], call.kwargs['session_id']) for call in bot.process_message.await_args_list] == [('one two', 'a'), ('three', 'b'), ('four', 'a')]

@pytest.mark.asyncio
async def test_queued_messages_keep_topics_separate():
    bot = _make_bot()
    context = _make_context()
    received = []

    async def run(prompt, update, context, **kwargs):
        received.append(prompt)
        if len(received) == 1:
            for i, topic in enumerate((10, 10, 20)):
                message = FakeMessage(message_id=i + 10, text=str(i))
                message.is_topic_message = True
                message.message_thread_id = topic
                bot._enqueue_steering_message(chat_id=1234, text=str(i), raw_text=str(i), user_id=42,
                    session_id="session-1", update=FakeUpdate(message), context=context, message_id=i + 10, mode="queue")

    bot._process_message_locked = AsyncMock(side_effect=run)
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, text="start"))
    await bot.process_message("start", update, context, session_id="session-1")
    assert received == ["start", "0\n1", "2"]

@pytest.mark.asyncio
async def test_buffer_keeps_topics_separate_and_combines_same_topic():
    bot = _make_bot()
    bot.buffer_timeout = 1
    bot.process_message = AsyncMock()
    messages = []
    for i, topic in enumerate((10, 10, 20)):
        message = FakeMessage(message_id=i + 1, text=str(i), timestamp=1000 + i * 0.1)
        message.is_topic_message = True
        message.message_thread_id = topic
        messages.append({'text': str(i), 'update': FakeUpdate(message), 'context': _make_context(),
                         'message_id': i + 1, 'message_timestamp': 1000 + i * 0.1, 'session_id': 'a'})
    bot.message_buffer[1234] = {'messages': messages, 'processing': False, 'timer': None}
    await bot.process_buffer(1234)
    assert [call.args[0] for call in bot.process_message.await_args_list] == ['0 1', '2']

@pytest.mark.asyncio
async def test_prompt_pins_session_when_message_enters_buffer():
    bot = _make_bot()
    def no_timer(coro, name=None):
        coro.close()
        return SimpleNamespace(done=lambda: False)
    bot._track_task = no_timer
    bot.db.get_active_session_id_async.side_effect = ['a', 'b']
    await bot.prompt(FakeUpdate(FakeMessage(text='one')), _make_context())
    await bot.prompt(FakeUpdate(FakeMessage(text='two')), _make_context())
    assert [item['session_id'] for item in bot.message_buffer[1234]['messages']] == ['a', 'b']
    for item in bot.message_buffer[1234]['messages']:
        bot._release_buffered_session(item)

@pytest.mark.asyncio
async def test_buffer_protects_session_while_waiting_and_releases_on_cancel():
    from bot.session_activity import protected_session_ids
    bot = _make_bot()
    bot.db.get_active_session_id_async.return_value = 'protected-cancel'
    def no_timer(coro, name=None):
        coro.close()
        return SimpleNamespace(done=lambda: False)
    bot._track_task = no_timer
    await bot.prompt(FakeUpdate(FakeMessage(text='one')), _make_context())
    await bot.prompt(FakeUpdate(FakeMessage(text='two')), _make_context())
    assert 'protected-cancel' in protected_session_ids(42)
    entered = asyncio.Event()
    async def wait(_update):
        entered.set()
        await asyncio.Event().wait()
    bot._wait_until_conversation_idle = wait
    task = asyncio.create_task(bot.process_buffer(1234))
    await entered.wait()
    assert bot.message_buffer[1234]['pending_count'] == 2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 'protected-cancel' not in protected_session_ids(42)

@pytest.mark.asyncio
async def test_reset_preserves_real_queued_message_and_processes_it_once():
    from bot.session_activity import _active_sessions, protected_session_ids
    bot = _make_menu_bot()
    helper = object.__new__(OpenAIHelper)
    helper.config = {}
    bot.openai = helper
    update = FakeUpdate(FakeMessage(chat_id=42, user_id=42, text='queued'))
    bot._enqueue_steering_message(chat_id=42, text='queued', raw_text='queued', user_id=42,
                                  session_id='queued-reset', update=update, context=_make_context(),
                                  message_id=1)
    assert _active_sessions[42, 'queued-reset'] == 1
    reset_update = _menu_update('session:back')
    reset_update.callback_query = None
    reset_update.message = reset_update.effective_message
    reset_update.message.is_topic_message = False
    await ChatGPTTelegramBot.reset(bot, reset_update, _make_context())
    assert helper.count_steering_messages(42) == 1
    await bot._flush_steering_to_buffer(42)
    assert _active_sessions[42, 'queued-reset'] == 1
    bot.process_message = AsyncMock()
    await bot.process_buffer(42)
    bot.process_message.assert_awaited_once()
    assert bot.process_message.await_args.kwargs['session_id'] == 'queued-reset'
    assert helper.count_steering_messages(42) == 0
    assert 'queued-reset' not in protected_session_ids(42)

@pytest.mark.asyncio
@pytest.mark.parametrize("running_session", ["old-session", None])
async def test_other_session_message_waits_without_interrupting_active_turn(running_session):
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="interrupt"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    task = asyncio.create_task(asyncio.sleep(30))
    turn_id, entry = bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234,
                                                task=task, session_id=running_session)
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, text="new task"))
    try:
        await bot.prompt(update, _make_context())
        assert not entry["cancelled"]
        assert [x.text for x in bot.openai.snapshot_steering_messages(1234, session_id="session-1", user_id=42)] == ["new task"]
        await bot._flush_steering_to_buffer(1234)
        assert [(x["text"], x["session_id"]) for x in bot.message_buffer[1234]["messages"]] == [("new task", "session-1")]
        bot.message_buffer[1234]["processing"] = False
        bot.process_message = AsyncMock()
        await bot.process_buffer(1234)
        bot.process_message.assert_awaited_once()
        assert bot.process_message.await_args.args[0] == "new task"
        assert bot.process_message.await_args.kwargs["session_id"] == "session-1"
        assert "session-1" not in bot._protected_session_ids(1234)
    finally:
        bot._unregister_active_turn(turn_id)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_non_author_cannot_interrupt_or_discard_queue():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="interrupt"))
    bot.config["admin_user_ids"] = "999"
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    bot.openai.enqueue_steering_message(1234, "waiting", session_id="session-1", user_id=42, mode="queue")
    task = asyncio.create_task(asyncio.sleep(30))
    turn_id, entry = bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234,
                                                task=task, session_id="session-1")
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=43, text="@bot stop", chat_type="group"))
    try:
        await bot.prompt(update, _make_context())
        assert not entry["cancelled"]
        assert len(bot.openai.snapshot_steering_messages(1234, session_id="session-1", user_id=42)) == 1
        assert update.message.reply_text_calls[0]["text"] == localized_text("steering_stop_forbidden", "en")
    finally:
        bot._unregister_active_turn(turn_id)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_queue_snapshot_is_filtered_and_does_not_remove_items():
    queue = SteeringQueue()
    for user, session, text in [(1, "a", "first"), (2, "a", "private"), (1, "b", "other"), (1, "a", "last")]:
        queue.enqueue(100, SteeringMessage(text=text, raw_text=text, chat_id=100, user_id=user, session_id=session, mode="queue"))
    assert [item.text for item in queue.snapshot(100, session_id="a", user_id=1)] == ["first", "last"]
    assert [item.text for item in queue.snapshot(100, session_id="a", user_id=1)] == ["first", "last"]
    assert queue.count(100) == 4

@pytest.mark.asyncio
async def test_queue_button_reads_current_items_without_removing_and_shows_empty():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="queue_next"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, text="x" * 300))
    await bot.prompt(update, _make_context())
    button = update.message.reply_text_calls[0]["reply_markup"].inline_keyboard[0][0]
    query = SimpleNamespace(data=button.callback_data, answer=AsyncMock(), message=SimpleNamespace(reply_text=AsyncMock()))
    callback = SimpleNamespace(callback_query=query, effective_chat=update.effective_chat, effective_user=update.effective_user)
    await bot.handle_queue_callback(callback, _make_context())
    await bot.handle_queue_callback(callback, _make_context())
    texts = [call.kwargs["text"] for call in query.message.reply_text.await_args_list]
    assert texts[0] == texts[1] and "Waiting: 1" in texts[0] and len(texts[0]) < 200
    assert len(bot.openai.snapshot_steering_messages(1234, session_id="session-1", user_id=42)) == 1
    bot.openai.drain_steering_messages(1234, session_id="session-1", exact_session=True)
    await bot.handle_queue_callback(callback, _make_context())
    assert query.message.reply_text.await_args.kwargs["text"] == localized_text("steering_queue_empty", "en")


def test_clear_session_preserves_other_and_unknown_sessions():
    queue = SteeringQueue()
    for session in ("a", "b", None):
        queue.enqueue(100, SteeringMessage(text=str(session), raw_text=str(session), chat_id=100, session_id=session, mode="queue"))
    queue.drain(100, session_id="a", exact_session=True)
    assert [item.session_id for item in queue.drain(100)] == ["b", None]
    for session in ("a", None):
        queue.enqueue(100, SteeringMessage(text=str(session), raw_text=str(session), chat_id=100, session_id=session, mode="queue"))
    queue.drain(100, session_id=None, exact_session=True)
    assert [item.session_id for item in queue.drain(100)] == ["a"]

@pytest.mark.asyncio
async def test_request_without_session_does_not_consume_other_session_queue():
    bot = _make_bot()
    bot._pinned_session_id = AsyncMock(return_value=None)
    calls = []
    async def run(prompt, update, context, **kwargs):
        calls.append((prompt, kwargs.get("session_id")))
        bot.openai.enqueue_steering_message(1234, "session B", session_id="B", mode="queue", update=update, context=context)
    bot._process_message_locked = AsyncMock(side_effect=run)
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, text="session A"))
    await bot.process_message("session A", update, _make_context())
    assert calls == [("session A", None)]
    await bot._flush_steering_to_buffer(1234)
    assert [(item["text"], item["session_id"]) for item in bot.message_buffer[1234]["messages"]] == [("session B", "B")]


@pytest.mark.asyncio
async def test_interrupt_does_not_cancel_unrelated_session_side_task():
    from bot.steering_router import SteeringDecision

    bot = _make_router_bot(SteeringDecision(action="interrupt"))
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    main, side = [asyncio.create_task(asyncio.Event().wait()) for _ in range(2)]
    bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234, task=main, session_id="session-1")
    _, other = bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234, task=side,
                                         session_id="session-2", side_task=True)
    try:
        await bot.prompt(FakeUpdate(FakeMessage(chat_id=1234, user_id=42, text="стоп")), _make_context())
        assert not other["cancelled"]
        assert main.cancelling()
    finally:
        main.cancel()
        side.cancel()
        await asyncio.gather(main, side, return_exceptions=True)

@pytest.mark.asyncio
async def test_interrupt_reports_when_busy_turn_has_no_cancellable_task():
    from bot.steering_router import SteeringDecision
    bot = _make_router_bot(SteeringDecision(action='interrupt', follow_up=False))
    bot.message_buffer[1234] = {'messages': [], 'processing': True, 'timer': None}
    _, entry = bot._register_active_turn(chat_id=1234, user_id=42, conversation_key=1234,
                                          session_id='session-1', original_prompt='work')
    entry['task'] = None
    update = FakeUpdate(FakeMessage(chat_id=1234, user_id=42, message_id=150, text='stop'))
    await bot.prompt(update, _make_context())
    assert not entry['cancelled']
    assert update.message.reply_text_calls[0]['text'] == localized_text('steering_nothing_to_stop', 'en')


@pytest.mark.asyncio
async def test_group_queue_keeps_each_authors_update_and_context_in_order():
    bot = _make_bot()
    bot._pinned_session_id = AsyncMock(return_value="shared")
    calls = []

    async def run(prompt, update, context, **kwargs):
        calls.append((prompt, update.effective_user.id, context.bot.id))
        if prompt == "start":
            for index, author in enumerate((42, 43, 42), start=1):
                text = f"task {index}"
                message = FakeMessage(chat_id=-100, user_id=author, message_id=index,
                                      text=text, chat_type="group")
                bot.openai.enqueue_steering_message(
                    -100, text, session_id="shared", mode="queue", user_id=author,
                    update=FakeUpdate(message), context=_make_context(bot_id=100 + index),
                )
        elif prompt == "task 1":
            assert bot._queued_messages(-100, "shared", 43) == ["task 2"]
            assert bot._queued_messages(-100, "shared", 42) == ["task 3"]
            assert bot.message_buffer[-100]["pending_count"] == 2

    bot._process_message_locked = AsyncMock(side_effect=run)
    start = FakeUpdate(FakeMessage(chat_id=-100, user_id=42, text="start", chat_type="group"))
    await bot.process_message("start", start, _make_context(bot_id=100))
    assert calls == [("start", 42, 100), ("task 1", 42, 101), ("task 2", 43, 102), ("task 3", 42, 103)]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_failed_group_followup_keeps_earlier_queue_ahead_of_new_messages(error):
    bot = _make_bot()
    bot._pinned_session_id = AsyncMock(return_value="shared")
    buffer = bot._ensure_message_buffer(-100)
    buffer["processing"] = True

    async def run(prompt, update, context, **kwargs):
        if prompt == "start":
            for text, author in (("first", 42), ("second", 43), ("third", 42)):
                message = FakeMessage(chat_id=-100, user_id=author, text=text, chat_type="group")
                bot.openai.enqueue_steering_message(
                    -100, text, session_id="shared", mode="queue", user_id=author,
                    update=FakeUpdate(message), context=context,
                )
        elif prompt == "first":
            buffer["messages"].append({"text": "latest"})
            raise error("follow-up failed")

    bot._process_message_locked = AsyncMock(side_effect=run)
    start = FakeUpdate(FakeMessage(chat_id=-100, user_id=42, text="start", chat_type="group"))
    with pytest.raises(error, match="follow-up failed"):
        await bot.process_message("start", start, _make_context())
    assert [item["text"] for item in buffer["messages"]] == ["second", "third", "latest"]
    for item in buffer["messages"][:2]:
        bot._release_buffered_session(item)

@pytest.mark.asyncio
async def test_direct_turn_flushes_other_session_queue_in_order():
    bot = _make_bot()
    context = _make_context()
    first = FakeUpdate(FakeMessage(user_id=42, text="document caption"))
    queued = [FakeUpdate(FakeMessage(user_id=user, text=text, timestamp=1001 + i))
              for i, (user, text) in enumerate([(43, "first"), (44, "second")])]

    async def run(*args, **kwargs):
        for update in queued:
            bot._enqueue_steering_message(chat_id=1234, text=update.message.text,
                raw_text=update.message.text, user_id=update.effective_user.id,
                session_id="session-2", update=update, context=context,
                message_id=update.message.message_id, mode="queue")

    bot._process_message_locked = AsyncMock(side_effect=run)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    await bot.process_message("document caption", first, context, session_id="session-1")
    messages = bot.message_buffer[1234]["messages"]
    assert [(m["text"], m["update"].effective_user.id, m["session_id"]) for m in messages] == [
        ("first", 43, "session-2"), ("second", 44, "session-2")]
    bot.message_buffer[1234]["processing"] = False
    bot.process_message = AsyncMock()
    await bot.process_buffer(1234)
    assert [(c.args[0], c.kwargs["session_id"]) for c in bot.process_message.await_args_list] == [
        ("first", "session-2"), ("second", "session-2")]
    assert bot.openai.count_steering_messages(1234) == 0


@pytest.mark.asyncio
async def test_stop_preserves_other_authors_queued_request_for_execution():
    bot = _make_bot()
    context = _make_context()
    update = FakeUpdate(FakeMessage(user_id=43, text="other task", chat_type="group"))
    bot._enqueue_steering_message(chat_id=1234, text="other task", raw_text="other task",
        user_id=43, session_id="session-1", update=update, context=context, message_id=1, mode="queue")
    bot._enqueue_steering_message(chat_id=1234, text="clarification", raw_text="clarification",
        user_id=42, session_id="session-1", update=update, context=context, message_id=2, mode="steer")
    bot._enqueue_steering_message(chat_id=1234, text="own task", raw_text="own task",
        user_id=42, session_id="session-1", update=update, context=context, message_id=3, mode="queue")
    task = asyncio.create_task(asyncio.sleep(30))
    entry = {"chat_id": 1234, "session_id": "session-1", "user_id": 42, "task": task}
    bot._cancel_turn_entry(entry)
    await asyncio.gather(task, return_exceptions=True)
    bot.message_buffer[1234] = {"messages": [], "processing": True, "timer": None}
    await bot._flush_steering_to_buffer(1234)
    bot.message_buffer[1234]["processing"] = False
    bot.process_message = AsyncMock()
    await bot.process_buffer(1234)
    assert bot.process_message.await_count == 1
    assert bot.process_message.await_args.args[0] == "other task"
    assert bot.process_message.await_args.args[1].effective_user.id == 43


@pytest.mark.asyncio
async def test_album_pins_first_session_and_releases_on_cancel():
    bot = _make_bot()
    bot.media_group_timeout = 60
    bot.media_group_lock = asyncio.Lock()
    bot.media_group_buffer = {}
    bot._track_task = lambda coro, **kwargs: asyncio.create_task(coro)
    first = FakeMessage(message_id=1, photo=[SimpleNamespace(file_id="one")])
    first.media_group_id = "album"
    second = FakeMessage(message_id=2, photo=[SimpleNamespace(file_id="two")])
    second.media_group_id = "album"
    await bot._queue_vision_media_group(FakeUpdate(first), _make_context(), "session-1")
    await bot._queue_vision_media_group(FakeUpdate(second), _make_context(), "session-2")
    data = bot.media_group_buffer[(1234, "album")]
    assert [item["session_id"] for item in data["items"]] == ["session-1", "session-1"]
    assert "session-1" in bot._protected_session_ids(42)
    data["timer"].cancel()
    await asyncio.gather(data["timer"], return_exceptions=True)
    assert "session-1" not in bot._protected_session_ids(42)
    assert not bot.media_group_buffer

@pytest.mark.asyncio
@pytest.mark.parametrize('addressed_first', [True, False])
async def test_group_buffer_filters_each_message_before_combining(addressed_first):
    bot = _make_bot()
    def no_timer(coro, name=None):
        coro.close()
        return SimpleNamespace(done=lambda: False)
    bot._track_task = no_timer
    addressed = FakeUpdate(FakeMessage(chat_id=-100, chat_type='group', text='@bot question', message_id=1))
    unrelated = FakeUpdate(FakeMessage(chat_id=-100, chat_type='group', text='unrelated', message_id=2))
    for update in ([addressed, unrelated] if addressed_first else [unrelated, addressed]):
        await bot.prompt(update, _make_context())
    assert [item['text'] for item in bot.message_buffer[-100]['messages']] == ['question']
    for item in bot.message_buffer[-100]['messages']:
        bot._release_buffered_session(item)

@pytest.mark.asyncio
async def test_resend_uses_author_and_session_and_clears_command_entities():
    from contextlib import nullcontext
    bot = _make_bot()
    bot._ensure_allowed = AsyncMock(return_value=True)
    bot.last_message = {(42, 42, 'session-1'): 'original exact text', (42, 43, 'session-1'): 'other'}
    bot.prompt = AsyncMock()
    msg = FakeMessage(chat_id=42, text='/resend')
    msg.entities = ('command',)
    msg._unfrozen = lambda: nullcontext(msg)
    await bot.resend(FakeUpdate(msg), _make_context())
    assert msg.text == 'original exact text'
    assert msg.entities == ()
    assert bot.last_message[(42, 42, 'session-1')] == 'original exact text'
    bot.db.get_active_session_id_async.return_value = 'session-2'
    msg = FakeMessage(chat_id=42, text='/resend')
    await bot.resend(FakeUpdate(msg), _make_context())
    assert msg.reply_text_calls
    bot.prompt.assert_awaited_once()

@pytest.mark.asyncio
async def test_resend_first_request_after_session_is_created():
    from contextlib import nullcontext
    bot = _make_bot()
    bot.db.get_active_session_id_async.return_value = None
    bot._ensure_usage_tracker = AsyncMock()
    bot._ensure_allowed = AsyncMock(return_value=True)

    async def create_session(*args, **kwargs):
        bot.db.get_active_session_id_async.return_value = "created-session"
        return True

    bot._try_handle_plugin_prompt = AsyncMock(side_effect=create_session)
    initial = FakeUpdate(FakeMessage(chat_id=42, text="first request"))
    await bot.process_message("first request", initial, _make_context())
    bot.prompt = AsyncMock()
    msg = FakeMessage(chat_id=42, text="/resend")
    msg.entities = ("command",)
    msg._unfrozen = lambda: nullcontext(msg)
    await bot.resend(FakeUpdate(msg), _make_context())
    assert msg.text == "first request"
    assert msg.entities == ()
    bot.prompt.assert_awaited_once()


@pytest.mark.asyncio
async def test_group_resend_keeps_accepted_text_when_moved_from_queue_to_buffer():
    from contextlib import nullcontext

    bot = _make_bot()
    bot._ensure_allowed = AsyncMock(return_value=True)
    bot.last_message = {(-100, 42, "session-1"): "Привет"}
    bot.message_buffer[-100] = {"messages": [], "processing": True, "timer": None}
    bot._find_active_turn_for_chat = lambda chat_id: ("turn", {"session_id": "other"})
    message = FakeMessage(chat_id=-100, user_id=42, text="/resend", chat_type="group")
    message._unfrozen = lambda: nullcontext(message)
    await bot.resend(FakeUpdate(message), _make_context())
    await bot._flush_steering_to_buffer(-100)
    bot.message_buffer[-100]["processing"] = False
    bot.process_message = AsyncMock()
    await bot.process_buffer(-100)
    assert bot.process_message.await_args.args[0] == "Привет"
    assert bot.process_message.await_args.kwargs["skip_group_trigger_check"] is True


@pytest.mark.asyncio
async def test_resend_keeps_original_session_if_switched_during_budget_check():
    from contextlib import nullcontext

    bot = _make_bot()
    bot._ensure_allowed = AsyncMock(return_value=True)
    bot.last_message = {(42, 42, "session-1"): "Покажи погоду"}
    bot.message_buffer[42] = {"messages": [], "processing": False, "timer": SimpleNamespace(done=lambda: False)}
    message = FakeMessage(chat_id=42, text="/resend")
    message._unfrozen = lambda: nullcontext(message)

    async def switch_session(*args):
        bot.db.get_active_session_id_async.return_value = "session-2"
        return True

    bot.check_allowed_and_within_budget.side_effect = switch_session
    await bot.resend(FakeUpdate(message), _make_context())
    item, = bot.message_buffer[42]["messages"]
    bot._release_buffered_session(item)
    assert item["session_id"] == "session-1"
    assert item["text"] == "Покажи погоду"

@pytest.mark.asyncio
async def test_deferred_queue_checks_each_author_budget_and_restores_language():
    from bot.i18n import get_current_language, set_current_language, reset_current_language

    bot = _make_bot()
    bot._pinned_session_id = AsyncMock(return_value="shared")
    bot._get_user_language_async = AsyncMock(side_effect=lambda update: {42: "en", 43: "ru"}[update.effective_user.id])
    bot.check_allowed_and_within_budget = AsyncMock(side_effect=lambda update, context: update.effective_user.id != 43)
    calls = []

    async def run(prompt, update, context, **kwargs):
        calls.append((prompt, update.effective_user.id, get_current_language()))
        if prompt == "start":
            for index, author in enumerate((42, 43, 42)):
                message = FakeMessage(chat_id=-100, user_id=author, message_id=index + 1,
                                      text=f"task {index}", chat_type="group")
                bot.openai.enqueue_steering_message(-100, f"task {index}", session_id="shared",
                    mode="queue", user_id=author, update=FakeUpdate(message), context=_make_context())

    bot._process_message_locked = AsyncMock(side_effect=run)
    start = FakeUpdate(FakeMessage(chat_id=-100, user_id=42, text="start", chat_type="group"))
    token = set_current_language("ru")
    try:
        await bot.process_message("start", start, _make_context())
        assert get_current_language() == "ru"
    finally:
        reset_current_language(token)
    assert calls == [("start", 42, "ru"), ("task 0", 42, "en"), ("task 2", 42, "en")]
    assert bot.check_allowed_and_within_budget.await_count == 3

@pytest.mark.asyncio
async def test_queue_cancel_rejects_stale_or_other_author_and_removes_last():
    bot = _make_bot()
    chat_id = -100
    ctx = _make_context()
    for number in (10, 11):
        message = FakeMessage(chat_id=chat_id, user_id=42, message_id=number, text=f"task {number}", chat_type="group")
        bot.openai.enqueue_steering_message(chat_id, message.text, raw_text=message.text,
            session_id="shared", mode="queue", user_id=42, message_id=number,
            update=FakeUpdate(message), context=ctx, message_timestamp=float(number))

    def callback(author, number):
        query = SimpleNamespace(data=f"queue_cancel:shared:{number}", answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
        return SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=chat_id), effective_user=SimpleNamespace(id=author))

    stale = callback(42, 10)
    await bot.handle_queue_cancel(stale, ctx)
    assert len(bot._queued_messages(chat_id, "shared", 42)) == 2
    foreign = callback(43, 11)
    await bot.handle_queue_cancel(foreign, ctx)
    assert len(bot._queued_messages(chat_id, "shared", 42)) == 2
    current = callback(42, 11)
    await bot.handle_queue_cancel(current, ctx)
    assert bot._queued_messages(chat_id, "shared", 42) == ["task 10"]
    await bot.handle_queue_cancel(current, ctx)
    assert bot._queued_messages(chat_id, "shared", 42) == ["task 10"]

@pytest.mark.asyncio
async def test_queue_cancel_pending_buffer_releases_session_and_skips_processing():
    bot = _make_bot()
    chat_id = -100
    ctx = _make_context()
    message = FakeMessage(chat_id=chat_id, user_id=42, message_id=15, text="later", chat_type="group")
    update = FakeUpdate(message)
    payload = bot._buffer_message_payload(prompt="later", update=update, context=ctx, message_id=15, session_id="shared")
    data = bot._ensure_message_buffer(chat_id)
    data["pending_messages"] = [payload]
    data["pending_count"] = 1
    query = SimpleNamespace(data="queue_cancel:shared:15", answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
    callback = SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=chat_id), effective_user=SimpleNamespace(id=42))
    await bot.handle_queue_cancel(callback, ctx)
    assert payload["_cancelled"]
    assert "_session_protected" not in payload
    assert data["pending_messages"] == []
    assert data["pending_count"] == 0

@pytest.mark.asyncio
async def test_queue_preview_shows_last_fifteen_and_keeps_final_emoji():
    bot = _make_bot()
    chat_id = -100
    ctx = _make_context()
    for number in range(1, 18):
        message = FakeMessage(chat_id=chat_id, user_id=42, message_id=number, text="😀" * 110, chat_type="group")
        bot.openai.enqueue_steering_message(chat_id, message.text, session_id="shared", mode="queue",
            user_id=42, message_id=number, update=FakeUpdate(message), context=ctx, message_timestamp=float(number))
    query = SimpleNamespace(data="steering_queue:shared", answer=AsyncMock(), message=SimpleNamespace(reply_text=AsyncMock()))
    await bot.handle_queue_callback(SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=chat_id),
                                                     effective_user=SimpleNamespace(id=42)), ctx)
    text = query.message.reply_text.await_args.kwargs["text"]
    assert "3. " + "😀" * 110 in text
    assert "17. " + "😀" * 110 in text
    assert len(text.encode("utf-16-le")) // 2 < 4096


def test_steering_buffer_preserves_mode():
    bot = _make_bot()
    message = FakeMessage(chat_id=-100, user_id=42, message_id=1, text="followup", chat_type="group")
    item = SteeringMessage(text="followup", raw_text="followup", chat_id=-100, user_id=42,
                           session_id="shared", update=FakeUpdate(message), context=_make_context(),
                           message_id=1, mode="steer")
    payload = bot._steering_buffer_payload(item)
    assert payload["mode"] == "steer"
    bot._release_buffered_session(payload)


@pytest.mark.asyncio
async def test_wrap_with_indicator_cancels_inner_task_and_waits_for_cleanup():
    from bot.utils import wrap_with_indicator

    started = asyncio.Event()
    release_work = asyncio.Event()
    cleanup_done = False
    completed = False

    async def inner_work():
        nonlocal cleanup_done, completed
        started.set()
        try:
            await release_work.wait()
            completed = True
        finally:
            await asyncio.sleep(0)
            cleanup_done = True

    chat = SimpleNamespace(send_action=AsyncMock())
    update = SimpleNamespace(
        effective_chat=chat,
        effective_message=SimpleNamespace(is_topic_message=False),
    )
    app = SimpleNamespace(create_task=lambda coro, update=None: asyncio.create_task(coro))
    context = SimpleNamespace(application=app)

    outer = asyncio.create_task(
        wrap_with_indicator(update, context, inner_work, chat_action="typing")
    )
    await started.wait()

    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer

    # Inner task must be cancelled and its cleanup finished before outer exits.
    assert cleanup_done is True
    release_work.set()
    await asyncio.sleep(0)
    assert completed is False


def test_private_steer_reply_keeps_replied_text():
    bot = _make_bot()
    message = FakeMessage(
        chat_id=1234, user_id=42, message_id=9, text="исправь это",
        reply_to_message=SimpleNamespace(from_user=FakeUser(777), text="Старый план"),
    )

    bot._enqueue_steering_message(
        chat_id=1234, text="исправь это", raw_text="исправь это", user_id=42, session_id="session-1",
        update=FakeUpdate(message), context=_make_context(), message_id=9,
    )

    item, = bot.openai.drain_steering_messages(1234)
    assert item.text.endswith('message_text: "Старый план"')
    assert item.raw_text == "исправь это"
