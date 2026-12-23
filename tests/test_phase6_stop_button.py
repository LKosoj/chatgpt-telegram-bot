from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.messengers import Keyboard
from bot.steering import SteeringQueue
from bot.telegram_bot import ChatGPTTelegramBot
from bot.utils import BusyStatusMessage


def _make_bot_stub(*, admin_user_ids: str = "999") -> ChatGPTTelegramBot:
    bot = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot.config = {
        "bot_language": "ru",
        "admin_user_ids": admin_user_ids,
        "stream": False,
        "enable_quoting": False,
        "group_trigger_keyword": "",
    }
    bot._active_turn_tasks = {}
    bot._fallback_steering_queue = SteeringQueue()
    bot.last_message = {}
    bot.openai = SimpleNamespace(
        plugin_manager=None,
    )
    return bot


@pytest.mark.asyncio
async def test_busy_status_renders_compact_step_and_attaches_stop_button():
    sent_kwargs: list[dict] = []
    edited_kwargs: list[dict] = []
    deleted = False

    class _FakeMessage:
        async def edit_text(self, **kwargs):
            edited_kwargs.append(kwargs)

        async def delete(self):
            nonlocal deleted
            deleted = True

        async def edit_reply_markup(self, **kwargs):
            pass

    class _FakeIncomingMessage:
        message_id = 10
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            sent_kwargs.append(kwargs)
            return _FakeMessage()

    tasks_state = [
        {"id": "1", "content": "Собрать данные", "status": "completed"},
        {"id": "2", "content": "Проанализировать логи", "status": "in_progress"},
        {"id": "3", "content": "Подготовить отчёт", "status": "pending"},
        {"id": "4", "content": "Отправить итог", "status": "pending"},
    ]

    update = SimpleNamespace(
        effective_message=_FakeIncomingMessage(),
        effective_chat=SimpleNamespace(id=100, type="private"),
    )
    status = BusyStatusMessage(
        update=update,
        context=SimpleNamespace(),
        description="Готовлю ответ...",
        config={"bot_language": "ru", "enable_quoting": False},
        plan_provider=lambda: list(tasks_state),
        stop_callback_data="stop_turn:abc123",
    )

    assert await status._send() is True
    assert len(sent_kwargs) == 1
    first_text = sent_kwargs[0]["text"]
    assert "⏳ Шаг 2/4: Проанализировать логи…" in first_text
    assert "✅ 1. Собрать данные" in first_text
    assert "🔄 2. Проанализировать логи" in first_text

    markup = sent_kwargs[0]["reply_markup"]
    assert isinstance(markup, Keyboard)
    assert markup.inline_keyboard[0][0].text == "⏹️ Стоп"
    assert markup.inline_keyboard[0][0].callback_data == "stop_turn:abc123"

    # Advance plan and verify _edit updates text and keeps Stop button
    tasks_state[1]["status"] = "completed"
    tasks_state[2]["status"] = "in_progress"
    await status._edit()
    assert len(edited_kwargs) == 1
    assert "⏳ Шаг 3/4: Подготовить отчёт…" in edited_kwargs[0]["text"]
    assert isinstance(edited_kwargs[0]["reply_markup"], Keyboard)

    await status.stop()
    assert deleted is True
    assert status.message is None


@pytest.mark.asyncio
async def test_busy_status_stop_removes_button_when_delete_fails():
    cleared_markups: list[object] = []

    class _UndeletableMessage:
        async def delete(self):
            raise RuntimeError("cannot delete")

        async def edit_reply_markup(self, *, reply_markup=None):
            cleared_markups.append(reply_markup)

    status = BusyStatusMessage(
        update=SimpleNamespace(effective_message=None),
        context=SimpleNamespace(),
        description="Loading",
        stop_callback_data="stop_turn:xyz",
    )
    status.message = _UndeletableMessage()

    await status.finish()

    assert cleared_markups == [None]
    assert status.message is None


@pytest.mark.asyncio
async def test_handle_stop_turn_callback_cancels_task_and_clears_steering():
    bot = _make_bot_stub()
    started = asyncio.Event()
    cancelled_seen = False

    async def _long_running():
        nonlocal cancelled_seen
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled_seen = True
            raise

    task = asyncio.create_task(_long_running())
    await started.wait()

    turn_id, entry = bot._register_active_turn(
        chat_id=100,
        user_id=42,
        conversation_key=100,
        task=task,
        session_id="s1",
    )
    bot._enqueue_steering_message(
        chat_id=100,
        text="follow-up",
        raw_text="follow-up",
        user_id=42,
        session_id="s1",
        update=SimpleNamespace(effective_chat=SimpleNamespace(id=100, type="private"),
                               effective_user=SimpleNamespace(id=42)),
        context=SimpleNamespace(),
        message_id=11,
    )

    query = SimpleNamespace(
        data=f"stop_turn:{turn_id}",
        from_user=SimpleNamespace(id=42),
        message=SimpleNamespace(chat=SimpleNamespace(id=100)),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(id=100),
    )

    await bot.handle_stop_turn_callback(update, SimpleNamespace())

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled_seen is True
    assert entry["cancelled"] is True
    assert bot._drain_steering_messages(100) == []
    query.edit_message_text.assert_awaited_once_with(
        text="⏹️ Выполнение остановлено.",
        reply_markup=None,
    )


@pytest.mark.asyncio
async def test_handle_stop_turn_callback_rejects_unauthorized_user():
    bot = _make_bot_stub(admin_user_ids="999")
    task = asyncio.create_task(asyncio.sleep(30))
    try:
        turn_id, entry = bot._register_active_turn(
            chat_id=100,
            user_id=42,
            conversation_key=100,
            task=task,
        )
        query = SimpleNamespace(
            data=f"stop_turn:{turn_id}",
            from_user=SimpleNamespace(id=777),
            message=SimpleNamespace(chat=SimpleNamespace(id=100)),
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            edit_message_reply_markup=AsyncMock(),
        )
        update = SimpleNamespace(
            callback_query=query,
            effective_user=SimpleNamespace(id=777),
            effective_chat=SimpleNamespace(id=100),
        )

        await bot.handle_stop_turn_callback(update, SimpleNamespace())

        assert entry["cancelled"] is False
        assert not task.cancelled()
        query.answer.assert_awaited_once()
        assert query.answer.call_args.kwargs.get("show_alert") is True
        query.edit_message_text.assert_not_awaited()
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_handle_stop_turn_callback_allows_admin():
    bot = _make_bot_stub(admin_user_ids="999")
    task = asyncio.create_task(asyncio.sleep(30))
    turn_id, entry = bot._register_active_turn(
        chat_id=100,
        user_id=42,
        conversation_key=100,
        task=task,
    )
    query = SimpleNamespace(
        data=f"stop_turn:{turn_id}",
        from_user=SimpleNamespace(id=999),
        message=SimpleNamespace(chat=SimpleNamespace(id=100)),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=999),
        effective_chat=SimpleNamespace(id=100),
    )

    await bot.handle_stop_turn_callback(update, SimpleNamespace())
    with pytest.raises(asyncio.CancelledError):
        await task

    assert entry["cancelled"] is True
    query.edit_message_text.assert_awaited_once_with(
        text="⏹️ Выполнение остановлено.",
        reply_markup=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("language, notice", [("ru", "Выполнение уже завершено."), ("de", "Die Ausführung ist bereits beendet.")])
async def test_handle_stop_turn_callback_handles_already_finished_turn(language, notice):
    bot = _make_bot_stub()
    bot.config["bot_language"] = language
    query = SimpleNamespace(
        data="stop_turn:nonexistent",
        from_user=SimpleNamespace(id=42),
        message=SimpleNamespace(chat=SimpleNamespace(id=100)),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(id=100),
    )

    await bot.handle_stop_turn_callback(update, SimpleNamespace())

    query.answer.assert_awaited_once_with(notice)
    query.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)
    query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_message_locked_handles_user_stop_without_error_reply():
    bot = _make_bot_stub()
    entered_model = asyncio.Event()
    queries = []

    async def _slow_chat_response(**kwargs):
        queries.append(kwargs["query"])
        entered_model.set()
        await asyncio.sleep(30)
        return "never", 0

    bot.openai = SimpleNamespace(
        plugin_manager=None,
        get_current_model_async=AsyncMock(return_value="gpt-test"),
        prepare_chat_mode=AsyncMock(return_value=True),
        get_chat_response=_slow_chat_response,
    )
    bot._pinned_session_id = AsyncMock(return_value="sess-1")
    bot._ensure_usage_tracker = AsyncMock()
    bot._try_handle_plugin_prompt = AsyncMock(return_value=False)
    bot._dispatch_user_message = AsyncMock()
    bot._resolve_replied_file_for_model = AsyncMock(return_value=None)
    bot._dispatch_session_reset = AsyncMock()
    bot._cleanup_replied_file_context = lambda ctx: None

    status_msg = SimpleNamespace(
        edit_text=AsyncMock(),
        delete=AsyncMock(),
        edit_reply_markup=AsyncMock(),
    )
    incoming_message = SimpleNamespace(
        message_id=55,
        text="Сделай сложную задачу",
        reply_to_message=SimpleNamespace(text="Старый план", from_user=SimpleNamespace(id=1, is_bot=True)),
        from_user=SimpleNamespace(id=42, name="alice"),
        message_thread_id=None,
        is_topic_message=False,
        reply_text=AsyncMock(return_value=status_msg),
        reply_chat_action=AsyncMock(),
    )
    update = SimpleNamespace(
        message=incoming_message,
        effective_message=incoming_message,
        effective_chat=SimpleNamespace(id=100, type="private"),
        effective_user=SimpleNamespace(id=42, name="alice"),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(id=1, send_chat_action=AsyncMock()),
        application=SimpleNamespace(
            create_task=lambda coro, update=None: asyncio.create_task(coro)
        ),
    )

    turn_task = asyncio.create_task(
        bot._process_message_locked("Сделай сложную задачу", update, context)
    )
    await asyncio.wait_for(entered_model.wait(), timeout=5.0)
    # Модель видит, на какое сообщение ответил пользователь
    assert queries[0].endswith('message_text: "Старый план"')

    assert len(bot._active_turn_tasks) == 1
    turn_id = next(iter(bot._active_turn_tasks))

    query = SimpleNamespace(
        data=f"stop_turn:{turn_id}",
        from_user=SimpleNamespace(id=42),
        message=SimpleNamespace(chat=SimpleNamespace(id=100)),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    cb_update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(id=100),
    )

    await bot.handle_stop_turn_callback(cb_update, context)
    # Turn should finish cleanly without raising CancelledError
    result = await turn_task
    assert result is None
    # Turn entry must be unregistered in finally
    assert turn_id not in bot._active_turn_tasks
    # No chat_fail error reply was sent (only the initial busy status reply if sent)
    for call in incoming_message.reply_text.call_args_list:
        assert "chat_fail" not in str(call)

@pytest.mark.asyncio
async def test_stopping_side_task_preserves_main_and_queue():
    from bot.steering import SteeringMessage

    bot = _make_bot_stub()
    main = asyncio.create_task(asyncio.sleep(30))
    side = asyncio.create_task(asyncio.sleep(30))
    _, main_entry = bot._register_active_turn(chat_id=100, user_id=42, conversation_key=100, task=main)
    side_id, side_entry = bot._register_active_turn(chat_id=100, user_id=42, conversation_key=100, task=side, side_task=True)
    bot._fallback_steering_queue.enqueue(100, SteeringMessage(text="next", raw_text="next", chat_id=100, user_id=42, session_id="s1", mode="queue"))
    query = SimpleNamespace(data=f"stop_turn:{side_id}", from_user=SimpleNamespace(id=42),
                            message=SimpleNamespace(chat=SimpleNamespace(id=100)), answer=AsyncMock(),
                            edit_message_text=AsyncMock(), edit_message_reply_markup=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=100))
    try:
        await bot.handle_stop_turn_callback(update, SimpleNamespace())
        assert side_entry["cancelled"] and not main_entry["cancelled"]
        assert [x.text for x in bot._drain_steering_messages(100)] == ["next"]
    finally:
        main.cancel()
        await asyncio.gather(main, side, return_exceptions=True)

@pytest.mark.asyncio
@pytest.mark.parametrize("active_session,other_session", [("a", "b"), (None, "b"), ("a", None)])
async def test_stopping_main_only_clears_its_session(active_session, other_session):
    from bot.steering import SteeringMessage

    bot = _make_bot_stub()
    task = asyncio.create_task(asyncio.sleep(30))
    turn_id, _ = bot._register_active_turn(chat_id=100, user_id=42, conversation_key=100, task=task, session_id=active_session)
    for session in (active_session, other_session):
        bot._fallback_steering_queue.enqueue(100, SteeringMessage(text=str(session), raw_text=str(session), chat_id=100, session_id=session, mode="queue"))
    query = SimpleNamespace(data=f"stop_turn:{turn_id}", from_user=SimpleNamespace(id=42),
                            message=SimpleNamespace(chat=SimpleNamespace(id=100)), answer=AsyncMock(),
                            edit_message_text=AsyncMock(), edit_message_reply_markup=AsyncMock())
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(id=100))
    await bot.handle_stop_turn_callback(update, SimpleNamespace())
    await asyncio.gather(task, return_exceptions=True)
    assert [item.session_id for item in bot._drain_steering_messages(100)] == [other_session]
