from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import InlineKeyboardMarkup

from bot.telegram_bot import ChatGPTTelegramBot
from bot.utils import BusyStatusMessage, is_busy_status_send_suppressed


def _make_bot_stub() -> ChatGPTTelegramBot:
    bot = ChatGPTTelegramBot.__new__(ChatGPTTelegramBot)
    bot.config = {
        "bot_language": "ru",
        "enable_quoting": False,
    }
    bot.openai = SimpleNamespace(plugin_manager=None)
    bot._get_user_language_async = AsyncMock(return_value="ru")
    return bot


async def _wait_until(predicate, *, timeout: float = 1.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_busy_status_reposition_deletes_old_and_resends_with_stop_button():
    sent_messages: list[_FakeStatusMsg] = []
    sent_kwargs: list[dict] = []

    class _FakeStatusMsg:
        def __init__(self, msg_id: int):
            self.message_id = msg_id
            self.deleted = False
            self.cleared_markup = False

        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            self.deleted = True

        async def edit_reply_markup(self, *, reply_markup=None):
            if reply_markup is None:
                self.cleared_markup = True

    class _FakeIncoming:
        message_id = 10
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            sent_kwargs.append(kwargs)
            msg = _FakeStatusMsg(100 + len(sent_messages))
            sent_messages.append(msg)
            return msg

    update = SimpleNamespace(
        effective_message=_FakeIncoming(),
        effective_chat=SimpleNamespace(id=500, type="private"),
    )
    status = BusyStatusMessage(
        update=update,
        context=SimpleNamespace(),
        description="Готовлю ответ...",
        config={"bot_language": "ru", "enable_quoting": False},
        interval=30.0,
        repost_debounce=0.02,
        stop_callback_data="stop_turn:turn1",
    )

    await status.start()
    try:
        await _wait_until(lambda: len(sent_messages) == 1)
        first_msg = sent_messages[0]
        assert not first_msg.deleted

        status.request_reposition()
        await _wait_until(lambda: len(sent_messages) == 2)

        assert first_msg.deleted is True
        second_msg = sent_messages[1]
        assert status.message is second_msg
        assert not second_msg.deleted
        markup = sent_kwargs[1]["reply_markup"]
        assert isinstance(markup, InlineKeyboardMarkup)
        assert markup.inline_keyboard[0][0].callback_data == "stop_turn:turn1"
    finally:
        await status.stop()

    assert sent_messages[1].deleted is True
    assert status.message is None


@pytest.mark.asyncio
async def test_busy_status_reposition_coalesces_burst_of_messages():
    sent_count = 0
    deleted_count = 0

    class _FakeStatusMsg:
        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            nonlocal deleted_count
            deleted_count += 1

        async def edit_reply_markup(self, **kwargs):
            pass

    class _FakeIncoming:
        message_id = 1
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            nonlocal sent_count
            sent_count += 1
            return _FakeStatusMsg()

    update = SimpleNamespace(
        effective_message=_FakeIncoming(),
        effective_chat=SimpleNamespace(id=501, type="private"),
    )
    status = BusyStatusMessage(
        update=update,
        context=SimpleNamespace(),
        description="Working",
        interval=30.0,
        repost_debounce=0.06,
        stop_callback_data="stop_turn:burst",
    )

    await status.start()
    try:
        await _wait_until(lambda: sent_count == 1)
        for _ in range(4):
            status.request_reposition()
            await asyncio.sleep(0.015)

        await _wait_until(lambda: sent_count == 2)
        await asyncio.sleep(0.08)
        assert sent_count == 2
        assert deleted_count == 1
    finally:
        await status.stop()


@pytest.mark.asyncio
async def test_busy_status_reposition_clears_button_if_delete_fails():
    cleared_markups: list[object] = []
    sent_count = 0

    class _UndeletableMsg:
        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            raise RuntimeError("delete forbidden")

        async def edit_reply_markup(self, *, reply_markup=None):
            cleared_markups.append(reply_markup)

    class _FakeIncoming:
        message_id = 2
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            nonlocal sent_count
            sent_count += 1
            return _UndeletableMsg()

    status = BusyStatusMessage(
        update=SimpleNamespace(
            effective_message=_FakeIncoming(),
            effective_chat=SimpleNamespace(id=502, type="private"),
        ),
        context=SimpleNamespace(),
        description="Working",
        interval=30.0,
        repost_debounce=0.01,
        stop_callback_data="stop_turn:del_fail",
    )

    await status.start()
    try:
        await _wait_until(lambda: sent_count == 1)
        status.request_reposition()
        await _wait_until(lambda: sent_count == 2)
        assert cleared_markups == [None]
    finally:
        await status.stop()


@pytest.mark.asyncio
async def test_busy_status_stop_cancels_pending_reposition():
    sent_count = 0

    class _FakeStatusMsg:
        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            pass

        async def edit_reply_markup(self, **kwargs):
            pass

    class _FakeIncoming:
        message_id = 3
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            nonlocal sent_count
            sent_count += 1
            return _FakeStatusMsg()

    status = BusyStatusMessage(
        update=SimpleNamespace(
            effective_message=_FakeIncoming(),
            effective_chat=SimpleNamespace(id=503, type="private"),
        ),
        context=SimpleNamespace(),
        description="Working",
        interval=30.0,
        repost_debounce=0.2,
    )

    await status.start()
    await _wait_until(lambda: sent_count == 1)
    status.request_reposition()
    await status.stop()
    await asyncio.sleep(0.05)
    assert sent_count == 1


@pytest.mark.asyncio
async def test_outgoing_bot_post_hook_repositions_only_on_other_messages_in_same_chat_and_thread():
    bot = _make_bot_stub()

    class _FakeTgBot:
        def __init__(self):
            self.calls: list[tuple[str, dict]] = []

        async def _post(self, endpoint: str, data=None, *args, **kwargs):
            self.calls.append((endpoint, dict(data or {})))
            return {"message_id": len(self.calls)}

    tg_bot = _FakeTgBot()
    bot._install_busy_status_outgoing_hook(tg_bot)

    sent_ids: list[int] = []
    deleted_ids: list[int] = []
    suppressed_flags: list[bool] = []

    class _FakeStatusMsg:
        def __init__(self, msg_id: int):
            self.message_id = msg_id

        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            deleted_ids.append(self.message_id)

        async def edit_reply_markup(self, **kwargs):
            pass

    class _FakeIncoming:
        message_id = 10
        message_thread_id = 77
        is_topic_message = True

        async def reply_text(self, **kwargs):
            suppressed_flags.append(is_busy_status_send_suppressed())
            # Simulate PTB routing reply_text through bot._post("sendMessage", ...)
            res = await tg_bot._post(
                "sendMessage",
                {"chat_id": 900, "message_thread_id": kwargs.get("message_thread_id"), "text": kwargs["text"]},
            )
            sent_ids.append(res["message_id"])
            return _FakeStatusMsg(res["message_id"])

    incoming = _FakeIncoming()
    update = SimpleNamespace(
        message=incoming,
        effective_message=incoming,
        effective_chat=SimpleNamespace(id=900, type="supergroup"),
    )
    status = bot._build_busy_status(update, SimpleNamespace(), chat_id=900, user_id=42, stop_callback_data="stop_turn:t1")
    status.interval = 30.0
    status.repost_debounce = 0.02

    await status.start()
    try:
        await _wait_until(lambda: len(sent_ids) == 1)
        assert suppressed_flags == [True]

        # Non-message endpoint -> must NOT trigger reposition
        await tg_bot._post("sendChatAction", {"chat_id": 900, "message_thread_id": 77, "action": "typing"})
        # Different chat -> must NOT trigger reposition
        await tg_bot._post("sendMessage", {"chat_id": 999, "message_thread_id": 77, "text": "other chat"})
        # Different thread -> must NOT trigger reposition
        await tg_bot._post("sendMessage", {"chat_id": 900, "message_thread_id": 88, "text": "other thread"})
        await asyncio.sleep(0.06)
        assert len(sent_ids) == 1
        assert deleted_ids == []

        # Intermediate bot message in the same chat + thread -> MUST delete old and resend
        await tg_bot._post("sendMessage", {"chat_id": 900, "message_thread_id": 77, "text": "intermediate"})
        await _wait_until(lambda: len(sent_ids) == 2)
        assert deleted_ids == [sent_ids[0]]

        # Intermediate document in the same chat + thread -> MUST delete previous and resend again
        await tg_bot._post("sendDocument", {"chat_id": 900, "message_thread_id": 77})
        await _wait_until(lambda: len(sent_ids) == 3)
        assert deleted_ids == [sent_ids[0], sent_ids[1]]
    finally:
        await status.stop()

    assert (900, 77) not in getattr(bot, "_active_busy_statuses", {})


@pytest.mark.asyncio
async def test_incoming_user_message_triggers_busy_status_reposition():
    bot = _make_bot_stub()
    sent_count = 0
    deleted_count = 0

    class _FakeStatusMsg:
        async def edit_text(self, **kwargs):
            pass

        async def delete(self):
            nonlocal deleted_count
            deleted_count += 1

        async def edit_reply_markup(self, **kwargs):
            pass

    class _FakeIncoming:
        message_id = 1
        message_thread_id = None
        is_topic_message = False

        async def reply_text(self, **kwargs):
            nonlocal sent_count
            sent_count += 1
            return _FakeStatusMsg()

    initial_update = SimpleNamespace(
        effective_message=_FakeIncoming(),
        effective_chat=SimpleNamespace(id=700, type="private"),
    )
    status = bot._build_busy_status(initial_update, SimpleNamespace(), chat_id=700, user_id=1, stop_callback_data="stop_turn:u1")
    status.interval = 30.0
    status.repost_debounce = 0.02

    await status.start()
    try:
        await _wait_until(lambda: sent_count == 1)

        # Callback query (e.g. pressing a button) must NOT reposition
        cb_update = SimpleNamespace(
            message=None,
            effective_message=None,
            effective_chat=SimpleNamespace(id=700, type="private"),
            callback_query=SimpleNamespace(id="cb1"),
        )
        await bot.prepare_user_language(cb_update, SimpleNamespace())
        await asyncio.sleep(0.05)
        assert sent_count == 1

        # New user message in the same chat MUST reposition
        user_msg = SimpleNamespace(message_id=2, message_thread_id=None, is_topic_message=False)
        msg_update = SimpleNamespace(
            message=user_msg,
            effective_message=user_msg,
            effective_chat=SimpleNamespace(id=700, type="private"),
        )
        await bot.prepare_user_language(msg_update, SimpleNamespace())
        await _wait_until(lambda: sent_count == 2)
        assert deleted_count == 1
    finally:
        await status.stop()
