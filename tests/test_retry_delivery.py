import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot.telegram_bot import ChatGPTTelegramBot, _BoundedLRU


def make_update(user=1, chat=2):
    query = SimpleNamespace(data='retry_delivery:token', answer=AsyncMock(), edit_message_text=AsyncMock(),
                            message=SimpleNamespace(reply_text=AsyncMock()))
    return SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=user),
                           effective_chat=SimpleNamespace(id=chat))


def make_bot():
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {'bot_language': 'en'}
    bot._retry_deliveries = _BoundedLRU(128)
    bot._retry_deliveries['token'] = {'user_id': 1, 'chat_id': 2, 'parts': ['answer'], 'thread_id': None, 'busy': False}
    return bot


@pytest.mark.asyncio
async def test_retry_rejects_other_user_and_retries_after_failure():
    bot = make_bot()
    other = make_update(user=3)
    await bot.retry_delivery(other, None)
    other.callback_query.message.reply_text.assert_not_awaited()
    update = make_update()
    update.callback_query.message.reply_text.side_effect = [RuntimeError(), None, None]
    await bot.retry_delivery(update, None)
    assert 'token' in bot._retry_deliveries
    await bot.retry_delivery(update, None)
    assert 'token' not in bot._retry_deliveries
    await bot.retry_delivery(update, None)
    assert update.callback_query.answer.await_count == 3


@pytest.mark.asyncio
async def test_retry_simultaneous_click_sends_only_once():
    bot = make_bot()
    started, release = asyncio.Event(), asyncio.Event()
    update = make_update()
    async def send(*args, **kwargs):
        started.set()
        await release.wait()
    update.callback_query.message.reply_text.side_effect = send
    first = asyncio.create_task(bot.retry_delivery(update, None))
    await started.wait()
    await bot.retry_delivery(make_update(), None)
    release.set()
    await first
    update.callback_query.message.reply_text.assert_awaited_once()

@pytest.mark.asyncio
@pytest.mark.parametrize('restart_code', [0, 1])
async def test_restart_checks_system_command_and_preserves_module_launch(monkeypatch, restart_code):
    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {'bot_language': 'en'}
    user = SimpleNamespace(id=1, name='admin')
    message = SimpleNamespace(from_user=user, reply_text=AsyncMock(), is_topic_message=False, message_thread_id=None)
    update = SimpleNamespace(message=message, effective_message=message)
    check = SimpleNamespace(communicate=AsyncMock(return_value=(b'active', b'')))
    restart = SimpleNamespace(wait=AsyncMock(return_value=restart_code))
    monkeypatch.setattr('bot.telegram_bot.is_admin', lambda *_: True)
    monkeypatch.setattr('bot.telegram_bot.asyncio.create_subprocess_exec', AsyncMock(side_effect=[check, restart]))
    monkeypatch.setattr('bot.telegram_bot.asyncio.sleep', AsyncMock())
    execute = MagicMock()
    monkeypatch.setattr('bot.telegram_bot.os.execl', execute)
    if restart_code == 0:
        with pytest.raises(SystemExit):
            await bot.restart(update, None)
        execute.assert_not_called()
    else:
        await bot.restart(update, None)
        assert execute.call_args.args[2:4] == ('-m', 'bot')

@pytest.mark.asyncio
async def test_budget_uses_supplied_user_snapshot_but_reads_guest_cost():
    from bot.utils import get_remaining_budget_for_user_async
    user = SimpleNamespace(get_current_cost_async=AsyncMock(return_value={'cost_month': 9}))
    guest = SimpleNamespace(get_current_cost_async=AsyncMock(return_value={'cost_month': 3}))
    config = {'allowed_user_ids': '1', 'admin_user_ids': '-', 'user_budgets': '10', 'budget_period': 'monthly', 'guest_budget': 8}
    usage = {1: user, 2: user, 'guests': guest}
    assert await get_remaining_budget_for_user_async(config, usage, 1, current_cost={'cost_month': 4}) == 6
    user.get_current_cost_async.assert_not_awaited()
    assert await get_remaining_budget_for_user_async(config, usage, 2, current_cost={'cost_month': 4}) == 5
    guest.get_current_cost_async.assert_awaited_once()

@pytest.mark.asyncio
async def test_retry_resumes_after_partial_delivery_without_losing_markdown():
    bot = make_bot()
    text = '*' + 'a' * 2500 + '*'
    bot._retry_deliveries['token']['parts'] = [text]
    update = make_update()
    update.callback_query.message.reply_text.side_effect = [None, RuntimeError(), None, None]
    await bot.retry_delivery(update, None)
    assert bot._retry_deliveries['token']['parts'] == [text[2000:]]
    await bot.retry_delivery(update, None)
    calls = update.callback_query.message.reply_text.await_args_list
    assert calls[0].args[0] + calls[-1].args[0] == text

@pytest.mark.asyncio
@pytest.mark.parametrize('missing', [False, True])
async def test_retry_updates_existing_draft_or_sends_when_deleted(missing):
    from telegram.error import BadRequest
    bot = make_bot()
    bot._retry_deliveries['token']['parts'] = [('**важно**', 77)]
    update = make_update()
    context = SimpleNamespace(bot=SimpleNamespace(edit_message_text=AsyncMock(
        side_effect=BadRequest('Message to edit not found') if missing else None)))
    await bot.retry_delivery(update, context)
    if missing:
        assert context.bot.edit_message_text.await_count == 2
        update.callback_query.message.reply_text.assert_awaited_once_with('**важно**', message_thread_id=None)
    else:
        context.bot.edit_message_text.assert_awaited_once()
        kwargs = context.bot.edit_message_text.await_args.kwargs
        assert kwargs['chat_id'] == 2 and kwargs['message_id'] == 77
        assert kwargs['text'] == 'важно'
        assert any(entity.type == 'bold' for entity in kwargs['entities'])
        update.callback_query.message.reply_text.assert_not_awaited()
    assert 'token' not in bot._retry_deliveries

@pytest.mark.asyncio
async def test_retry_preserves_draft_after_other_edit_error():
    bot = make_bot()
    bot._retry_deliveries['token']['parts'] = [('complete answer', 77)]
    update = make_update()
    context = SimpleNamespace(bot=SimpleNamespace(edit_message_text=AsyncMock(side_effect=RuntimeError('network'))))
    await bot.retry_delivery(update, context)
    assert bot._retry_deliveries['token']['parts'] == [('complete answer', 77)]
    assert not bot._retry_deliveries['token']['busy']

@pytest.mark.asyncio
async def test_retry_treats_unchanged_draft_as_delivered():
    from telegram.error import BadRequest
    bot = make_bot()
    bot._retry_deliveries['token']['parts'] = [('**важно**', 77)]
    update = make_update()
    context = SimpleNamespace(bot=SimpleNamespace(edit_message_text=AsyncMock(
        side_effect=BadRequest('Message is not modified'))))
    await bot.retry_delivery(update, context)
    update.callback_query.message.reply_text.assert_not_awaited()
    assert 'token' not in bot._retry_deliveries
