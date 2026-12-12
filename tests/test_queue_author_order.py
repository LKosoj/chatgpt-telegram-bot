import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.telegram.message_buffer import MessageBufferMixin


@pytest.mark.asyncio
async def test_buffer_keeps_author_order_sessions_and_continues_after_error(monkeypatch):
    bot = MessageBufferMixin()
    bot.buffer_lock = asyncio.Lock()
    bot.buffer_timeout = 5
    bot.openai = SimpleNamespace()
    bot._wait_until_conversation_idle = AsyncMock()
    bot._release_buffered_session = lambda message: None
    calls = []

    async def process(text, update, context, **kwargs):
        calls.append((text, update.message.from_user.id, context, kwargs['session_id']))
        if text == 'b':
            raise ValueError('failed')

    bot.process_message = process
    monkeypatch.setattr(asyncio, 'sleep', AsyncMock())
    def message(text, user, session, timestamp):
        update = SimpleNamespace(message=SimpleNamespace(from_user=SimpleNamespace(id=user)))
        return {'text': text, 'update': update, 'context': text, 'session_id': session, 'message_timestamp': timestamp}
    bot.message_buffer = {1: {'messages': [message('a1', 1, 's1', 1), message('b', 2, 's2', 2), message('a2', 1, 's1', 3), message('a3', 1, 's1', 4)], 'processing': False, 'timer': None}}
    await bot.process_buffer(1)
    assert calls == [('a1', 1, 'a1', 's1'), ('b', 2, 'b', 's2'), ('a2 a3', 1, 'a2', 's1')]

@pytest.mark.asyncio
@pytest.mark.parametrize('reply_first', [True, False])
async def test_buffer_keeps_replies_separate_from_plain_messages(reply_first, monkeypatch):
    bot = MessageBufferMixin()
    bot.buffer_lock = asyncio.Lock()
    bot.buffer_timeout = 5
    bot.openai = SimpleNamespace()
    bot._wait_until_conversation_idle = AsyncMock()
    bot._release_buffered_session = lambda message: None
    bot.process_message = AsyncMock()
    monkeypatch.setattr(asyncio, 'sleep', AsyncMock())
    def message(text, reply, timestamp):
        update = SimpleNamespace(message=SimpleNamespace(from_user=SimpleNamespace(id=1), reply_to_message=reply))
        return {'text': text, 'update': update, 'context': None, 'session_id': 's', 'message_timestamp': timestamp}
    reply = message('reply', SimpleNamespace(message_id=7), 1 if reply_first else 2)
    plain = message('plain', None, 2 if reply_first else 1)
    bot.message_buffer = {1: {'messages': [reply, plain] if reply_first else [plain, reply], 'processing': False, 'timer': None}}
    await bot.process_buffer(1)
    assert [call.args[0] for call in bot.process_message.await_args_list] == (['reply', 'plain'] if reply_first else ['plain', 'reply'])
