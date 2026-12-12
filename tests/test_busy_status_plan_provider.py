import threading
from types import SimpleNamespace

import pytest

from bot.utils import BusyStatusMessage


@pytest.mark.asyncio
async def test_busy_status_reads_plan_provider_off_event_loop_thread():
    seen_threads = []

    def provider():
        seen_threads.append(threading.get_ident())
        return [{"id": "1", "content": "Найти рецепт", "status": "in_progress"}]

    status = BusyStatusMessage(
        update=SimpleNamespace(),
        context=SimpleNamespace(),
        description="Loading",
        plan_provider=provider,
    )

    text = await status._text()

    assert "Найти рецепт" in text
    assert seen_threads and threading.get_ident() not in seen_threads

async def test_busy_status_shows_and_updates_pending_count():
    from unittest.mock import AsyncMock
    count = [1]
    status = BusyStatusMessage(
        SimpleNamespace(effective_message=None), SimpleNamespace(), 'Working',
        config={'bot_language': 'ru'}, queue_provider=lambda: count[0],
    )
    status.message = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    await status._edit()
    assert 'В очереди: 1' in status.message.edit_text.await_args.kwargs['text']
    count[0] = 2
    await status._edit()
    assert 'В очереди: 2' in status.message.edit_text.await_args.kwargs['text']
    count[0] = 0
    await status._edit()
    assert 'В очереди:' not in status.message.edit_text.await_args.kwargs['text']
    message = status.message
    await status.stop()
    message.delete.assert_awaited_once()

async def test_busy_status_shows_tool_action_when_plan_has_no_active_step():
    status = BusyStatusMessage(
        SimpleNamespace(effective_message=None), SimpleNamespace(), 'Preparing',
        config={'bot_language': 'ru'}, tool_active_provider=lambda: True,
    )
    assert 'Выполняю действие' in await status._text()
    status.plan_provider = lambda: [{'id': '1', 'status': 'in_progress', 'content': 'Сверяю данные'}]
    text = await status._text()
    assert 'Сверяю данные' in text
    assert 'Выполняю действие' not in text
