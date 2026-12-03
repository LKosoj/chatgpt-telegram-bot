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
