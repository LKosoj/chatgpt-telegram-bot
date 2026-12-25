import asyncio
import json
import logging
import random
import time

import pytest

from bot.plugins.agent_tools.subagent_registry import SubagentRegistry
from bot.plugins.agent_tools.subagent_store import SubagentStore
from bot.plugins.db_handle import DbHandle

DAY = 86400


@pytest.fixture()
def registry(agent_db):
    reg = SubagentRegistry()
    reg.store = SubagentStore(DbHandle(agent_db))
    return reg


def _rows(db, table="agent_subagent_runs"):
    with db.get_connection() as conn:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]


def _create(reg, scope="sc", **kwargs):
    return reg.create_run(subagent_id="w", role="worker", task="t", scope=scope, **kwargs)


@pytest.mark.asyncio
async def test_finished_run_is_stored_with_all_data(agent_db, registry):
    run = _create(registry, chat_id=1, user_id=2, session_id="s", group_id="g", position=3,
                  status="queued", settings={"temperature": 0.1}, background=True)
    registry.mark_running(run.run_id)
    registry.save_transcript(run.run_id, [{"role": "user", "content": "привет"}], {"b", "a"})
    registry.mark_finished(
        run.run_id, status="completed", result="ok", published=[{"path": "p"}],
        partial_artifacts=["x"], rounds_used=4, executed_checks=[{"tool": "t", "success": True}],
    )
    await registry.store.flush()

    (row,) = _rows(agent_db)
    assert (row["status"], row["result"], row["group_id"], row["position"]) == ("completed", "ok", "g", 3)
    assert (row["chat_id"], row["user_id"], row["session_id"], row["rounds_used"]) == (1, 2, "s", 4)
    assert row["unacknowledged"] == 1
    assert json.loads(row["published"]) == [{"path": "p"}]
    assert json.loads(row["partial_artifacts"]) == ["x"]
    assert json.loads(row["executed_checks"]) == [{"tool": "t", "success": True}]
    assert json.loads(row["settings"]) == {"temperature": 0.1}
    assert json.loads(row["transcript"]) == {
        "messages": [{"role": "user", "content": "привет"}], "observed_paths": ["a", "b"],
    }


@pytest.mark.asyncio
async def test_write_error_is_logged_and_next_writes_pass(agent_db, registry, caplog):
    registry.store.write("INSERT INTO no_such_table VALUES (?)", (1,))
    run = _create(registry)
    with caplog.at_level(logging.ERROR):
        await registry.store.flush()
    assert "no such table" in caplog.text
    assert [row["run_id"] for row in _rows(agent_db)] == [run.run_id]


@pytest.mark.asyncio
async def test_unserializable_transcript_does_not_break_run(agent_db, registry, caplog):
    run = _create(registry)
    registry.save_transcript(run.run_id, [{"content": object()}], [])
    registry.mark_finished(run.run_id, status="completed", result="ok")
    await registry.store.flush()
    assert "not JSON serializable" in caplog.text
    (row,) = _rows(agent_db)
    assert (row["status"], row["transcript"]) == ("completed", None)


@pytest.mark.asyncio
async def test_cancelled_caller_does_not_lose_queued_writes(agent_db, registry):
    started = asyncio.Event()
    release = asyncio.Event()
    run_sync = registry.store.db_handle.run_sync

    async def slow_run_sync(func, *args):
        started.set()
        await release.wait()
        await run_sync(func, *args)

    registry.store.db_handle.run_sync = slow_run_sync

    async def caller():
        run = _create(registry)
        registry.mark_finished(run.run_id, status="completed", result="ok")
        await registry.store.flush()

    task = asyncio.create_task(caller())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    release.set()
    await registry.store.flush()
    (row,) = _rows(agent_db)
    assert (row["status"], row["result"]) == ("completed", "ok")


@pytest.mark.asyncio
async def test_cancelled_writer_repeats_the_operation(agent_db, registry):
    run = _create(registry)
    await asyncio.sleep(0)
    registry.store._task.cancel()
    await registry.store.flush()
    assert [row["run_id"] for row in _rows(agent_db)] == [run.run_id]


@pytest.mark.asyncio
async def test_group_of_fifty_keeps_write_order(agent_db, registry):
    run_sync = registry.store.db_handle.run_sync
    written = []

    async def jittery_run_sync(func, op):
        await asyncio.sleep(random.random() / 1000)
        await run_sync(func, op)
        written.append((op.sql, op.params))

    registry.store.db_handle.run_sync = jittery_run_sync
    queued = []
    write = registry.store.write

    def recording_write(sql, params):
        queued.append((sql, params))
        write(sql, params)

    registry.store.write = recording_write

    runs = [_create(registry, group_id="g", position=i, status="queued", background=True) for i in range(50)]

    async def work(i, run):
        await asyncio.sleep(random.random() / 100)
        registry.mark_running(run.run_id)
        registry.save_transcript(run.run_id, [{"step": 1}], [])
        await asyncio.sleep(random.random() / 100)
        registry.save_transcript(run.run_id, [{"step": 2}], [])
        registry.mark_finished(run.run_id, status="completed", result=f"r{i}")
        registry.acknowledge_run(run.run_id, scope="sc")

    await asyncio.gather(*(work(i, run) for i, run in enumerate(runs)))
    await registry.store.flush()

    assert len(queued) == 50 * 6
    assert written == queued
    rows = _rows(agent_db)
    assert [row["position"] for row in rows] == list(range(50))
    for i, row in enumerate(rows):
        assert (row["status"], row["result"], row["unacknowledged"]) == ("completed", f"r{i}", 0)
        assert json.loads(row["transcript"])["messages"] == [{"step": 2}]


@pytest.mark.asyncio
async def test_recover_marks_unfinished_and_purges_old(agent_db, registry):
    queued = _create(registry, status="queued")
    running = _create(registry)
    waiting = _create(registry)
    waiting.status = "waiting_input"
    registry.store.save_run(waiting)
    done = _create(registry)
    registry.mark_finished(done.run_id, status="completed", result="ok")
    ages = {"read3": (3, False), "unread3": (3, True), "unread8": (8, True)}
    for run_id, (days, unread) in ages.items():
        record = _create(registry, run_id=run_id, background=unread)
        registry.mark_finished(run_id, status="completed")
        record.finished_at = time.time() - days * DAY
        registry.store.save_run(record)
    registry.store.save_group({
        "group_id": "g", "scope": "sc", "status": "running", "created_at": 1.0, "updated_at": 1.0,
    })
    await registry.store.flush()

    restored = SubagentStore(DbHandle(agent_db)).recover(time.time())

    interrupted = {queued.run_id, running.run_id, waiting.run_id}
    assert {row["run_id"] for row in restored} == interrupted | {"unread3"}
    rows = {row["run_id"]: row for row in _rows(agent_db)}
    assert set(rows) == interrupted | {done.run_id, "unread3"}
    for run_id in interrupted:
        assert (rows[run_id]["status"], rows[run_id]["unacknowledged"]) == ("interrupted", 1)
        assert rows[run_id]["error"] == "Interrupted by bot restart"
    assert rows[done.run_id]["status"] == "completed"
    assert [g["status"] for g in _rows(agent_db, "agent_subagent_groups")] == ["interrupted"]


@pytest.mark.asyncio
async def test_delete_scope_and_group_access_are_scoped(agent_db, registry):
    for scope in ("a", "b"):
        _create(registry, scope=scope)
        registry.store.save_group({
            "group_id": f"g_{scope}", "scope": scope, "status": "running",
            "total": 1, "created_at": 1.0, "updated_at": 1.0,
        })

    group = await registry.store.fetch_group("g_a", "a")
    assert (group["total"], group["stop_on_error"], group["tokens_used"]) == (1, "critical", 0)
    assert await registry.store.fetch_group("g_a", "b") is None

    registry.cancel_scope("a", clear=True)
    await registry.store.flush()
    assert [row["scope"] for row in _rows(agent_db)] == ["b"]
    assert [row["scope"] for row in _rows(agent_db, "agent_subagent_groups")] == ["b"]


def test_flush_blocking_writes_without_event_loop(agent_db, registry):
    run = _create(registry)
    assert _rows(agent_db) == []
    registry.store.flush_blocking()
    assert [row["run_id"] for row in _rows(agent_db)] == [run.run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [0, 0.05])
async def test_flush_blocking_beside_live_writer_keeps_order(agent_db, registry, delay):
    first, second = _create(registry), _create(registry)
    await asyncio.sleep(0)  # писатель взял первую операцию
    time.sleep(delay)  # noqa: ASYNC251  она либо ещё не начата, либо уже выполнена в потоке БД
    registry.mark_finished(first.run_id, status="completed")
    registry.store.flush_blocking()
    registry.mark_finished(second.run_id, status="completed")
    await registry.store.flush()
    await asyncio.wait({registry.store._task})
    assert [row["status"] for row in _rows(agent_db)] == ["completed", "completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("by_id", [False, True])
async def test_reset_during_load_does_not_bring_runs_back(agent_db, registry, by_id):
    run = _create(registry, background=True)
    registry.mark_finished(run.run_id, status="completed")
    await registry.store.flush()
    registry._runs.clear()
    registry._scope_index.clear()

    loading = asyncio.create_task(
        registry.load_run(run.run_id, scope="sc") if by_id else registry.load_scope("sc")
    )
    await asyncio.sleep(0)
    registry.cancel_scope("sc", clear=True)
    await loading
    await registry.store.flush()

    assert registry.list_runs("sc") == []
    assert _rows(agent_db) == []


@pytest.mark.asyncio
async def test_wait_does_not_read_run_stopped_by_shutdown(agent_db, registry):
    run = _create(registry)
    waiter = asyncio.create_task(registry.wait_for_run(run.run_id, scope="sc"))
    await asyncio.sleep(0.01)
    await registry.cancel_all_async()
    assert (await waiter)["run"]["status"] == "interrupted"
    await registry.store.flush()
    assert _rows(agent_db)[0]["unacknowledged"] == 1

    # После перезапуска wait читает результат как обычно
    restarted = SubagentRegistry()
    restarted.store = SubagentStore(DbHandle(agent_db))
    await restarted.load_run(run.run_id, scope="sc")
    await restarted.wait_for_run(run.run_id, scope="sc")
    await restarted.store.flush()
    assert _rows(agent_db)[0]["unacknowledged"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
async def test_finished_run_keeps_transcript_only_without_store(agent_db, registry, stored):
    if not stored:
        registry.store = None
    run = _create(registry)
    registry.save_transcript(run.run_id, [{"role": "user"}], ["a"])
    registry.mark_finished(run.run_id, status="completed")
    if not stored:
        assert (run.transcript, run.observed_paths) == ([{"role": "user"}], ["a"])
        return
    assert (run.transcript, run.observed_paths) == (None, [])
    assert await registry.store.fetch_transcript(run.run_id, "sc") == {
        "messages": [{"role": "user"}], "observed_paths": ["a"],
    }
    assert await registry.store.fetch_transcript(run.run_id, "other") is None


@pytest.mark.asyncio
async def test_fetch_group_runs_and_stopped_reason(agent_db, registry):
    for position in (2, 0, 1):
        _create(registry, group_id="g", position=position)
    _create(registry, group_id="other")
    registry.store.save_group({
        "group_id": "g", "scope": "sc", "status": "cancelled", "stopped_reason": "budget",
        "created_at": 1.0, "updated_at": 1.0,
    })

    assert [r["position"] for r in await registry.store.fetch_group_runs("g", "sc")] == [0, 1, 2]
    assert await registry.store.fetch_group_runs("g", "foreign") == []
    assert (await registry.store.fetch_group("g", "sc"))["stopped_reason"] == "budget"
