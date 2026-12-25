import asyncio
import json

import pytest

from bot.plugins.agent_tools.subagent_registry import (
    DEFAULT_FINISHED_TTL_SECONDS,
    DEFAULT_MAX_INBOX_SIZE,
    DEFAULT_MAX_MESSAGE_CHARS,
    DEFAULT_MAX_RECENT_STEPS,
    DEFAULT_MAX_RUNS_PER_SCOPE,
    DEFAULT_MAX_STEP_NOTE_CHARS,
    DEFAULT_MAX_SUMMARY_CHARS,
    SUBAGENT_ACTIVE_STATUSES,
    SUBAGENT_ALL_STATUSES,
    SUBAGENT_TERMINAL_STATUSES,
    SubagentRegistry,
    SubagentRunRecord,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def test_constants_and_record_properties():
    assert SUBAGENT_ACTIVE_STATUSES == frozenset({"queued", "running", "waiting_input"})
    assert SUBAGENT_TERMINAL_STATUSES == frozenset({"completed", "error", "timeout", "cancelled", "interrupted"})
    assert SUBAGENT_ALL_STATUSES == SUBAGENT_ACTIVE_STATUSES | SUBAGENT_TERMINAL_STATUSES
    assert DEFAULT_FINISHED_TTL_SECONDS == 1800.0
    assert DEFAULT_MAX_RUNS_PER_SCOPE == 50
    assert DEFAULT_MAX_RECENT_STEPS == 20
    assert DEFAULT_MAX_INBOX_SIZE == 20
    assert DEFAULT_MAX_STEP_NOTE_CHARS == 300
    assert DEFAULT_MAX_MESSAGE_CHARS == 4000
    assert DEFAULT_MAX_SUMMARY_CHARS == 1500

    rec = SubagentRunRecord(run_id="r1", subagent_id="s1", role="researcher", task="t", scope="sc1")
    assert rec.is_active is True
    assert rec.is_finished is False

    rec.status = "waiting_input"
    assert rec.is_active is True
    assert rec.is_finished is False

    for status in SUBAGENT_TERMINAL_STATUSES:
        rec.status = status
        assert rec.is_active is False
        assert rec.is_finished is True


def test_create_get_list_and_scope_isolation():
    wall = FakeClock(1000.0)
    mono = FakeClock(50.0)
    reg = SubagentRegistry(clock=wall, monotonic_clock=mono)

    r1 = reg.create_run(
        subagent_id="sa1",
        role="Researcher",
        task="Inspect code",
        scope="scope_a",
        chat_id=10,
        user_id=20,
        session_id="sess1",
        model="gpt-5",
        background=True,
        max_rounds=12,
    )
    r2 = reg.create_run(
        subagent_id="sa2",
        role="Writer",
        task="Draft doc",
        scope="scope_b",
        run_id="custom_id",
    )

    assert r1.run_id.startswith("sub_")
    assert r1.created_at == 1000.0
    assert r1.started_at == 1000.0
    assert r1.updated_at == 1000.0
    assert r1.max_rounds == 12
    assert r1.background is True

    assert reg.get_run(r1.run_id) is r1
    assert reg.get_run(r1.run_id, scope="scope_a") is r1
    assert reg.get_run(r1.run_id, scope="scope_b") is None
    assert reg.get_run("custom_id", scope="scope_b") is r2
    assert reg.get_run("missing") is None

    with pytest.raises(ValueError):
        reg.create_run(subagent_id="sa3", role="Dup", task="Dup", scope="scope_b", run_id="custom_id")

    assert reg.active_count() == 2
    assert reg.active_count("scope_a") == 1
    assert reg.active_count("scope_b") == 1
    assert reg.active_count("unknown") == 0

    assert reg.list_runs("scope_a") == [r1]
    assert reg.list_runs("unknown") == []


def test_update_progress_and_recent_steps_limit():
    wall = FakeClock(1000.0)
    reg = SubagentRegistry(max_recent_steps=3, clock=wall)
    rec = reg.create_run(subagent_id="s1", role="Dev", task="Fix bug", scope="sc1", max_rounds=10)

    long_note = "x" * (DEFAULT_MAX_STEP_NOTE_CHARS + 50)
    for i in range(1, 6):
        wall.advance(1.0)
        reg.update_progress(
            rec.run_id,
            rounds_used=i,
            current_action=f"action_{i}",
            step_note=long_note if i == 5 else f"step_{i}",
            model="gpt-5-mini",
            published_count=i,
        )

    assert rec.rounds_used == 5
    assert rec.current_action == "action_5"
    assert rec.model == "gpt-5-mini"
    assert rec.published_count == 5
    assert len(rec.recent_steps) == 3
    assert [s["round"] for s in rec.recent_steps] == [3, 4, 5]
    assert len(rec.recent_steps[-1]["note"]) == DEFAULT_MAX_STEP_NOTE_CHARS
    assert rec.recent_steps[-1]["note"].endswith("...")

    # Finished record ignores progress updates
    reg.mark_finished(rec.run_id, status="completed", result="done")
    reg.update_progress(rec.run_id, rounds_used=99, step_note="ignored")
    assert rec.rounds_used == 5
    assert len(rec.recent_steps) == 3
    assert reg.update_progress("missing", rounds_used=1) is None


def test_mark_finished_idempotent_validation_and_acknowledge():
    wall = FakeClock(2000.0)
    mono = FakeClock(10.0)
    reg = SubagentRegistry(clock=wall, monotonic_clock=mono)

    bg = reg.create_run(subagent_id="s1", role="Bg", task="Work", scope="sc1", background=True)
    fg = reg.create_run(subagent_id="s2", role="Fg", task="Work", scope="sc1", background=False)

    with pytest.raises(ValueError):
        reg.mark_finished(bg.run_id, status="running")

    assert reg.mark_finished("missing", status="completed") is None

    wall.advance(5.0)
    mono.advance(2.5)
    reg.mark_finished(
        bg.run_id,
        status="completed",
        result="All good",
        published=[{"name": "report.md"}],
        partial_artifacts=["tmp.txt"],
        rounds_used=4,
    )
    assert bg.status == "completed"
    assert bg.result == "All good"
    assert bg.published == [{"name": "report.md"}]
    assert bg.published_count == 1
    assert bg.partial_artifacts == ["tmp.txt"]
    assert bg.rounds_used == 4
    assert bg.duration_ms == 2500
    assert bg.unacknowledged is True
    assert bg.finished_event.is_set()
    assert bg.input_or_finish_event.is_set()
    assert bg.answer_event.is_set()

    # Idempotent: second mark_finished does not overwrite
    reg.mark_finished(bg.run_id, status="error", error="boom")
    assert bg.status == "completed"
    assert bg.error is None

    # Foreground finished run is not marked unacknowledged
    reg.mark_finished(fg.run_id, status="completed", result="fg done", duration_ms=123)
    assert fg.unacknowledged is False
    assert fg.duration_ms == 123

    assert reg.unread_finished_count("sc1") == 1
    assert reg.list_runs("sc1", include_finished=False) == []
    assert len(reg.list_runs("sc1", status="completed")) == 2

    assert reg.acknowledge_run(bg.run_id, scope="wrong_scope") is False
    assert reg.acknowledge_run(bg.run_id, scope="sc1") is True
    assert reg.unread_finished_count("sc1") == 0


def test_inbox_enqueue_trim_and_drain():
    wall = FakeClock(3000.0)
    reg = SubagentRegistry(max_inbox_size=2, clock=wall)
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Do", scope="sc1")

    assert reg.enqueue_message("missing", "hi", scope="sc1")["success"] is False
    assert reg.enqueue_message(rec.run_id, "   ", scope="sc1")["success"] is False

    r1 = reg.enqueue_message(rec.run_id, "first", scope="sc1", sender="parent")
    r2 = reg.enqueue_message(rec.run_id, "second", scope="sc1", sender="user")
    r3 = reg.enqueue_message(rec.run_id, "third", scope="sc1")

    assert r1 == {"success": True, "run_id": rec.run_id, "delivered": "inbox", "status": "running", "inbox_size": 1}
    assert r2["inbox_size"] == 2
    assert r3["inbox_size"] == 2

    msgs = reg.drain_inbox(rec.run_id)
    assert [m["text"] for m in msgs] == ["second", "third"]
    assert msgs[0]["sender"] == "user"
    assert reg.drain_inbox(rec.run_id) == []
    assert reg.drain_inbox("missing") == []

    reg.mark_finished(rec.run_id, status="completed")
    finished_res = reg.enqueue_message(rec.run_id, "late", scope="sc1")
    assert finished_res["success"] is False


@pytest.mark.asyncio
async def test_ask_parent_answered():
    wall = FakeClock(4000.0)
    reg = SubagentRegistry(clock=wall)
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Ask", scope="sc1")

    ask_task = asyncio.create_task(
        reg.ask_parent(
            rec.run_id,
            "Which branch?",
            context="Found two branches",
            options=["main", "dev"],
            timeout_seconds=5.0,
        )
    )
    await asyncio.sleep(0)

    assert rec.status == "waiting_input"
    assert rec.pending_question is not None
    assert rec.pending_question["question"] == "Which branch?"
    assert rec.pending_question["options"] == ["main", "dev"]
    assert rec.input_or_finish_event.is_set()

    wall.advance(2.0)
    delivered = reg.enqueue_message(rec.run_id, "Use main", scope="sc1", sender="parent")
    assert delivered == {
        "success": True,
        "run_id": rec.run_id,
        "delivered": "answer",
        "status": "running",
    }
    assert rec.status == "running"
    assert rec.pending_question is None
    assert not rec.input_or_finish_event.is_set()

    result = await ask_task
    assert result["answered"] is True
    assert result["answer"] == "Use main"
    assert result["sender"] == "parent"
    assert result["ts"] == 4002.0
    assert result["question_id"].startswith("q_")
    assert rec._pending_answer is None


@pytest.mark.asyncio
async def test_ask_parent_timeout_and_cleanup():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Ask", scope="sc1")

    res = await reg.ask_parent(rec.run_id, "Hello?", timeout_seconds=0.02)
    assert res["answered"] is False
    assert res["timed_out"] is True
    assert res["question_id"].startswith("q_")
    assert res["timeout_seconds"] == 0.02
    assert rec.status == "running"
    assert rec.pending_question is None
    assert not rec.input_or_finish_event.is_set()


@pytest.mark.asyncio
async def test_ask_parent_cancelled_by_run_cancel_and_task_cancel():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Ask", scope="sc1")

    ask_task = asyncio.create_task(reg.ask_parent(rec.run_id, "Proceed?", timeout_seconds=5.0))
    await asyncio.sleep(0)
    assert rec.status == "waiting_input"

    reg.cancel_run(rec.run_id, scope="sc1", reason="Stop now")
    res = await ask_task
    assert res["answered"] is False
    assert res["cancelled"] is True
    assert res["status"] == "cancelled"
    assert "Stop now" in res["error"]

    # Calling ask_parent on finished or missing run
    assert (await reg.ask_parent(rec.run_id, "Again?"))["answered"] is False
    assert (await reg.ask_parent("missing", "Again?"))["answered"] is False

    # asyncio.CancelledError propagates and cleans up state
    rec2 = reg.create_run(subagent_id="s2", role="Worker", task="Ask2", scope="sc1")
    ask_task2 = asyncio.create_task(reg.ask_parent(rec2.run_id, "Wait?", timeout_seconds=5.0))
    await asyncio.sleep(0)
    ask_task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ask_task2
    assert rec2.status == "running"
    assert rec2.pending_question is None
    assert not rec2.input_or_finish_event.is_set()


@pytest.mark.asyncio
async def test_wait_for_run_finish_waiting_input_and_timeout():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="Bg", task="Long work", scope="sc1", background=True)

    # Not found
    missing = await reg.wait_for_run("nope", scope="sc1", timeout_seconds=0.1)
    assert missing["success"] is False

    # Timeout while running
    timed = await reg.wait_for_run(rec.run_id, scope="sc1", timeout_seconds=0.02)
    assert timed["success"] is True
    assert timed["finished"] is False
    assert timed["waiting_input"] is False
    assert timed["timed_out"] is True
    assert "result" not in timed["run"]
    assert "recent_steps" in timed["run"]

    # Wakes up on waiting_input
    async def trigger_question():
        await asyncio.sleep(0.01)
        return await reg.ask_parent(rec.run_id, "Need input", timeout_seconds=5.0)

    q_task = asyncio.create_task(trigger_question())
    waited_q = await reg.wait_for_run(rec.run_id, scope="sc1", timeout_seconds=1.0)
    assert waited_q["success"] is True
    assert waited_q["finished"] is False
    assert waited_q["waiting_input"] is True
    assert waited_q["timed_out"] is False
    assert waited_q["run"]["pending_question"]["question"] == "Need input"

    # Answer question, then finish
    reg.enqueue_message(rec.run_id, "Go ahead", scope="sc1")
    await q_task

    async def trigger_finish():
        await asyncio.sleep(0.01)
        reg.mark_finished(rec.run_id, status="completed", result="Final output")

    fin_task = asyncio.create_task(trigger_finish())
    waited_fin = await reg.wait_for_run(rec.run_id, scope="sc1", timeout_seconds=1.0)
    await fin_task

    assert waited_fin["success"] is True
    assert waited_fin["finished"] is True
    assert waited_fin["waiting_input"] is False
    assert waited_fin["timed_out"] is False
    assert waited_fin["run"]["result"] == "Final output"
    assert rec.unacknowledged is False


@pytest.mark.asyncio
async def test_attach_task_and_cancel_variants():
    reg = SubagentRegistry()

    # attach_task cancels immediately if run is already cancelled
    r_pre = reg.create_run(subagent_id="s0", role="R", task="T", scope="sc1")
    reg.cancel_run(r_pre.run_id, scope="sc1")
    dummy_task = asyncio.create_task(asyncio.sleep(10))
    reg.attach_task(r_pre.run_id, dummy_task)
    await asyncio.gather(dummy_task, return_exceptions=True)
    assert dummy_task.cancelled()

    assert reg.attach_task("missing", dummy_task) is None

    # cancel_run on already finished returns already_finished=True
    already = reg.cancel_run(r_pre.run_id, scope="sc1")
    assert already["success"] is True
    assert already["cancelled"] is False
    assert already["already_finished"] is True

    # cancel_scope_async cancels tasks and awaits them
    r1 = reg.create_run(subagent_id="s1", role="R1", task="T1", scope="sc_a")
    r2 = reg.create_run(subagent_id="s2", role="R2", task="T2", scope="sc_b")
    t1 = asyncio.create_task(asyncio.sleep(10))
    t2 = asyncio.create_task(asyncio.sleep(10))
    reg.attach_task(r1.run_id, t1)
    reg.attach_task(r2.run_id, t2)

    cancelled_a = await reg.cancel_scope_async("sc_a", reason="reset", clear=True)
    assert cancelled_a == 1
    assert t1.cancelled()
    assert reg.get_run(r1.run_id) is None
    assert r2.is_active

    cancelled_all = await reg.cancel_all_async(reason="shutdown", clear=True)
    assert cancelled_all == 1
    assert t2.cancelled()
    assert reg.active_count() == 0
    assert reg.get_run(r2.run_id) is None


def test_prune_expired_overflow_and_has_pending_summary():
    wall = FakeClock(5000.0)
    prune_calls = 0

    class SpyRegistry(SubagentRegistry):
        def prune_expired(self, *, now=None):
            nonlocal prune_calls
            prune_calls += 1
            return super().prune_expired(now=now)

    reg = SpyRegistry(finished_ttl_seconds=60.0, max_runs_per_scope=2, clock=wall)

    # Fast path: missing scope does not call prune_expired
    assert reg.has_pending_summary("missing") is False
    assert prune_calls == 0

    r1 = reg.create_run(subagent_id="s1", role="R1", task="T1", scope="sc1", background=True)
    r2 = reg.create_run(subagent_id="s2", role="R2", task="T2", scope="sc1", background=True)
    reg.mark_finished(r1.run_id, status="completed", result="r1 done")

    assert reg.has_pending_summary("sc1") is True
    assert prune_calls > 0

    # Overflow evicts oldest read finished run (r1), keeps active (r2) and new (r3)
    assert reg.acknowledge_run(r1.run_id, scope="sc1") is True
    r3 = reg.create_run(subagent_id="s3", role="R3", task="T3", scope="sc1", background=True)
    assert reg.get_run(r1.run_id) is None
    assert reg.get_run(r2.run_id) is r2
    assert reg.get_run(r3.run_id) is r3

    # Expire finished runs via TTL
    reg.mark_finished(r2.run_id, status="completed", result="r2 done")
    reg.mark_finished(r3.run_id, status="completed", result="r3 done")
    for run in (r2, r3):
        assert reg.acknowledge_run(run.run_id, scope="sc1") is True
    wall.advance(60.0)
    pruned = reg.prune_expired()
    assert pruned == 2
    assert "sc1" not in reg._scope_index
    assert reg.has_pending_summary("sc1") is False


def test_format_scope_summary_and_to_public_dict_json_serializable():
    wall = FakeClock(6000.0)
    reg = SubagentRegistry(clock=wall)

    assert reg.format_scope_summary("empty") == ""

    r_run = reg.create_run(subagent_id="s1", role="Analyst", task="Analyze", scope="sc1", max_rounds=10, background=True)
    reg.update_progress(r_run.run_id, rounds_used=3, current_action="Reading logs", step_note="Opened log")

    r_done = reg.create_run(subagent_id="s2", role="Builder", task="Build", scope="sc1", background=True)
    reg.mark_finished(r_done.run_id, status="completed", result="Built ok", published=[{"name": "out.txt"}])

    summary = reg.format_scope_summary("sc1")
    assert r_run.run_id in summary
    assert "Reading logs" in summary
    assert r_done.run_id in summary
    assert "Built ok" in summary
    assert "published: 1" in summary
    assert len(summary) <= DEFAULT_MAX_SUMMARY_CHARS

    # Public dict is JSON serializable and excludes asyncio primitives
    pub = reg.to_public_dict(r_done, include_result=True, include_steps=True)
    encoded = json.dumps(pub)
    assert r_done.run_id in encoded
    assert pub["result"] == "Built ok"
    assert pub["published"] == [{"name": "out.txt"}]
    assert "answer_event" not in pub
    assert "task_handle" not in pub


@pytest.mark.asyncio
async def test_scope_validation_and_isolation_across_mutating_methods():
    reg = SubagentRegistry()

    for bad_scope in (None, ""):
        with pytest.raises(ValueError):
            reg.create_run(subagent_id="s", role="R", task="T", scope=bad_scope)  # type: ignore[arg-type]

    rec = reg.create_run(subagent_id="s1", role="R", task="T", scope="scope_a", background=True)

    for bad_scope in ("scope_b", "", None):
        assert reg.enqueue_message(rec.run_id, "hi", scope=bad_scope)["success"] is False  # type: ignore[arg-type]
        assert (await reg.wait_for_run(rec.run_id, scope=bad_scope, timeout_seconds=0.05))["success"] is False  # type: ignore[arg-type]
        assert reg.cancel_run(rec.run_id, scope=bad_scope)["success"] is False  # type: ignore[arg-type]
        assert reg.acknowledge_run(rec.run_id, scope=bad_scope) is False  # type: ignore[arg-type]

    assert rec.is_active is True


@pytest.mark.asyncio
async def test_enqueue_message_second_message_goes_to_inbox_after_answer():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Ask", scope="sc1")

    ask_task = asyncio.create_task(reg.ask_parent(rec.run_id, "Pick one", timeout_seconds=5.0))
    await asyncio.sleep(0)
    assert rec.status == "waiting_input"

    first = reg.enqueue_message(rec.run_id, "Option A", scope="sc1")
    second = reg.enqueue_message(rec.run_id, "Follow-up note", scope="sc1")

    assert first["delivered"] == "answer"
    assert second["delivered"] == "inbox"
    assert second["inbox_size"] == 1

    ans = await ask_task
    assert ans["answered"] is True
    assert ans["answer"] == "Option A"
    assert [m["text"] for m in reg.drain_inbox(rec.run_id)] == ["Follow-up note"]


@pytest.mark.asyncio
async def test_ask_parent_parallel_empty_nonpositive_timeout_and_timeout_race():
    wall = FakeClock(7000.0)
    reg = SubagentRegistry(clock=wall)
    rec = reg.create_run(subagent_id="s1", role="Worker", task="Ask", scope="sc1")

    # Empty question rejected without changing status
    empty_res = await reg.ask_parent(rec.run_id, "   \n  ", timeout_seconds=5.0)
    assert empty_res["answered"] is False
    assert "empty" in empty_res["error"].lower()
    assert rec.status == "running"

    # Non-positive timeout returns immediately without entering waiting_input
    for nonpos in (0.0, -3.5):
        zero_res = await reg.ask_parent(rec.run_id, "Quick?", timeout_seconds=nonpos)
        assert zero_res["answered"] is False
        assert zero_res["timed_out"] is True
        assert zero_res["timeout_seconds"] == 0.0
        assert rec.status == "running"
        assert rec.pending_question is None
        assert not rec.input_or_finish_event.is_set()

    # Parallel ask_parent rejected and does not clobber the active question
    first_task = asyncio.create_task(reg.ask_parent(rec.run_id, "First question", timeout_seconds=5.0))
    await asyncio.sleep(0)
    first_qid = rec.pending_question["question_id"]

    second_res = await reg.ask_parent(rec.run_id, "Second question", timeout_seconds=5.0)
    assert second_res["answered"] is False
    assert "already pending" in second_res["error"].lower()
    assert rec.status == "waiting_input"
    assert rec.pending_question is not None
    assert rec.pending_question["question_id"] == first_qid

    reg.enqueue_message(rec.run_id, "Answer to first", scope="sc1")
    first_res = await first_task
    assert first_res["answered"] is True
    assert first_res["answer"] == "Answer to first"

    # Timeout race: answer arrives in the same tick as TimeoutError
    orig_wait_for = asyncio.wait_for

    async def racy_wait_for(coro, timeout=None):
        reg.enqueue_message(rec.run_id, "Just in time", scope="sc1")
        coro.close()
        raise asyncio.TimeoutError()

    asyncio.wait_for = racy_wait_for  # type: ignore[assignment]
    try:
        race_res = await reg.ask_parent(rec.run_id, "Race?", timeout_seconds=1.0)
    finally:
        asyncio.wait_for = orig_wait_for  # type: ignore[assignment]

    assert race_res["answered"] is True
    assert race_res["answer"] == "Just in time"
    assert rec.status == "running"
    assert rec.pending_question is None
    assert rec._pending_answer is None


def test_sync_cancel_scope_and_cancel_all_with_clear_flag():
    reg = SubagentRegistry()

    r1 = reg.create_run(subagent_id="s1", role="R1", task="T1", scope="sc_a")
    r2 = reg.create_run(subagent_id="s2", role="R2", task="T2", scope="sc_a")
    reg.mark_finished(r2.run_id, status="completed", result="done")
    r3 = reg.create_run(subagent_id="s3", role="R3", task="T3", scope="sc_b")

    # cancel_scope(..., clear=False) keeps records
    assert reg.cancel_scope("sc_a", reason="reset", clear=False) == 1
    assert r1.status == "cancelled"
    assert r2.status == "completed"
    assert reg.get_run(r1.run_id, scope="sc_a") is r1
    assert reg.get_run(r2.run_id, scope="sc_a") is r2
    assert r3.is_active is True

    # cancel_scope(..., clear=True) removes all records in scope
    assert reg.cancel_scope("sc_a", reason="wipe", clear=True) == 0
    assert reg.get_run(r1.run_id) is None
    assert reg.get_run(r2.run_id) is None
    assert "sc_a" not in reg._scope_index

    # cancel_all(..., clear=False) cancels remaining active, keeps record
    assert reg.cancel_all(reason="stop", clear=False) == 1
    assert r3.status == "interrupted"
    assert reg.get_run(r3.run_id) is r3

    # cancel_all(..., clear=True) clears everything
    r4 = reg.create_run(subagent_id="s4", role="R4", task="T4", scope="sc_c")
    assert reg.cancel_all(reason="shutdown", clear=True) == 1
    assert r4.status == "interrupted"
    assert reg.get_run(r3.run_id) is None
    assert reg.get_run(r4.run_id) is None
    assert reg._scope_index == {}


@pytest.mark.asyncio
async def test_attach_task_clears_handle_on_completion():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="R", task="T", scope="sc1")

    async def quick_job():
        await asyncio.sleep(0.01)
        return "ok"

    task = asyncio.create_task(quick_job())
    reg.attach_task(rec.run_id, task)
    assert rec.task_handle is task

    await task
    # Allow done callback to run
    await asyncio.sleep(0)
    assert rec.task_handle is None

    # Attaching an already-done task does not retain it
    reg.attach_task(rec.run_id, task)
    assert rec.task_handle is None


def test_mark_finished_syncs_published_count_when_published_omitted():
    reg = SubagentRegistry()
    rec = reg.create_run(subagent_id="s1", role="R", task="T", scope="sc1")
    reg.update_progress(rec.run_id, published_count=3)
    assert rec.published_count == 3

    reg.mark_finished(rec.run_id, status="completed", result="ok")
    assert rec.published == []
    assert rec.published_count == 0


@pytest.mark.asyncio
async def test_format_scope_summary_branches_and_to_public_dict_copies():
    reg = SubagentRegistry()

    r_wait = reg.create_run(subagent_id="s1", role="Reviewer", task="Review", scope="sc1", background=True)
    ask_task = asyncio.create_task(
        reg.ask_parent(
            r_wait.run_id,
            "Line 1\n  Line 2\tLine 3",
            options=["optA", "optB"],
            timeout_seconds=5.0,
        )
    )
    await asyncio.sleep(0)

    r_err = reg.create_run(subagent_id="s2", role="Runner", task="Run", scope="sc1", background=True)
    reg.mark_finished(r_err.run_id, status="error", error="Boom\non\nmultiple lines")

    summary = reg.format_scope_summary("sc1")
    assert "waiting for answer: Line 1 Line 2 Line 3" in summary
    assert "error: Boom on multiple lines" in summary
    assert "\n  Line 2" not in summary

    # Public dict deep-copies pending_question["options"] and includes error when include_result=False
    pub_wait = reg.to_public_dict(r_wait, include_result=False, include_steps=False)
    pub_wait["pending_question"]["options"].append("mutated")
    assert r_wait.pending_question["options"] == ["optA", "optB"]

    pub_err = reg.to_public_dict(r_err, include_result=False, include_steps=False)
    assert pub_err["error"] == "Boom\non\nmultiple lines"
    assert "result" not in pub_err

    # Truncation at DEFAULT_MAX_SUMMARY_CHARS
    for i in range(25):
        r_extra = reg.create_run(subagent_id=f"sx{i}", role=f"Worker{i}", task="Long", scope="sc1", background=True)
        reg.update_progress(r_extra.run_id, current_action="doing " + ("work " * 30))

    long_summary = reg.format_scope_summary("sc1")
    assert len(long_summary) <= DEFAULT_MAX_SUMMARY_CHARS
    assert long_summary.endswith("...")

    # Cleanup pending ask task
    reg.cancel_scope("sc1", clear=True)
    await ask_task


def test_queued_run_lifecycle_and_invalid_status():
    clock = FakeClock(100.0)
    reg = SubagentRegistry(clock=clock)
    run = reg.create_run(subagent_id="s", role="R", task="T", scope="sc", status="queued")
    assert run.is_active and run.started_at == 0.0
    clock.advance(5.0)
    assert reg.mark_running(run.run_id).status == "running"
    assert run.started_at == 105.0
    assert reg.mark_running("missing") is None

    other = reg.create_run(subagent_id="s", role="R", task="T", scope="sc", status="queued")
    reg.cancel_run(other.run_id, scope="sc")
    assert (other.status, other.duration_ms) == ("cancelled", 0)
    assert reg.mark_running(other.run_id).status == "cancelled"

    with pytest.raises(ValueError):
        reg.create_run(subagent_id="s", role="R", task="T", scope="sc", status="completed")


@pytest.mark.parametrize("stop", ["cancel", "shutdown"])
def test_late_mark_finished_only_adds_outcome(stop):
    reg = SubagentRegistry()
    run = reg.create_run(subagent_id="s", role="R", task="T", scope="sc")
    if stop == "cancel":
        reg.cancel_run(run.run_id, scope="sc", reason="why")
    else:
        reg.cancel_all(reason="why")
    status = run.status

    reg.mark_finished(run.run_id, status="cancelled", error="late", published=[{"p": 1}],
                      rounds_used=3, duration_ms=7, executed_checks=[{"tool": "a"}])
    assert (run.status, run.error) == (status, "why")
    assert (run.published_count, run.rounds_used, run.duration_ms) == (1, 3, 7)
    assert run.executed_checks == [{"tool": "a"}]

    reg.mark_finished(run.run_id, status="error", rounds_used=9, executed_checks=[{"tool": "b"}])
    assert (run.rounds_used, run.executed_checks) == (3, [{"tool": "a"}])


def test_late_mark_finished_is_ignored_for_completed_run():
    reg = SubagentRegistry()
    run = reg.create_run(subagent_id="s", role="R", task="T", scope="sc")
    reg.mark_finished(run.run_id, status="completed", result="ok")
    reg.mark_finished(run.run_id, status="cancelled", executed_checks=[{"tool": "a"}])
    assert run.executed_checks == []


def test_unread_runs_outlive_finished_ttl_and_overflow():
    clock = FakeClock(100.0)
    reg = SubagentRegistry(max_runs_per_scope=1, clock=clock)
    unread = reg.create_run(subagent_id="s", role="R", task="T", scope="sc", background=True)
    reg.mark_finished(unread.run_id, status="completed")
    grouped = reg.create_run(subagent_id="s", role="R", task="T", scope="sc", group_id="g")
    reg.mark_finished(grouped.run_id, status="completed")
    active = reg.create_run(subagent_id="s", role="R", task="T", scope="sc", group_id="g")
    newest = reg.create_run(subagent_id="s", role="R", task="T", scope="sc")
    assert {r.run_id for r in reg.list_runs("sc")} == {
        unread.run_id, grouped.run_id, active.run_id, newest.run_id,
    }

    clock.advance(DEFAULT_FINISHED_TTL_SECONDS)
    assert reg.get_run(unread.run_id) is unread
    assert reg.get_run(grouped.run_id) is None
    clock.advance(7 * 86400)
    assert reg.get_run(unread.run_id) is None


def test_save_transcript_ignores_finished_run():
    reg = SubagentRegistry()
    run = reg.create_run(subagent_id="s", role="R", task="T", scope="sc")
    messages = [{"role": "user"}]
    reg.save_transcript(run.run_id, messages, {"b", "a"})
    messages[0]["role"] = "changed"
    assert (run.transcript, run.observed_paths) == ([{"role": "user"}], ["a", "b"])
    reg.mark_finished(run.run_id, status="completed")
    reg.save_transcript(run.run_id, [], [])
    assert run.transcript == [{"role": "user"}]
