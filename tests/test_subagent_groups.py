"""Группы субагентов: очередь, бюджет, остановка при ошибке, повторы, manage_subagents по group_id."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from bot.ai_provider import ProviderBadRequestError, ProviderRateLimitError
from bot.ai_providers.openai_compatible import _translate
from bot.plugins.db_handle import DbHandle
from bot.llm.tool_results import TOOL_RESULT_MAX_CHARS
from bot.plugins.agent_tools import SUBAGENT_BLOCKED_FUNCTIONS, AgentToolsPlugin
from bot.plugins.agent_tools import subagent_groups as groups_mod
from bot.plugins.hooks import SessionResetPayload
from bot.request_context import GoalTokenBudgetExceeded, RequestContext
from bot.utils import compute_session_scope_key

SCOPE = compute_session_scope_key(10, 42, "s1")


class _PluginManager:
    def __init__(self, tool_handler=None):
        self.tool_handler = tool_handler

    def get_subagent_function_specs(self, helper, model, **kwargs):
        return [{"type": "function", "function": {"name": "dummy_echo", "parameters": {}}}], {"dummy.echo"}

    def to_canonical_function_name(self, name):
        return "dummy.echo" if name == "dummy_echo" else name

    async def call_function(self, name, helper, arguments, request_context=None):
        return await self.tool_handler(name, arguments)


class _Helper:
    def __init__(self, chat_fn, tool_handler=None):
        self.chat_fn = chat_fn
        self.plugin_manager = _PluginManager(tool_handler)
        self.config = {"model": "m", "model_choices": ["m"]}
        self.requests = []

    def get_output_max_tokens(self):
        return 5000

    async def resolve_allowed_plugins(self, chat_id, session_id=None, user_id=None):
        return ["All"]

    async def chat_completion(self, **kwargs):
        self.requests.append(kwargs)
        return await self.chat_fn(**kwargs)


def _text(content, total_tokens=None):
    usage = SimpleNamespace(total_tokens=total_tokens) if total_tokens else None
    message = SimpleNamespace(content=content, tool_calls=[])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _task_of(kwargs):
    prompt = kwargs["messages"][1]["content"]
    return prompt.split("Task: ", 1)[1].split("\n", 1)[0]


def _status_error(status, code=None):
    response = httpx.Response(status, request=httpx.Request("POST", "http://test"))
    body = {"code": code, "type": code} if code else None
    cls = openai.RateLimitError if status == 429 else openai.APIStatusError
    original = cls("boom", response=response, body=body)
    try:
        raise _translate(original) from original
    except Exception as exc:
        return exc


def _plugin(tmp_path, db=None):
    plugin = AgentToolsPlugin()
    if db is None:
        plugin.initialize(storage_root=str(tmp_path))
    else:
        helper = SimpleNamespace(config={}, db=db)
        plugin.initialize(openai=helper, storage_root=str(tmp_path), db=DbHandle(db))
    return plugin


def _ctx(**kwargs):
    return RequestContext(chat_id=10, user_id=42, session_id="s1", **kwargs)


def _items(count, prefix="t"):
    return [{"id": f"w{i}", "role": "worker", "task": f"{prefix}{i}"} for i in range(count)]


async def _run(plugin, helper, subagents, ctx=None, **kwargs):
    return await plugin.execute(
        "run_subagents", helper, request_context=ctx or _ctx(), chat_id=10, user_id=42,
        subagents=subagents, **kwargs,
    )


async def _manage(plugin, helper, **kwargs):
    return await plugin.execute(
        "manage_subagents", helper, request_context=_ctx(), chat_id=10, user_id=42, **kwargs,
    )


class _Gate:
    """chat_completion, который держит запросы до открытия и считает одновременные."""

    def __init__(self):
        self.open = asyncio.Event()
        self.active = self.peak = 0

    async def chat(self, **kwargs):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await self.open.wait()
            return _text(f"done {_task_of(kwargs)}")
        finally:
            self.active -= 1


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0.005)


def test_suggest_cron_job_is_not_available_to_subagents():
    assert "agent_cron.suggest_cron_job" in SUBAGENT_BLOCKED_FUNCTIONS


@pytest.mark.parametrize("error,reason", [
    (_status_error(401), "provider_http_401"),
    (_status_error(402), "provider_http_402"),
    (_status_error(403), "provider_http_403"),
    (_status_error(429, "insufficient_quota"), "insufficient_quota"),
    (_status_error(429, "rate_limit"), None),
    (_status_error(400), None),
    (GoalTokenBudgetExceeded("x"), "goal_token_budget_exhausted"),
    (RuntimeError("402 insufficient_quota"), None),
    (ProviderRateLimitError("insufficient_quota"), None),
    (ProviderBadRequestError("x"), None),
])
def test_critical_reason(error, reason):
    assert groups_mod.critical_reason(error) == reason


@pytest.mark.asyncio
async def test_fifty_tasks_are_queued_and_limited(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)

    first = asyncio.create_task(_run(plugin, helper, _items(50)))
    await _settle()
    statuses = [r.status for r in plugin._subagent_registry.list_runs(SCOPE)]
    assert (statuses.count("running"), statuses.count("queued")) == (5, 45)
    second = asyncio.create_task(_run(plugin, helper, _items(10, "b")))
    third = asyncio.create_task(_run(plugin, helper, _items(10, "c")))
    await _settle()
    assert gate.active == 10
    gate.open.set()
    response = await first
    await asyncio.gather(second, third)

    assert gate.peak == 10
    assert response["status"] == "completed"
    assert response["counts"] == {"total": 50, "completed": 50}
    assert [r["result"] for r in response["subagents"]] == [f"done t{i}" for i in range(50)]


@pytest.mark.asyncio
async def test_side_task_bypasses_full_queue(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    busy = [asyncio.create_task(_run(plugin, _Helper(gate.chat), _items(5, p))) for p in "ab"]
    await _settle()

    async def _chat(**kwargs):
        return _text("side")

    plugin.openai = _Helper(_chat)
    runner = await plugin._side_task_runner(SimpleNamespace(task="x", chat_id=10, user_id=42))
    assert await asyncio.wait_for(runner(), 2) == "side"
    gate.open.set()
    await asyncio.gather(*busy)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,error,stopped", [
    ("critical", _status_error(402), "provider_http_402"),
    ("critical", RuntimeError("plain"), None),
    ("any", RuntimeError("plain"), "subagent_error"),
    ("never", _status_error(402), None),
])
async def test_stop_on_error(tmp_path, mode, error, stopped):
    plugin = _plugin(tmp_path)
    ready = asyncio.Event()

    async def _chat(**kwargs):
        task = _task_of(kwargs)
        if task == "t0":
            return _text("ready")
        if task == "t1":
            await ready.wait()
            await asyncio.sleep(0.05)
            raise error
        ready.set()
        await asyncio.sleep(0.2)
        return _text("late")

    response = await _run(plugin, _Helper(_chat), _items(8), stop_on_error=mode)

    statuses = [r["status"] for r in response["subagents"]]
    assert response["stopped_reason"] == stopped
    assert response["status"] == "partial"
    assert statuses[:2] == ["completed", "error"]
    assert set(statuses[2:]) == ({"cancelled"} if stopped else {"completed"})
    if stopped:
        assert all(
            r["error"] == ("Group stopped: " + (stopped if stopped != "subagent_error" else "a subagent failed"))
            for r in response["subagents"] if r["status"] == "cancelled"
        )
    assert plugin._subagent_registry.active_count() == 0


@pytest.mark.asyncio
async def test_token_budget_clips_output_and_keeps_checks(tmp_path):
    plugin = _plugin(tmp_path)

    async def _tool(name, arguments):
        return json.dumps({"success": False, "error": "nope"})

    async def _chat(**kwargs):
        if len(helper.requests) == 1:
            call = SimpleNamespace(id="c1", function=SimpleNamespace(
                name="dummy_echo", arguments='{"command": "pytest"}'))
            message = SimpleNamespace(content="", tool_calls=[call])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=9900))
        return _text("never")

    helper = _Helper(_chat, _tool)
    response = await _run(plugin, helper, _items(1), token_budget=10000)

    [result] = response["subagents"]
    assert len(helper.requests) == 1
    assert 0 < helper.requests[0]["max_tokens"] <= 5000
    assert response["stopped_reason"] == "group_token_budget_exhausted"
    assert response["status"] == "failed"
    assert response["tokens_used"] == 9900
    assert result["status"] == "error" and "budget" in result["error"]
    assert result["executed_checks"][0]["success"] is False


@pytest.mark.asyncio
async def test_reservation_of_parallel_requests():
    group = groups_mod.SubagentGroup(group_id="g", scope="s", token_budget=10000)
    assert await group.reserve(4000, 8000) == 6000
    assert await group.reserve(4000, 8000) == 2000
    waiters = [asyncio.create_task(group.reserve(4000, 8000)) for _ in range(2)]
    cancelled = asyncio.create_task(group.reserve(4000, 8000))
    await _settle()
    assert not any(task.done() for task in [*waiters, cancelled])
    cancelled.cancel()
    group.release(4000)
    await _settle()
    assert sorted(task.done() for task in waiters) == [False, True]
    assert cancelled.cancelled()
    group.release(4000)
    group.release(4000)
    assert sorted(await asyncio.gather(*waiters)) == [2000, 6000]
    group.release(4000)
    assert group.reserved == 0
    # Без чужих броней ждать нечего
    group.tokens_used = 9000
    with pytest.raises(groups_mod.GroupTokenBudgetExceeded):
        await group.reserve(4000, 8000)


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [10000, 20000])
async def test_foreign_reservations_do_not_exhaust_budget(tmp_path, budget):
    async def _chat(**kwargs):
        await asyncio.sleep(0.02)
        return _text("ok", 500)

    items = [{**item, "context": "c" * 13000} for item in _items(5)]
    helper = _Helper(_chat)
    response = await _run(_plugin(tmp_path), helper, items, token_budget=budget)
    assert response["counts"] == {"total": 5, "completed": 5}
    assert response["stopped_reason"] is None


@pytest.mark.asyncio
async def test_tokens_used_without_budget_uses_usage_or_estimate(tmp_path):
    plugin = _plugin(tmp_path)

    async def _chat(**kwargs):
        return _text("a", 123) if _task_of(kwargs) == "t0" else _text("b" * 300)

    response = await _run(plugin, _Helper(_chat), _items(2))
    assert response["tokens_used"] > 123 + 100
    assert response["token_budget"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"token_budget": 5000}, {"token_budget": "abc"}, {"stop_on_error": "x"}])
async def test_invalid_group_arguments(tmp_path, kwargs):
    response = await _run(_plugin(tmp_path), _Helper(None), _items(1), **kwargs)
    assert response["success"] is False


@pytest.mark.asyncio
async def test_parent_cancel_cancels_whole_group(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    call = asyncio.create_task(_run(plugin, _Helper(gate.chat), _items(8)))
    await _settle()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert {r.status for r in plugin._subagent_registry.list_runs(SCOPE)} == {"cancelled"}
    [group] = plugin._subagent_groups.values()
    assert (group.status, group.pending_count(), gate.active) == ("cancelled", 0, 0)


@pytest.mark.asyncio
async def test_identical_call_joins_only_running_group(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    ctx = _ctx(request_id="r1")
    first = asyncio.create_task(_run(plugin, helper, _items(2), ctx))
    second = asyncio.create_task(_run(plugin, helper, _items(2), ctx))
    cancelled = asyncio.create_task(_run(plugin, helper, _items(2), ctx))
    await _settle()
    cancelled.cancel()
    await _settle()
    gate.open.set()
    owner, joined = await asyncio.gather(first, second)

    assert len(plugin._subagent_groups) == 1 and len(helper.requests) == 2
    assert joined["deduplicated"] is True and "deduplicated" not in owner
    assert joined["subagents"] == owner["subagents"]
    assert owner["status"] == "completed"

    again = await _run(plugin, helper, _items(2), ctx)
    assert again["group_id"] != owner["group_id"] and len(helper.requests) == 4


@pytest.mark.asyncio
async def test_identical_background_call_returns_running_group(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    ctx = _ctx(request_id="r1")
    first = await _run(plugin, helper, _items(2), ctx, background=True)
    second = await _run(plugin, helper, _items(2), ctx, background=True)
    assert second["deduplicated"] is True and second["status"] == "running"
    assert second["group_id"] == first["group_id"]
    gate.open.set()
    await asyncio.gather(*list(plugin._background_subagent_tasks))


@pytest.mark.asyncio
@pytest.mark.parametrize("ctx", [{}, {"request_id": "agent_cron_1", "autonomous": True}])
async def test_no_deduplication_without_request_or_for_autonomous(tmp_path, ctx):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    calls = [asyncio.create_task(_run(plugin, helper, _items(1), _ctx(**ctx))) for _ in range(2)]
    await _settle()
    gate.open.set()
    first, second = await asyncio.gather(*calls)
    assert first["group_id"] != second["group_id"]


@pytest.mark.asyncio
async def test_pending_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(groups_mod, "MAX_PENDING_SUBAGENTS", 5)
    plugin, gate = _plugin(tmp_path), _Gate()
    await _run(plugin, _Helper(gate.chat), _items(3), background=True)
    rejected = await _run(plugin, _Helper(gate.chat), _items(3, "b"))
    assert rejected["success"] is False and "3 pending, 3 requested" in rejected["error"]
    assert plugin._subagent_registry.active_count() == 3
    gate.open.set()
    await asyncio.gather(*list(plugin._background_subagent_tasks))


@pytest.mark.asyncio
async def test_long_results_are_truncated_evenly_and_stay_available(tmp_path):
    plugin = _plugin(tmp_path)

    async def _chat(**kwargs):
        return _text("x" * 60000 if _task_of(kwargs) != "t0" else "short")

    helper = _Helper(_chat)
    response = await _run(plugin, helper, _items(50))

    assert len(json.dumps(response, ensure_ascii=False)) <= groups_mod.RESPONSE_MAX_CHARS
    first, *rest = response["subagents"]
    assert first["result"] == "short" and "result_truncated" not in first
    assert all(r["result_truncated"] for r in rest)
    assert len({len(r["result"]) for r in rest}) == 1
    assert "truncated_hint" in response

    single = await _manage(plugin, helper, action="result", run_id=rest[0]["run_id"])
    assert len(single["result"]) == 60000
    assert "result" not in single["run"]
    assert len(json.dumps(single, ensure_ascii=False)) < TOOL_RESULT_MAX_CHARS


def test_fit_response_keeps_failed_checks():
    check = {"tool": "terminal", "command": "c" * 300, "exit_code": 1, "success": False, "output_tail": "o" * 300}
    entry = {"id": "a", "status": "completed", "result": "r" * 5000,
             "executed_checks": [{**check, "success": True}] + [check] * 5 + [{**check, "success": None}] * 4}
    response = groups_mod.fit_response({"success": True, "subagents": [entry] * 50})

    assert len(json.dumps(response)) < TOOL_RESULT_MAX_CHARS
    checks = response["subagents"][0]["executed_checks"]
    assert [c.get("success", "omitted") for c in checks] == [False] * 5 + [None] * 4 + ["omitted"]
    assert entry["executed_checks"][1]["output_tail"] == "o" * 300


def test_fit_response_worst_case_stays_under_limit():
    noisy = '"\n\x1b' * 2000
    check = {"tool": "mcp_server." + "x" * 60, "command": noisy, "exit_code": 1, "success": False,
             "note": "shell_pipeline", "output_tail": noisy}
    entry = {
        "id": noisy, "role": noisy, "map_key": noisy, "status": "error", "run_id": "sub_0123456789ab",
        "model": "provider/some-long-model-name", "rounds_used": 10, "duration_ms": 123456,
        "result": noisy, "error": noisy, "executed_checks": [check] * 10 + [{"omitted": 3}],
        "published": [{"key": noisy, "value": noisy, "ts": 1.5}] * 5,
        "partial_artifacts": [noisy] * 7,
    }
    source = {"success": True, "subagents": [entry] * 50, "map_reduce": {"enabled": True, "reduce_goal": noisy * 20}}
    response = groups_mod.fit_response(source)

    assert len(json.dumps(response, ensure_ascii=False)) <= groups_mod.RESPONSE_MAX_CHARS
    assert response["truncated_hint"]
    short = response["subagents"][0]
    assert [c["success"] for c in short["executed_checks"][:-1]] == [False] * 10
    assert short["published"] == [{"omitted": 5}]
    assert short["partial_artifacts"] == [{"omitted": 7}]
    assert len(short["error"]) <= 200
    assert entry["published"][0]["value"] == noisy
    assert source["map_reduce"]["reduce_goal"] == noisy * 20


@pytest.mark.asyncio
async def test_shutdown_cancels_waiting_parent_calls(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    ctx = _ctx(request_id="r1")
    first = asyncio.create_task(_run(plugin, helper, _items(2), ctx=ctx))
    await _settle()
    joined = asyncio.create_task(_run(plugin, helper, _items(2), ctx=ctx))
    await _settle()
    await plugin._subagent_registry.cancel_all_async()
    results = await asyncio.gather(first, joined, return_exceptions=True)
    assert [type(r) for r in results] == [asyncio.CancelledError] * 2


@pytest.mark.asyncio
async def test_group_view_drops_rows_read_before_session_reset(tmp_path, agent_db):
    plugin = _plugin(tmp_path, agent_db)

    async def _chat(**kwargs):
        return _text("secret")

    response = await _run(plugin, _Helper(_chat), _items(1))
    registry = plugin._subagent_registry
    await registry.store.fetch_runs(SCOPE)
    plugin._subagent_groups.clear()
    registry._runs.clear()
    registry._scope_index.clear()
    fetch = registry.store.fetch_group_runs

    async def _fetch_then_reset(group_id, scope):
        rows = await fetch(group_id, scope)
        registry.cancel_scope(scope, clear=True)
        return rows

    registry.store.fetch_group_runs = _fetch_then_reset
    assert await plugin._subagent_group_view(response["group_id"], SCOPE) is None
    assert registry.list_runs(SCOPE) == []


@pytest.mark.asyncio
async def test_manage_group_status_wait_result_cancel(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    started = await _run(plugin, helper, _items(7), background=True)
    group_id = started["group_id"]
    await _settle()

    status = await _manage(plugin, helper, action="status", group_id=group_id)
    assert status["counts"] == {"total": 7, "running": 5, "queued": 2}
    waited = await _manage(plugin, helper, action="wait", group_id=group_id, timeout_seconds=1)
    assert waited["timed_out"] is True and waited["finished"] is False
    listed = await _manage(plugin, helper, action="list")
    assert [g["group_id"] for g in listed["groups"]] == [group_id]
    summary = plugin._subagent_registry.format_scope_summary(SCOPE)
    assert f"- group {group_id}: 7 runs (running 5, queued 2), unread 0" in summary
    assert len(summary.splitlines()) == 2

    foreign = await plugin.execute(
        "manage_subagents", helper, request_context=RequestContext(chat_id=11, user_id=42, session_id="s1"),
        action="status", group_id=group_id,
    )
    assert foreign["success"] is False
    for kwargs in ({"action": "message", "text": "x"}, {"action": "status", "run_id": "sub_x"}):
        assert (await _manage(plugin, helper, group_id=group_id, **kwargs))["success"] is False

    cancelled = await _manage(plugin, helper, action="cancel", group_id=group_id)
    assert cancelled["cancelled"] is True
    result = await _manage(plugin, helper, action="wait", group_id=group_id)
    assert result["finished"] is True and result["status"] == "cancelled"
    assert result["counts"] == {"total": 7, "cancelled": 7}


@pytest.mark.asyncio
async def test_group_wait_returns_on_question(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    started = await _run(plugin, helper, _items(2), background=True)
    run_id = started["runs"][0]["run_id"]
    waiter = asyncio.create_task(_manage(plugin, helper, action="wait", group_id=started["group_id"]))
    await _settle()
    question = asyncio.create_task(plugin._subagent_registry.ask_parent(run_id, "which?", timeout_seconds=5))

    response = await asyncio.wait_for(waiter, 2)
    assert response["waiting_input"] is True
    assert [r["run_id"] for r in response["runs"]] == [run_id]
    question.cancel()
    gate.open.set()
    await asyncio.gather(*list(plugin._background_subagent_tasks))


@pytest.mark.asyncio
async def test_group_is_stored_and_read_after_restart(tmp_path, agent_db):
    plugin, gate = _plugin(tmp_path, agent_db), _Gate()

    async def _chat(**kwargs):
        if _task_of(kwargs) == "t0":
            return _text("ready", 50)
        return await gate.chat(**kwargs)

    helper = _Helper(_chat)
    started = await _run(plugin, helper, _items(3), background=True)
    await _settle()
    await plugin.close_async()

    second = _plugin(tmp_path, agent_db)
    waited = await _manage(second, helper, action="wait", group_id=started["group_id"])
    assert waited["status"] == "interrupted" and waited["tokens_used"] == 50
    assert [r["status"] for r in waited["subagents"]] == ["completed", "interrupted", "interrupted"]


@pytest.mark.asyncio
async def test_group_wait_does_not_read_runs_stopped_by_shutdown(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    started = await _run(plugin, helper, _items(1), background=True)
    await _settle()
    await plugin._subagent_registry.cancel_all_async()

    waited = await _manage(plugin, helper, action="wait", group_id=started["group_id"])
    assert waited["status"] == "interrupted"
    assert plugin._subagent_registry.unread_finished_count(SCOPE) == 1


@pytest.mark.asyncio
async def test_session_reset_cancels_group_and_leaves_no_rows(tmp_path, agent_db):
    plugin, gate = _plugin(tmp_path, agent_db), _Gate()
    await _run(plugin, _Helper(gate.chat), _items(7), background=True)
    await _settle()
    tasks = list(plugin._background_subagent_tasks)
    await plugin.on_session_reset(SessionResetPayload(chat_id=10, user_id=42, session_id="s1", reason="reset", terminal_only=False))
    await asyncio.gather(*tasks, return_exceptions=True)
    await plugin._subagent_registry.store.flush()

    assert plugin._subagent_groups == {} and gate.active == 0
    with agent_db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM agent_subagent_groups").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM agent_subagent_runs").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_goal_cancel_stops_only_its_background_groups(tmp_path):
    plugin, gate = _plugin(tmp_path), _Gate()
    helper = _Helper(gate.chat)
    goal = await _run(plugin, helper, _items(2), _ctx(request_id="goal_g1"), background=True)
    other = await _run(plugin, helper, _items(2), _ctx(request_id="r"), background=True)
    await _settle()
    plugin._cancel_subagent_groups(origin_request_id="goal_g1")
    gate.open.set()
    await asyncio.gather(*list(plugin._background_subagent_tasks), return_exceptions=True)
    await _settle()

    assert plugin._subagent_groups[goal["group_id"]].status == "cancelled"
    assert plugin._subagent_groups[other["group_id"]].status == "completed"
