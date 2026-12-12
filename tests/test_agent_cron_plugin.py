import importlib.util
import importlib.machinery
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

if importlib.util.find_spec("markdown2") is None:
    _markdown2 = types.ModuleType("markdown2")
    _markdown2.__spec__ = importlib.machinery.ModuleSpec("markdown2", loader=None)
    _markdown2.markdown = lambda text, *args, **kwargs: text
    sys.modules["markdown2"] = _markdown2

from bot.database import Database
from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.db_handle import DbHandle
from bot.session_activity import protected_session_ids


@pytest.fixture()
def cron_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    Database._reset_singleton()
    db = Database()
    with db.get_connection() as conn:
        for stmt in AgentCronPlugin().register_schema():
            conn.execute(stmt)
    yield db
    Database._reset_singleton()


class FakeBot:
    def __init__(self):
        self.messages = []
        self.posts = []

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)
        return SimpleNamespace(message_id=len(self.messages))

    async def _post(self, endpoint, data=None, **kwargs):
        self.posts.append((endpoint, data, kwargs))
        return SimpleNamespace(message_id=len(self.posts))


class FakeHelper:
    def __init__(self):
        self.requests = []
        self.config = {}

    async def get_chat_response(self, **kwargs):
        self.requests.append(kwargs)
        return "cron result", 5

    async def get_user_remaining_budget(self, user_id):
        return float("inf")


def test_agent_cron_parses_supported_natural_schedules(tmp_path):
    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))

    once = plugin._parse_schedule("in 10 minutes")
    daily = plugin._parse_schedule("daily at 09:30")
    weekly = plugin._parse_schedule("weekly monday at 10:00")

    assert once["schedule_type"] == "once"
    assert daily["schedule_type"] == "daily"
    assert daily["hour"] == 9
    assert daily["minute"] == 30
    assert weekly["schedule_type"] == "weekly"
    assert weekly["weekday"] == 0


@pytest.mark.asyncio
async def test_agent_cron_manual_run_delivers_result(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:30",
        prompt="make a brief",
        parsed=parsed,
        reply_to_message_id=77,
    )

    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "active"
    assert stored["last_tokens"] == 5
    assert helper.requests[0]["chat_id"] == 100
    assert helper.requests[0]["request_context"].autonomous is True
    assert bot.messages[0]["chat_id"] == 100
    assert "Cron job" in bot.messages[0]["text"]
    assert "cron result" in bot.messages[0]["text"]


@pytest.mark.asyncio
async def test_agent_cron_failure_uses_rich_config(tmp_path, cron_db):
    class FailingHelper(FakeHelper):
        def __init__(self):
            super().__init__()
            self.config["telegram_rich_messages"] = "auto"

        async def get_chat_response(self, **kwargs):
            self.requests.append(kwargs)
            raise RuntimeError("cron failed")

    plugin = AgentCronPlugin()
    helper = FailingHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100,
        user_id=42,
        schedule="daily at 09:30",
        prompt="make a brief",
        parsed=parsed,
        reply_to_message_id=77,
    )

    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "failed"
    assert bot.messages == []
    assert bot.posts == [
        (
            "sendRichMessage",
            {
                "chat_id": 100,
                "rich_message": {
                    "markdown": f"Cron job `{job['id']}` failed: Task failed"
                },
                "reply_parameters": {"message_id": 77, "allow_sending_without_reply": True},
            },
            {"api_kwargs": None},
        )
    ]


# --- Job deleted mid-run must not send a message or dispatch the hook (E1) ---


@pytest.mark.asyncio
async def test_run_job_deleted_during_run_skips_completion_message_and_hook(tmp_path, cron_db, monkeypatch):
    """/cron remove racing a long-running job must not post a completion message
    or dispatch the autonomous-response hook once the row is gone."""
    monkeypatch.setenv("HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED", "true")

    class DeletingHelper(FakeHelper):
        def __init__(self, db_handle):
            super().__init__()
            self.plugin_manager = SimpleNamespace(dispatch_observe=AsyncMock())
            self._db_handle = db_handle

        async def get_chat_response(self, **kwargs):
            self.requests.append(kwargs)
            job_id = kwargs["request_id"][len("agent_cron_"):]
            await self._db_handle.execute("DELETE FROM agent_cron_jobs WHERE id = ?", (job_id,))
            return "cron result", 5

    plugin = AgentCronPlugin()
    db_handle = DbHandle(cron_db)
    helper = DeletingHelper(db_handle)
    plugin.initialize(openai=helper, db=db_handle, storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="make a brief",
        parsed=parsed, reply_to_message_id=77,
    )

    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    assert bot.messages == []
    assert bot.posts == []
    helper.plugin_manager.dispatch_observe.assert_not_awaited()
    assert await plugin.db_handle.fetch_one(
        "SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],)
    ) is None


@pytest.mark.asyncio
async def test_run_job_deleted_during_run_skips_failure_message(tmp_path, cron_db):
    """Same as above for the failure branch: a job deleted while helper.get_chat_response
    is in flight must not get a "failed" message posted after it raises."""

    class DeletingFailingHelper(FakeHelper):
        def __init__(self, db_handle):
            super().__init__()
            self._db_handle = db_handle

        async def get_chat_response(self, **kwargs):
            self.requests.append(kwargs)
            job_id = kwargs["request_id"][len("agent_cron_"):]
            await self._db_handle.execute("DELETE FROM agent_cron_jobs WHERE id = ?", (job_id,))
            raise RuntimeError("boom")

    plugin = AgentCronPlugin()
    db_handle = DbHandle(cron_db)
    helper = DeletingFailingHelper(db_handle)
    plugin.initialize(openai=helper, db=db_handle, storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="make a brief",
        parsed=parsed, reply_to_message_id=77,
    )

    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    assert bot.messages == []
    assert bot.posts == []


# --- Autonomous capture hook (HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED) ---------


@pytest.mark.asyncio
async def test_agent_cron_default_does_not_dispatch_autonomous_hook(tmp_path, cron_db, monkeypatch):
    monkeypatch.delenv("HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED", raising=False)
    plugin = AgentCronPlugin()
    helper = FakeHelper()  # no .plugin_manager attribute
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="make a brief",
        parsed=parsed, reply_to_message_id=77,
    )

    # If the hook were dispatched unconditionally, accessing helper.plugin_manager
    # on a helper without one would either raise or (if guarded) still change
    # behavior; assert the run completes normally with today's default (disabled).
    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "active"


@pytest.mark.asyncio
async def test_agent_cron_dispatches_autonomous_hook_when_enabled(tmp_path, cron_db, monkeypatch):
    monkeypatch.setenv("HINDSIGHT_AUTONOMOUS_CAPTURE_ENABLED", "true")
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    helper.plugin_manager = SimpleNamespace(dispatch_observe=AsyncMock())
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    bot = FakeBot()
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="make a brief",
        parsed=parsed, reply_to_message_id=77,
    )

    await plugin._run_job(bot, job["scope"], job["id"], manual=True)

    helper.plugin_manager.dispatch_observe.assert_awaited_once()
    call = helper.plugin_manager.dispatch_observe.call_args
    assert call.args[0] == "on_assistant_response"
    payload = call.args[1]
    assert payload.autonomous is True
    assert payload.chat_id == 100
    assert payload.user_id == 42
    assert payload.text == "cron result"
    assert call.kwargs == {"user_id": 42}


# --- Tests for surgical bugfixes ---


def test_parse_schedule_every_0_minutes_returns_none(tmp_path):
    """4b: _parse_schedule must reject zero-interval schedules."""
    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    result = plugin._parse_schedule("every 0 minutes")
    assert result is None


def test_advance_job_zero_interval_pauses_job(tmp_path):
    """4b defence-in-depth: _advance_job with interval_seconds=0 must pause the job."""
    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    job = {
        "id": "testjob",
        "schedule_type": "interval",
        "interval_seconds": 0,
        "next_run_at": None,
    }
    plugin._advance_job(job)
    assert job["paused"] is True
    assert job["next_run_at"] is None


def test_agent_cron_declares_background_task_and_no_custom_on_startup(tmp_path):
    from bot.plugins.background import BackgroundTask

    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    assert "on_startup" not in AgentCronPlugin.__dict__
    tasks = plugin.get_background_tasks()
    assert len(tasks) == 1
    assert isinstance(tasks[0], BackgroundTask)
    assert tasks[0].name == "check_due_jobs"
    assert tasks[0].interval_seconds == 60.0


@pytest.mark.asyncio
async def test_agent_cron_close_async_cancels_running_tasks(tmp_path):
    import asyncio

    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    started = asyncio.Event()

    async def slow():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(slow())
    plugin._track_running_task("j1", task)
    await started.wait()

    await plugin.close_async()
    assert task.cancelled()
    assert plugin._running_tasks == {}


@pytest.mark.asyncio
async def test_handle_job_action_run_skips_duplicate_if_already_running(tmp_path, cron_db):
    import asyncio

    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=parsed)

    gate = asyncio.Event()

    async def running():
        await gate.wait()

    existing_task = asyncio.create_task(running())
    plugin._track_running_task(job["id"], existing_task)
    message = SimpleNamespace(reply_text=AsyncMock())

    await plugin._handle_job_action("run", job["id"], 100, 42, FakeBot(), message)
    assert plugin._running_tasks[job["id"]] is existing_task
    message.reply_text.assert_awaited_once()
    assert "already running" in message.reply_text.call_args.args[0]

    gate.set()
    await existing_task


def test_parse_schedule_rejects_invalid_tomorrow_hour_and_minute(tmp_path):
    plugin = AgentCronPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    assert plugin._parse_schedule("tomorrow at 25:00") is None
    assert plugin._parse_schedule("завтра в 10:75") is None
    assert plugin._parse_schedule("tomorrow at 09:30") is not None


@pytest.mark.asyncio
async def test_run_job_delivery_error_does_not_mark_completed_job_failed(tmp_path, cron_db, monkeypatch):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=parsed)

    monkeypatch.setattr(
        "bot.plugins.agent_cron.send_agent_response",
        AsyncMock(side_effect=RuntimeError("telegram down")),
    )
    await plugin._run_job(FakeBot(), job["scope"], job["id"], manual=True)

    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "delivery_failed"
    assert stored["last_error"] == "telegram down"


@pytest.mark.asyncio
async def test_run_job_failure_notification_error_is_swallowed(tmp_path, cron_db, monkeypatch):
    class FailingHelper(FakeHelper):
        async def get_chat_response(self, **kwargs):
            raise RuntimeError("agent crashed")

    plugin = AgentCronPlugin()
    plugin.initialize(openai=FailingHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=parsed)

    monkeypatch.setattr(
        "bot.plugins.agent_cron.send_text_chunks",
        AsyncMock(side_effect=RuntimeError("telegram down")),
    )
    await plugin._run_job(FakeBot(), job["scope"], job["id"], manual=True)

    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "failed"


@pytest.mark.asyncio
async def test_execute_validates_prompt_and_ids_and_captures_reply_and_thread(tmp_path, cron_db):
    from bot.request_context import RequestContext

    plugin = AgentCronPlugin()
    plugin.initialize(db=DbHandle(cron_db), storage_root=str(tmp_path))

    empty_prompt = await plugin.execute("create_cron_job", helper=None, schedule="in 10 minutes", prompt="   ", chat_id=1, user_id=2)
    assert "error" in empty_prompt

    no_ids = await plugin.execute("create_cron_job", helper=None, schedule="in 10 minutes", prompt="do work")
    assert "error" in no_ids

    empty_ids = await plugin.execute(
        "create_cron_job", helper=None, schedule="in 10 minutes", prompt="do work", chat_id="", user_id="  "
    )
    assert "error" in empty_ids

    ctx = RequestContext(chat_id=100, user_id=42, message_id=555)
    ok = await plugin.execute(
        "create_cron_job",
        helper=None,
        schedule="in 10 minutes",
        prompt="do work",
        request_context=ctx,
        message_thread_id=777,
    )
    assert "direct_result" in ok
    rows = await plugin.db_handle.fetch_all("SELECT * FROM agent_cron_jobs")
    assert len(rows) == 1
    assert rows[0]["reply_to_message_id"] == 555
    assert rows[0]["message_thread_id"] == 777


class _FakeDb:
    def __init__(self, session_id):
        self.session_id = session_id

    async def get_active_session_id_async(self, chat_id):
        return self.session_id


class _SessionHelper(FakeHelper):
    def __init__(self, tmp_path, session_id, file_session="sess-1"):
        super().__init__()
        self.db = _FakeDb(session_id)
        from bot.session_files import session_files_workspace
        workspace = session_files_workspace(str(tmp_path), file_session)
        workspace.mkdir(parents=True, exist_ok=True)
        self.path = workspace / "F1_a.txt"
        self.path.write_text("data", encoding="utf-8")

    async def get_chat_response(self, **kwargs):
        self.requests.append(kwargs)
        return {"direct_result": {"kind": "file", "format": "path", "file_path": str(self.path)}}, 5


class _DocBot(FakeBot):
    def __init__(self):
        super().__init__()
        self.documents = []

    async def send_document(self, **kwargs):
        self.documents.append(kwargs)
        return SimpleNamespace(message_id=100 + len(self.documents))


async def _run_session_job(tmp_path, cron_db, helper, bot):
    plugin = AgentCronPlugin()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    parsed = plugin._parse_schedule("daily at 09:30")
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="make a file",
        parsed=parsed, reply_to_message_id=77,
    )
    await plugin._run_job(bot, job["scope"], job["id"], manual=True)


@pytest.mark.asyncio
async def test_run_job_delivers_session_file_from_active_session(tmp_path, cron_db):
    helper = _SessionHelper(tmp_path, "sess-1")
    bot = _DocBot()
    send_document = bot.send_document

    async def send_with_protection(**kwargs):
        assert protected_session_ids(100) == {"sess-1"}
        return await send_document(**kwargs)

    bot.send_document = send_with_protection

    await _run_session_job(tmp_path, cron_db, helper, bot)

    assert not protected_session_ids(100)
    assert len(bot.documents) == 1
    assert bot.documents[0]["allow_sending_without_reply"] is True
    assert not any("unavailable" in m["text"] for m in bot.messages)
    ctx = helper.requests[0]["request_context"]
    assert ctx.background is True
    assert ctx.autonomous is True
    assert ctx.session_id == "sess-1"


class _RegisteringDb(_FakeDb):
    def __init__(self, session_id):
        super().__init__(session_id)
        self.registered = []
        self.updates = []

    async def register_session_file_async(self, **kwargs):
        self.registered.append(kwargs)
        return {"short_id": "F2"}

    async def update_session_file_fields_async(self, session_id, short_id, **fields):
        self.updates.append((session_id, short_id, fields))


@pytest.mark.asyncio
async def test_run_job_registers_delivered_file_in_session(tmp_path, cron_db):
    helper = _SessionHelper(tmp_path, "sess-1")
    helper.db = _RegisteringDb("sess-1")
    bot = _DocBot()

    await _run_session_job(tmp_path, cron_db, helper, bot)

    assert len(helper.db.registered) == 1
    registered = helper.db.registered[0]
    assert registered["session_id"] == "sess-1"
    assert registered["chat_id"] == 100
    assert registered["user_id"] == 42
    assert any(u[1] == "F2" and "local_path" in u[2] for u in helper.db.updates)
    assert bot.documents[0]["caption"].startswith("F2")


@pytest.mark.asyncio
async def test_run_job_rejects_session_file_without_active_session(tmp_path, cron_db):
    helper = _SessionHelper(tmp_path, None)
    bot = _DocBot()

    await _run_session_job(tmp_path, cron_db, helper, bot)

    assert bot.documents == []
    assert any("Artifact path is unavailable" in m["text"] for m in bot.messages)
    assert helper.requests[0]["request_context"].session_id is None


@pytest.mark.asyncio
async def test_run_job_reply_sets_allow_sending_without_reply(tmp_path, cron_db):
    helper = FakeHelper()
    bot = FakeBot()

    await _run_session_job(tmp_path, cron_db, helper, bot)

    assert bot.messages[0]["reply_to_message_id"] == 77
    assert bot.messages[0]["allow_sending_without_reply"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["pause", "resume", "remove", "run"])
async def test_group_command_cannot_control_other_users_job(tmp_path, cron_db, action):
    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=-100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=plugin._parse_schedule("daily at 09:30"))
    message = SimpleNamespace(reply_text=AsyncMock())
    await plugin._handle_job_action(action, job["id"], -100, 43, FakeBot(), message)
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["paused"] == 0
    assert not plugin._running_tasks
    assert "not found" in message.reply_text.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_scheduled_delivery_failure_keeps_next_run(tmp_path, cron_db, monkeypatch):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=plugin._parse_schedule("daily at 09:30"))
    await plugin.db_handle.execute("UPDATE agent_cron_jobs SET next_run_at = ? WHERE id = ?", ("2020-01-01T09:30:00", job["id"]))
    monkeypatch.setattr("bot.plugins.agent_cron.send_agent_response", AsyncMock(side_effect=RuntimeError("telegram down")))
    await plugin._run_job(FakeBot(), job["scope"], job["id"])
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "delivery_failed"
    assert stored["next_run_at"] > "2020-01-01T09:30:00"
    assert stored["paused"] == 0
    assert len(helper.requests) == 1
    assert "Completed, reply not delivered" in await plugin._format_jobs(100, 42)

@pytest.mark.asyncio
async def test_old_delivery_failure_does_not_replace_new_run_status(tmp_path, cron_db, monkeypatch):
    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule='daily at 09:30', prompt='p', parsed=plugin._parse_schedule('daily at 09:30'))
    async def fail_after_new_run(*args, **kwargs):
        await plugin.db_handle.execute("UPDATE agent_cron_jobs SET status = 'active', last_finished_at = ? WHERE id = ?", ('2099-01-01T00:00:00.000001', job['id']))
        raise RuntimeError('old delivery failed')
    monkeypatch.setattr('bot.plugins.agent_cron.send_agent_response', fail_after_new_run)
    await plugin._run_job(FakeBot(), job['scope'], job['id'], manual=True)
    stored = await plugin.db_handle.fetch_one('SELECT * FROM agent_cron_jobs WHERE id = ?', (job['id'],))
    assert stored['status'] == 'active'
    assert stored['last_error'] == ''

@pytest.mark.asyncio
async def test_once_delivery_failure_is_visible_and_never_repeats(tmp_path, cron_db, monkeypatch):
    from bot.plugins.hooks import TasksDashboardPayload

    plugin = AgentCronPlugin()
    helper = FakeHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule='in 10 minutes', prompt='p', parsed=plugin._parse_schedule('in 10 minutes'))
    await plugin.db_handle.execute('UPDATE agent_cron_jobs SET next_run_at = ? WHERE id = ?', ('2020-01-01T00:00:00', job['id']))
    monkeypatch.setattr('bot.plugins.agent_cron.send_agent_response', AsyncMock(side_effect=RuntimeError('telegram down')))
    await plugin._run_job(FakeBot(), job['scope'], job['id'])
    stored = await plugin.db_handle.fetch_one('SELECT * FROM agent_cron_jobs WHERE id = ?', (job['id'],))
    assert stored['status'] == 'delivery_failed'
    assert stored['paused'] == 1 and stored['next_run_at'] is None
    await plugin._check_due_jobs(FakeBot())
    assert len(helper.requests) == 1
    assert 'Completed, reply not delivered' in await plugin._format_jobs(100, 42)
    items = await plugin.contribute_prompt_fragment('tasks_dashboard', TasksDashboardPayload(user_id=42, chat_id=100))
    assert items[0].status == 'delivery_failed'


@pytest.mark.asyncio
async def test_scheduled_partial_delivery_keeps_schedule_and_does_not_claim_success(tmp_path, cron_db):
    helper = _SessionHelper(tmp_path, "sess-1")
    helper.get_chat_response = AsyncMock(return_value=({"direct_result": {
        "kind": "final",
        "artifacts": [
            {"kind": "file", "format": "path", "value": str(helper.path.with_name("missing.txt"))},
            {"kind": "file", "format": "path", "value": str(helper.path)},
        ],
    }}, 5))
    bot = _DocBot()
    plugin = AgentCronPlugin()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily at 09:30", prompt="files",
        parsed=plugin._parse_schedule("daily at 09:30"),
    )
    await plugin.db_handle.execute(
        "UPDATE agent_cron_jobs SET next_run_at = ? WHERE id = ?", ("2020-01-01T09:30:00", job["id"])
    )
    await plugin._run_job(bot, job["scope"], job["id"])
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["status"] == "delivery_partial"
    assert stored["next_run_at"] > "2020-01-01T09:30:00"
    assert not stored["paused"]
    assert len(bot.documents) == 1
    assert not any("completed." in message["text"] for message in bot.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize('schedule,manual', [('in 10 minutes', False), ('daily at 09:30', True)])
async def test_slow_delivery_shows_sending_and_preserves_pause(tmp_path, cron_db, monkeypatch, schedule, manual):
    import asyncio
    from bot.i18n import localized_text
    from bot.plugins.hooks import TasksDashboardPayload

    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule=schedule, prompt='p', parsed=plugin._parse_schedule(schedule))
    await plugin.db_handle.execute('UPDATE agent_cron_jobs SET next_run_at = ? WHERE id = ?', ('2020-01-01T00:00:00', job['id']))
    started, release = asyncio.Event(), asyncio.Event()
    async def deliver(*args, **kwargs):
        started.set()
        await release.wait()
    monkeypatch.setattr('bot.plugins.agent_cron.send_agent_response', deliver)
    if not manual:
        now_iso, cutoff, worker = plugin._lease_params()
        await plugin.db_handle.run_sync(plugin._claim_due_jobs_sync, now_iso, cutoff, worker)
    task = asyncio.create_task(plugin._run_job(FakeBot(), job['scope'], job['id'], manual=manual))
    plugin._track_running_task(job['id'], task)
    try:
        await started.wait()
        stored = await plugin.db_handle.fetch_one('SELECT * FROM agent_cron_jobs WHERE id = ?', (job['id'],))
        assert stored['status'] == 'active'
        assert stored['next_run_at'] is None if not manual else stored['next_run_at'] == '2020-01-01T00:00:00'
        assert localized_text('tasks_status_sending', 'en') in await plugin._format_jobs(100, 42)
        items = await plugin.contribute_prompt_fragment('tasks_dashboard', TasksDashboardPayload(user_id=42, chat_id=100))
        assert items[0].status == 'sending'
        await plugin.db_handle.execute('UPDATE agent_cron_jobs SET paused = 1 WHERE id = ?', (job['id'],))
    finally:
        release.set()
        await task
    stored = await plugin.db_handle.fetch_one('SELECT * FROM agent_cron_jobs WHERE id = ?', (job['id'],))
    assert stored['status'] == 'active'
    assert stored['paused'] == 1
    assert stored['locked_at'] is None
    assert plugin._status_text(stored, 'en') != localized_text('tasks_status_sending', 'en')

@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [0, 1, float("inf")])
async def test_automatic_job_checks_owner_budget(tmp_path, cron_db, remaining):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    helper.get_user_remaining_budget = AsyncMock(return_value=remaining)
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="every 1 hour", prompt="check", parsed=plugin._parse_schedule("every 1 hour"))
    await plugin.db_handle.execute("UPDATE agent_cron_jobs SET next_run_at = ? WHERE id = ?", ("2020-01-01T00:00:00", job["id"]))
    await plugin._run_job(FakeBot(), job["scope"], job["id"])
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    helper.get_user_remaining_budget.assert_awaited_once_with(42)
    assert stored["next_run_at"] > "2020-01-01T00:00:00"
    assert bool(helper.requests) == (remaining > 0)
    if remaining == 0:
        assert stored["status"] == "skipped_budget"
        assert "budget" in stored["last_error"]
        await plugin._check_due_jobs(FakeBot())
        assert not plugin._running_tasks


@pytest.mark.asyncio
async def test_completed_once_cannot_resume_but_manual_run_works(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="in 10 minutes", prompt="check", parsed=plugin._parse_schedule("in 10 minutes"))
    await plugin._run_job(FakeBot(), job["scope"], job["id"])
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert plugin._is_completed_once(stored)
    assert plugin._build_cron_keyboard([stored]).inline_keyboard[0][0].text.startswith("1. ")
    assert all("resume" not in button.callback_data for row in plugin._build_cron_keyboard([stored]).inline_keyboard for button in row)
    message = SimpleNamespace(reply_text=AsyncMock())
    await plugin._handle_job_action("resume", job["id"], 100, 42, FakeBot(), message)
    assert "complete" in message.reply_text.await_args.args[0]
    await plugin._run_job(FakeBot(), job["scope"], job["id"], manual=True)
    assert len(helper.requests) == 2

@pytest.mark.asyncio
async def test_old_resume_button_and_dashboard_for_completed_once(tmp_path, cron_db):
    from bot.plugins.hooks import TasksDashboardPayload
    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="in 10 minutes", prompt="check", parsed=plugin._parse_schedule("in 10 minutes"))
    await plugin._run_job(FakeBot(), job["scope"], job["id"])
    query = SimpleNamespace(message=SimpleNamespace(chat_id=100, reply_to_message=None), data=f"cron_ui:resume:{job['id']}", answer=AsyncMock())
    await plugin.handle_cron_callback(SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42)), SimpleNamespace(bot=FakeBot()))
    assert query.answer.await_args.kwargs["show_alert"]
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["paused"] and stored["next_run_at"] is None
    items = await plugin.contribute_prompt_fragment("tasks_dashboard", TasksDashboardPayload(user_id=42, chat_id=100))
    assert all("resume" not in action[1] for action in items[0].actions)


@pytest.mark.asyncio
async def test_budget_calculation_for_admin_and_unlimited_users(tmp_path, monkeypatch):
    from bot.utils import get_remaining_budget_for_user_async
    monkeypatch.chdir(tmp_path)
    config = {"allowed_user_ids": "42", "admin_user_ids": "7", "user_budgets": "0", "budget_period": "monthly", "guest_budget": 0}
    assert await get_remaining_budget_for_user_async(config, {}, 42) == 0
    assert await get_remaining_budget_for_user_async(config, {}, 7) == float("inf")
    config["user_budgets"] = "*"
    assert await get_remaining_budget_for_user_async(config, {}, 42) == float("inf")


@pytest.mark.asyncio
async def test_paused_future_once_can_resume(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="in 10 minutes", prompt="check", parsed=plugin._parse_schedule("in 10 minutes"))
    await plugin.db_handle.execute("UPDATE agent_cron_jobs SET paused = 1 WHERE id = ?", (job["id"],))
    await plugin._handle_job_action("resume", job["id"], 100, 42, FakeBot(), SimpleNamespace(reply_text=AsyncMock()))
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert not stored["paused"] and stored["next_run_at"] == job["next_run_at"]

@pytest.mark.parametrize('text', ['daily at 9:5', 'завтра в 10:7', 'every 1 hour 30 minutes', 'in 5 minutes extra', 'every 1 hourlygarbage'])
def test_schedule_rejects_partially_recognized_input(text):
    assert AgentCronPlugin()._parse_schedule(text) is None


def test_next_run_is_human_readable_in_both_languages():
    from datetime import datetime, timedelta
    plugin = AgentCronPlugin()
    now = datetime.now()
    assert plugin._format_next_run(now.isoformat(), 'en') == f'today {now:%H:%M}'
    tomorrow = now + timedelta(days=1)
    assert plugin._format_next_run(tomorrow.isoformat(), 'ru') == f'завтра {tomorrow:%H:%M}'
    later = now + timedelta(days=2)
    assert plugin._format_next_run(later.isoformat(), 'en') == f'{later:%d.%m.%Y %H:%M}'


@pytest.mark.parametrize('unit', ['min', 'mins', 'minute', 'minutes', 'мин', 'минута', 'минуту', 'минуты', 'минут', 'hour', 'hours', 'час', 'часа', 'часов', 'day', 'days', 'день', 'дня', 'дней'])
def test_schedule_accepts_supported_units(unit):
    assert AgentCronPlugin()._parse_schedule(f'in 2 {unit}') is not None

@pytest.mark.parametrize('text', ['2030-01-01 10:7', '2030-01-01T10:7', '01.01.2030 10:7'])
def test_exact_date_rejects_incomplete_minutes(text):
    assert AgentCronPlugin()._parse_schedule(text) is None


def test_cron_daily_repeats_across_midnight_and_rejects_past(monkeypatch):
    from datetime import datetime
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 1, 23, 59, tzinfo=tz)
    monkeypatch.setattr('bot.plugins.agent_cron.datetime', FrozenDateTime)
    plugin = AgentCronPlugin()
    parsed = plugin._parse_schedule('daily at 00:01')
    assert parsed['next_run_at'] == '2030-01-02T00:01:00'
    plugin._advance_job(parsed)
    assert parsed['next_run_at'] == '2030-01-02T00:01:00'
    assert plugin._parse_creation_schedule('2030-01-01 10:00') is None


@pytest.mark.asyncio
async def test_manual_job_respects_budget_without_advancing(tmp_path, cron_db):
    plugin = AgentCronPlugin()
    helper = FakeHelper()
    helper.get_user_remaining_budget = AsyncMock(return_value=0)
    plugin.initialize(openai=helper, db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="every 1 hour", prompt="check", parsed=plugin._parse_schedule("every 1 hour"))
    await plugin._run_job(FakeBot(), job["scope"], job["id"], manual=True)
    stored = await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],))
    assert stored["next_run_at"] == job["next_run_at"]
    assert stored["status"] == "skipped_budget"
    assert not helper.requests

@pytest.mark.asyncio
async def test_cron_timeout_uses_same_safe_reason_in_notification_and_list(tmp_path, cron_db):
    class FailingHelper(FakeHelper):
        async def get_chat_response(self, **kwargs):
            raise TimeoutError("secret token")

    plugin = AgentCronPlugin()
    plugin.initialize(openai=FailingHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    bot = FakeBot()
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="brief",
                                   parsed=plugin._parse_schedule("daily at 09:30"), reply_to_message_id=77)
    await plugin._run_job(bot, job["scope"], job["id"], manual=True)
    text = await plugin._format_jobs(100, 42)
    notification = str(bot.messages) + str(bot.posts)
    assert "secret token" not in text + notification
    assert "timed out" in text.lower()
    assert "timed out" in notification.lower()

    plugin.openai = FakeHelper()
    await plugin._run_job(bot, job["scope"], job["id"], manual=True)
    text = await plugin._format_jobs(100, 42)
    assert "timed out" not in text.lower()
    assert "Error time" not in text

@pytest.mark.asyncio
@pytest.mark.parametrize("via_button", [False, True])
async def test_removing_running_job_cancels_it_and_notifies(tmp_path, cron_db, via_button):
    import asyncio
    plugin = AgentCronPlugin()
    plugin.initialize(openai=FakeHelper(), db=DbHandle(cron_db), storage_root=str(tmp_path))
    job = await plugin._create_job(chat_id=100, user_id=42, schedule="daily at 09:30", prompt="p", parsed=plugin._parse_schedule("daily at 09:30"))
    started = asyncio.Event()
    async def running():
        started.set()
        await asyncio.Event().wait()
    task = asyncio.create_task(running())
    plugin._track_running_task(job["id"], task)
    await started.wait()
    if via_button:
        query = SimpleNamespace(message=SimpleNamespace(chat_id=100, reply_to_message=None, reply_markup=None), data=f"cron_ui:delete:{job['id']}", answer=AsyncMock(), edit_message_text=AsyncMock())
        await plugin.handle_cron_callback(SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=42)), SimpleNamespace(bot=FakeBot()))
        notice = query.answer.await_args.args[0]
    else:
        message = SimpleNamespace(reply_text=AsyncMock())
        await plugin._handle_job_action("remove", job["id"], 100, 42, FakeBot(), message)
        notice = message.reply_text.await_args.args[0]
    await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert "cancelled" in notice
    assert await plugin.db_handle.fetch_one("SELECT * FROM agent_cron_jobs WHERE id = ?", (job["id"],)) is None
