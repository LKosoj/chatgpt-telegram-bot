import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.database import Database
from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.db_handle import DbHandle
from bot.request_context import RequestContext

CTX = RequestContext(chat_id=100, user_id=42, message_id=555)
ARGS = {"schedule": "daily at 09:00", "prompt": "Check the ticket price.", "reason": "The price changes."}


class Bot:
    def __init__(self, error=None):
        self.sent = []
        self.error = error

    async def send_message(self, **kwargs):
        if self.error:
            raise self.error
        self.sent.append(kwargs)


@pytest.fixture()
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.delenv("AGENT_CRON_SUGGESTIONS_ENABLED", raising=False)
    Database._reset_singleton()
    db = Database()
    with db.get_connection() as conn:
        for stmt in AgentCronPlugin().register_schema():
            conn.execute(stmt)
    yield make_plugin(db, tmp_path)
    Database._reset_singleton()


def make_plugin(db, tmp_path):
    result = AgentCronPlugin()
    result.initialize(db=DbHandle(db), storage_root=str(tmp_path))
    return result


async def suggest(plugin, bot=None, ctx=CTX, **overrides):
    helper = SimpleNamespace(bot=bot or Bot())
    return await plugin.execute("suggest_cron_job", helper, request_context=ctx, **{**ARGS, **overrides})


async def press(plugin, action, user_id=42, suggestion_id=None):
    if suggestion_id is None:
        row = await plugin.db_handle.fetch_one("SELECT id FROM agent_cron_suggestions ORDER BY rowid DESC")
        suggestion_id = row["id"]
    query = SimpleNamespace(
        message=SimpleNamespace(chat_id=100, reply_to_message=None),
        data=f"cron_ui:sg:{action}:{suggestion_id}",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=user_id))
    await plugin.handle_cron_callback(update, SimpleNamespace())
    return query


async def rows(plugin, table="agent_cron_suggestions"):
    return await plugin.db_handle.fetch_all(f"SELECT * FROM {table} ORDER BY rowid")


async def age(plugin, delta):
    past = (datetime.now() - delta).isoformat(timespec="seconds")
    await plugin.db_handle.execute(
        "UPDATE agent_cron_suggestions SET created_at = ?, "
        "decided_at = CASE WHEN decided_at IS NULL THEN NULL ELSE ? END",
        (past, past),
    )


@pytest.mark.asyncio
async def test_card_is_sent_and_nothing_is_scheduled(plugin):
    bot = Bot()
    result = await suggest(plugin, bot, prompt="Check *price*_now [x](y)")

    assert result["success"] and "direct_result" not in result
    card = bot.sent[0]
    assert card["chat_id"] == 100 and card["reply_to_message_id"] == 555
    assert "parse_mode" not in card
    assert "Check *price*_now [x](y)" in card["text"] and "The price changes." in card["text"]
    data = [button.callback_data for row in card["reply_markup"].inline_keyboard for button in row]
    assert [value.split(":")[2] for value in data] == ["y", "n", "x"]
    assert all(len(value.encode()) <= 64 for value in data)
    assert await rows(plugin, "agent_cron_jobs") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("send failed"), asyncio.CancelledError()])
async def test_failed_send_leaves_no_open_suggestion(plugin, error):
    with pytest.raises(type(error)):
        await suggest(plugin, Bot(error))
    assert await rows(plugin) == []


@pytest.mark.asyncio
async def test_cancel_during_insert_leaves_no_open_suggestion(plugin, monkeypatch):
    fetch_one = plugin.db_handle.fetch_one

    async def cancelled_after_commit(sql, params=()):
        # DbHandle при отмене дожидается записи и только потом отдаёт CancelledError
        result = await fetch_one(sql, params)
        if sql.startswith("INSERT INTO agent_cron_suggestions"):
            raise asyncio.CancelledError
        return result

    monkeypatch.setattr(plugin.db_handle, "fetch_one", cancelled_after_commit)
    with pytest.raises(asyncio.CancelledError):
        await suggest(plugin)
    assert await rows(plugin) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("ctx", [
    None,
    RequestContext(chat_id=100, user_id=42, autonomous=True),
    RequestContext(chat_id=100, user_id=42, background=True),
])
async def test_only_live_conversation_may_suggest(plugin, ctx):
    bot = Bot()
    result = await suggest(plugin, bot, ctx=ctx)
    assert result["success"] is False
    assert bot.sent == [] and await rows(plugin) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [
    {"schedule": "sometimes"}, {"schedule": "01.01.2000 09:00"}, {"prompt": ""}, {"reason": " "},
    {"prompt": "x" * 1001}, {"reason": "x" * 301},
])
async def test_bad_arguments_are_refused(plugin, overrides):
    assert (await suggest(plugin, **overrides))["success"] is False
    assert await rows(plugin) == []


@pytest.mark.asyncio
async def test_disabled_by_env(plugin, monkeypatch):
    assert "suggest_cron_job" in [spec["name"] for spec in plugin.get_spec()]
    monkeypatch.setenv("AGENT_CRON_SUGGESTIONS_ENABLED", "false")
    assert [spec["name"] for spec in plugin.get_spec()] == ["create_cron_job"]
    assert (await suggest(plugin))["success"] is False


@pytest.mark.asyncio
async def test_one_open_suggestion_per_chat_even_in_parallel(plugin):
    bot = Bot()
    results = await asyncio.gather(suggest(plugin, bot), suggest(plugin, bot, prompt="Other task"))
    assert sorted(result["success"] for result in results) == [False, True]
    assert len(bot.sent) == 1 and len(await rows(plugin)) == 1


@pytest.mark.asyncio
async def test_ignored_card_stops_blocking_but_is_not_repeated_for_30_days(plugin):
    await suggest(plugin)
    await age(plugin, timedelta(hours=25))

    assert (await suggest(plugin))["success"] is False
    assert (await rows(plugin))[0]["status"] == "expired"
    # Без явного отказа паузы нет: другое предложение проходит сразу
    assert (await suggest(plugin, prompt="Other task"))["success"]

    await press(plugin, "n")
    await age(plugin, timedelta(days=31))
    assert (await suggest(plugin))["success"]


@pytest.mark.asyncio
async def test_decline_pauses_for_a_day_and_blocks_same_task_for_30_days(plugin):
    await suggest(plugin)
    query = await press(plugin, "n")
    query.edit_message_text.assert_awaited_once()

    assert (await suggest(plugin, prompt="Rephrased task"))["success"] is False
    await age(plugin, timedelta(days=2))
    # То же расписание другими словами и тот же текст с другой пунктуацией — то же предложение
    assert (await suggest(plugin, schedule="ежедневно в 9", prompt="check the ticket price!"))["success"] is False
    assert (await suggest(plugin, prompt="Rephrased task"))["success"]


@pytest.mark.asyncio
async def test_existing_job_is_not_suggested(plugin):
    await plugin._create_job(
        chat_id=100, user_id=42, schedule="daily 9", prompt="check the ticket price",
        parsed=plugin._parse_schedule("daily 9"),
    )
    assert (await suggest(plugin))["success"] is False


@pytest.mark.asyncio
async def test_accept_after_restart_creates_exactly_one_job(plugin, tmp_path):
    await suggest(plugin)
    restarted = make_plugin(plugin.db_handle.database, tmp_path)

    first, second = await asyncio.gather(press(restarted, "y"), press(restarted, "y"))
    third = await press(restarted, "y")

    jobs = await rows(restarted, "agent_cron_jobs")
    assert len(jobs) == 1
    assert (jobs[0]["user_id"], jobs[0]["prompt"], jobs[0]["reply_to_message_id"]) == (42, ARGS["prompt"], 555)
    assert jobs[0]["schedule_type"] == "daily"
    assert sum(query.edit_message_text.await_count for query in (first, second, third)) == 1
    assert third.answer.await_args.kwargs["show_alert"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["y", "n", "x"])
async def test_other_user_cannot_decide(plugin, action):
    await suggest(plugin)
    query = await press(plugin, action, user_id=7)

    assert query.answer.await_args.kwargs["show_alert"]
    query.edit_message_text.assert_not_awaited()
    assert (await rows(plugin))[0]["status"] == "pending"
    assert await rows(plugin, "agent_cron_jobs") == []
    assert await rows(plugin, "agent_cron_suggestion_optout") == []


@pytest.mark.asyncio
async def test_relative_time_is_fixed_when_suggested(plugin):
    await suggest(plugin, schedule="tomorrow 09:00")
    stored = (await rows(plugin))[0]["schedule"]
    assert stored == (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d 09:00")


@pytest.mark.asyncio
async def test_time_passed_before_press(plugin):
    await suggest(plugin, schedule="in 10 minutes")
    await plugin.db_handle.execute("UPDATE agent_cron_suggestions SET schedule = '2000-01-01 09:00'")

    query = await press(plugin, "y")

    query.edit_message_text.assert_awaited_once()
    assert await rows(plugin, "agent_cron_jobs") == []
    assert (await rows(plugin))[0]["status"] == "expired"


@pytest.mark.asyncio
async def test_failed_job_insert_keeps_suggestion_open(plugin, monkeypatch):
    await suggest(plugin)
    monkeypatch.setattr(plugin, "_create_job", AsyncMock(side_effect=RuntimeError("insert failed")))

    with pytest.raises(RuntimeError):
        await press(plugin, "y")

    assert (await rows(plugin))[0]["status"] == "pending"


async def command(plugin, text):
    message = SimpleNamespace(chat_id=100, text=f"/cron {text}", reply_text=AsyncMock())
    update = SimpleNamespace(effective_message=message, effective_user=SimpleNamespace(id=42), callback_query=None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("bot.plugins.agent_cron.message_text", lambda _message: text)
        await plugin.handle_cron_command(update, SimpleNamespace())


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["button", "command", "plain_decline"])
async def test_turning_suggestions_on_lifts_pause_but_not_repeat_ban(plugin, stop):
    await suggest(plugin)
    if stop == "button":
        await press(plugin, "x")
    elif stop == "command":
        await command(plugin, "suggestions off")
    else:
        await press(plugin, "n")
    if stop != "plain_decline":
        assert (await suggest(plugin, prompt="Other task"))["success"] is False
        assert len(await rows(plugin, "agent_cron_suggestion_optout")) == 1

    await command(plugin, "suggestions on")

    assert (await suggest(plugin))["success"] is False
    assert (await suggest(plugin, prompt="Other task"))["success"]
