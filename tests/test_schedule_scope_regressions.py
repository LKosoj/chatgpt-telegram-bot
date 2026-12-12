from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from bot.plugins.agent_cron import AgentCronPlugin
from bot.plugins.reminders import RemindersPlugin


@pytest.mark.asyncio
async def test_reminder_rejects_elapsed_and_current_minute():
    plugin = RemindersPlugin()
    plugin.db_handle = AsyncMock()
    for target in ('2030-01-01 09:59', '2030-01-01 10:00'):
        result = await plugin.execute('set_reminder', None, user_id='42', chat_id='-1',
                                      time=target, current_time='2030-01-01 10:00',
                                      message='x', integration='telegram')
        assert 'error' in result
    plugin.db_handle.execute.assert_not_awaited()
    result = await plugin.execute('set_reminder', None, user_id='42', chat_id='-1',
                                  time='2030-01-01 10:01', current_time='2030-01-01 10:00',
                                  message='x', integration='telegram')
    assert 'direct_result' in result


@pytest.mark.asyncio
@pytest.mark.parametrize('chat,owner,allowed', [('-1', '42', True), ('-2', '42', False), ('42', '42', True), ('-1', '99', False)])
@pytest.mark.parametrize('via_dashboard', [False, True])
async def test_reminder_delete_matches_menu_scope(tmp_path, monkeypatch, chat, owner, allowed, via_dashboard):
    from bot.database import Database
    from bot.plugins.db_handle import DbHandle
    monkeypatch.setenv('DB_PATH', str(tmp_path / 'db.sqlite'))
    Database._reset_singleton()
    db = Database()
    plugin = RemindersPlugin()
    with db.get_connection() as conn:
        for statement in plugin.register_schema():
            conn.execute(statement)
    plugin.db_handle = DbHandle(db)
    await plugin.db_handle.execute("INSERT INTO reminders (id, owner_id, target_chat_id, time, message, integration, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", ('r', '42', '-1', '2030-01-01T10:00:00', 'x', 'telegram', 'pending', '2020-01-01'))
    if via_dashboard:
        from types import SimpleNamespace
        query = SimpleNamespace(data='rem_ui:delete:r', from_user=SimpleNamespace(id=int(owner)), answer=AsyncMock(), edit_message_text=AsyncMock())
        update = SimpleNamespace(callback_query=query, effective_user=query.from_user, effective_chat=SimpleNamespace(id=int(chat)))
        await plugin.handle_rem_ui_callback(update, None)
    else:
        await plugin.execute('delete_reminder', None, user_id=owner, chat_id=chat, reminder_id='r')
    row = await plugin.db_handle.fetch_one('SELECT id FROM reminders WHERE id = ?', ('r',))
    assert (row is None) is allowed
    Database._reset_singleton()


@pytest.mark.asyncio
async def test_cron_rejects_past_creation_but_parses_saved_schedule():
    plugin = AgentCronPlugin()
    plugin._create_job = AsyncMock()
    past = (datetime.now() - timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M')
    assert plugin._parse_schedule(past) is not None
    result = await plugin.execute('create_cron_job', None, schedule=past, prompt='x', chat_id=1, user_id=1)
    assert 'error' in result
    plugin._create_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_cron_command_and_form_reject_past(monkeypatch):
    from types import SimpleNamespace
    from time import time
    plugin = AgentCronPlugin()
    plugin._create_job = AsyncMock()
    past = (datetime.now() - timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M')
    monkeypatch.setattr('bot.plugins.agent_cron.message_text', lambda message: f'add {past} | task')
    message = SimpleNamespace(chat_id=1, message_id=10, text=f'/cron add {past} | task', reply_text=AsyncMock())
    update = SimpleNamespace(effective_message=message, effective_user=SimpleNamespace(id=2), callback_query=None)
    await plugin.handle_cron_command(update, None)
    assert 'future' in message.reply_text.await_args.args[0].lower()
    plugin._pending_cron_add[(1, 2)] = (past, time(), 11)
    message.reply_to_message = SimpleNamespace(message_id=11)
    await plugin.handle_cron_add_prompt(prompt='task', update=update, context=None)
    assert 'future' in message.reply_text.await_args.args[0].lower()
    plugin._create_job.assert_not_awaited()


def test_schedule_translations_are_human_readable():
    from bot.i18n import localized_text
    for lang in ('en', 'ru'):
        for key in ('reminders_usage_set', 'reminders_usage_delete', 'reminders_time_past', 'cron_time_past', 'cron_status_delivery_partial'):
            assert localized_text(key, lang) != key


@pytest.mark.asyncio
async def test_delivery_continues_after_file_error_and_tracks_text(caplog):
    from bot.agent_delivery import send_agent_response
    from unittest.mock import AsyncMock
    from types import SimpleNamespace
    bot = SimpleNamespace(send_document=AsyncMock(side_effect=[RuntimeError('telegram failed'), object()]),
                          send_message=AsyncMock(return_value=object()))
    outcomes = []
    await send_agent_response(bot, chat_id=1, title='Completed', delivery_outcomes=outcomes,
        response={'direct_result': {'kind': 'final', 'text': 'result', 'artifacts': [
            {'kind': 'file', 'format': 'url', 'value': 'https://example.test/1'},
            {'kind': 'file', 'format': 'url', 'value': 'https://example.test/2'},
        ]}})
    assert outcomes == [False, True, True]
    assert bot.send_message.await_args.kwargs['text'] == 'result'
    assert 'telegram failed' in caplog.text


@pytest.mark.asyncio
async def test_delivery_all_missing_files_are_failed(tmp_path):
    from bot.agent_delivery import send_agent_response
    from types import SimpleNamespace
    bot = SimpleNamespace(send_message=AsyncMock(return_value=object()))
    outcomes = []
    await send_agent_response(bot, chat_id=1, title='Completed', delivery_outcomes=outcomes,
        response={'direct_result': {'kind': 'final', 'artifacts': [
            {'kind': 'file', 'format': 'path', 'value': str(tmp_path / 'missing')},
        ]}})
    assert outcomes == [False]
    assert all('Completed' not in call.kwargs['text'] for call in bot.send_message.await_args_list)
