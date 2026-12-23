"""Адаптер Telegram против поддельного сервера Bot API на localhost (настоящий HTTP)."""
import asyncio
import io
import json

import pytest
import telegram
from aiohttp import web

from bot.messengers import (
    Application, BadRequest, BotClient, BotCommand, Button, CallbackQueryHandler, ChatMember, CommandHandler,
    CommandScope, Forbidden, ForceReply, InaccessibleMessage, InlineArticle, Keyboard, Message, MessengerError,
    NetworkError,
    RetryAfter, TextEntity, TimedOut, UploadFile, User, load_messenger,
)
from bot.messengers import telegram as adapter

TOKEN = '123:test'
BOT_USER = {'id': 123, 'is_bot': True, 'first_name': 'Bot', 'username': 'TestBot'}
PERSON = {'id': 7, 'is_bot': False, 'first_name': 'Ann', 'last_name': 'Lee', 'username': 'ann', 'language_code': 'ru'}
PRIVATE = {'id': 7, 'type': 'private', 'first_name': 'Ann'}
GROUP = {'id': -100, 'type': 'supergroup', 'title': 'Team'}
KEYBOARD = Keyboard([[Button('Да', callback_data='yes'), Button('Сайт', url='https://example.com/')]])


def _message(message_id=10, chat=PRIVATE, **fields):
    return {'message_id': message_id, 'date': 1700000000, 'chat': chat, 'from': PERSON, **fields}


class FakeBotApi:
    def __init__(self):
        self.calls = []  # (method, fields, files)
        self.updates = []
        self.failures = {}  # method -> (код, описание, parameters)
        self.delays = {}
        self.results = {}
        self.file_path = None
        self.next_id = 100

    async def handle(self, request):
        method = request.match_info['method']
        fields, files = {}, {}
        for key, value in (await request.post()).items():
            if isinstance(value, web.FileField):
                files[key] = (value.filename, value.file.read())
            else:
                fields[key] = value
        self.calls.append((method, fields, files))
        await asyncio.sleep(self.delays.get(method, 0))
        if method in self.failures:
            code, description, parameters = self.failures[method]
            body = {'ok': False, 'error_code': code, 'description': description}
            if parameters:
                body['parameters'] = parameters
            return web.json_response(body, status=code)
        return web.json_response({'ok': True, 'result': await self.result(method, fields)})

    async def result(self, method, fields):
        if method in self.results:
            return self.results[method]
        if method == 'getMe':
            return BOT_USER
        if method == 'getUpdates':
            offset = int(fields.get('offset', 0))
            pending = [u for u in self.updates if u['update_id'] >= offset]
            if not pending:
                await asyncio.sleep(0.05)
            return pending
        if method == 'getFile':
            return {'file_id': 'f1', 'file_unique_id': 'u1', 'file_size': 7, 'file_path': self.file_path}
        if method.startswith(('send', 'edit')) and method not in ('sendChatAction', 'sendRichMessageDraft'):
            if 'inline_message_id' in fields:
                return True
            self.next_id += 1
            chat_id = int(fields.get('chat_id', 7))
            return {'message_id': int(fields.get('message_id', self.next_id)), 'date': 1700000000,
                    'chat': {'id': chat_id, 'type': 'private'}, 'from': BOT_USER, 'text': fields.get('text', '')}
        return True

    def fields(self, method):
        return [fields for name, fields, _ in self.calls if name == method]

    def last(self, method):
        return [(fields, files) for name, fields, files in self.calls if name == method][-1]


@pytest.fixture
async def api(monkeypatch):
    for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    fake = FakeBotApi()
    app = web.Application(client_max_size=10 * 1024 * 1024)
    app.router.add_post('/bot{token}/{method}', fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    fake.url = f'http://127.0.0.1:{runner.addresses[0][1]}/bot'
    yield fake
    await runner.cleanup()


def _config(api, **extra):
    return {'token': TOKEN, 'telegram_local_mode': True, 'telegram_base_url': api.url, 'proxy': None, **extra}


@pytest.fixture
async def messenger(api):
    result = load_messenger('telegram', _config(api))
    await result.connect()
    yield result
    await result.close()


@pytest.fixture
def client(messenger):
    return BotClient(messenger)


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110 - ждём внешний сервер, события нет
            await asyncio.sleep(0.01)


async def _receive(messenger, api, *updates):
    """Отдаёт обновления через настоящий polling и возвращает то, что дошло до ядра."""
    api.updates = [{'update_id': number, **update} for number, update in enumerate(updates, 1)]
    received = []

    async def dispatch(update):
        received.append(update)

    await messenger.listen(dispatch)
    await _until(lambda: any(int(f.get('offset', 0)) > len(updates) for f in api.fields('getUpdates')))
    await messenger.stop_listening()
    return received


async def test_lifecycle(api):
    messenger = load_messenger('telegram', _config(api))
    await messenger.connect()
    assert messenger.me == User(123, 'Bot', username='TestBot', is_bot=True)

    await _receive(messenger, api, {'message': _message(text='привет')})

    # Последний запрос при остановке подтверждает offset; фильтр видов обновлений не меняем
    assert api.fields('getUpdates')[-1]['offset'] == '2'
    assert all('allowed_updates' not in fields for fields in api.fields('getUpdates'))
    assert api.fields('deleteWebhook')
    await messenger.close()
    await messenger.close()


async def test_close_after_failed_connect(api):
    api.failures['getMe'] = (401, 'Unauthorized', None)
    messenger = load_messenger('telegram', _config(api))
    with pytest.raises(MessengerError):
        await messenger.connect()
    requests = messenger._app.bot._request

    await messenger.close()
    await messenger.close()
    await messenger.stop_listening()

    assert all(request._client.is_closed for request in requests)


async def test_close_without_connect():
    await load_messenger('telegram', {'token': TOKEN}).close()


async def test_round_trip_through_application(api):
    messenger = load_messenger('telegram', _config(api))
    application = Application(messenger)
    seen = []

    async def ask(update, context):
        seen.append(context.args)
        await update.message.reply_text('Выбирай', reply_markup=KEYBOARD)

    async def press(update, context):
        await update.callback_query.answer('ок')
        await update.callback_query.edit_message_text('Готово')

    application.add_handler(CommandHandler('ask', ask))
    application.add_handler(CallbackQueryHandler(press))
    command = _message(text='/ask@TestBot a b', entities=[{'type': 'bot_command', 'offset': 0, 'length': 12}])
    api.updates = [{'update_id': 1, 'message': command}]

    await messenger.connect()
    try:
        await messenger.listen(application._dispatch)
        await _until(lambda: api.fields('sendMessage'))
        api.updates.append({'update_id': 2, 'callback_query': {
            'id': 'cb1', 'from': PERSON, 'chat_instance': 'x', 'data': 'yes', 'message': _message(101, text='Выбирай'),
        }})
        await _until(lambda: api.fields('editMessageText'))
    finally:
        await messenger.close()

    assert seen == [['a', 'b']]
    sent = api.fields('sendMessage')[0]
    assert sent['text'] == 'Выбирай' and sent['chat_id'] == '7'
    assert json.loads(sent['reply_markup']) == {'inline_keyboard': [[
        {'text': 'Да', 'callback_data': 'yes'}, {'text': 'Сайт', 'url': 'https://example.com/'},
    ]]}
    assert api.fields('answerCallbackQuery') == [{'callback_query_id': 'cb1', 'text': 'ок'}]
    assert api.fields('editMessageText')[0]['message_id'] == '101'


async def test_incoming_conversion(api, messenger):
    def file(name, **extra):
        return {'file_id': name, 'file_unique_id': f'u-{name}', **extra}

    topic = _message(1, GROUP, text='@ann 🙂 /x', message_thread_id=5, is_topic_message=True,
                     entities=[{'type': 'text_mention', 'offset': 0, 'length': 4, 'user': PERSON},
                               {'type': 'bot_command', 'offset': 8, 'length': 2}],
                     reply_to_message=_message(2, GROUP, text='раньше'),
                     quote={'text': 'ран', 'position': 0})
    photo = _message(3, caption='/cmd подпись', media_group_id='album', via_bot=BOT_USER,
                     caption_entities=[{'type': 'bot_command', 'offset': 0, 'length': 4}],
                     photo=[file('small', width=1, height=1), file('big', width=9, height=9, file_size=5)])
    gif = _message(4, animation=file('gif', width=1, height=1, duration=2),
                   document=file('gif', file_name='a.mp4', mime_type='video/mp4'),
                   forward_origin={'type': 'hidden_user', 'date': 1700000000, 'sender_user_name': 'x'},
                   reply_markup={'inline_keyboard': [[{'text': 'Да', 'callback_data': 'yes'}]]})
    old = {'id': 'cb', 'from': PERSON, 'chat_instance': 'x', 'data': 'd',
           'message': {'message_id': 6, 'date': 0, 'chat': GROUP}}
    inline = {'id': 'iq', 'from': PERSON, 'query': 'что', 'offset': '', 'chat_type': 'sender'}

    received = await _receive(
        messenger, api, {'message': topic}, {'edited_message': photo}, {'message': gif}, {'callback_query': old},
        {'inline_query': inline}, {'channel_post': _message(7, {'id': -200, 'type': 'channel'}, text='пост')},
        {'message': _message(8, text='последнее')},
    )

    assert [u.update_id for u in received] == [1, 2, 3, 4, 5, 7]  # публикация в канале не передаётся
    first = received[0].message
    assert (first.chat.type, first.chat.title, first.message_thread_id, first.is_topic_message) == (
        'supergroup', 'Team', 5, True)
    assert first.from_user.name == '@ann' and first.from_user.language_code == 'ru'
    assert first.date.timestamp() == 1700000000
    assert first.entities[0].user.id == 7
    assert first.parse_entities(['bot_command']) == {TextEntity('bot_command', 8, 2): '/x'}
    assert first.reply_to_message.text == 'раньше' and first.quote == 'ран' and first.forward_origin is None
    second = received[1].edited_message
    assert second.entities == () and second.caption_entities == (TextEntity('bot_command', 0, 4),)
    assert [p.file_id for p in second.photo] == ['small', 'big'] and second.photo[-1].file_size == 5
    assert second.media_group_id == 'album' and second.via_bot.username == 'TestBot'
    third = received[2].message
    assert third.effective_attachment is third.animation and third.document.mime_type == 'video/mp4'
    assert third.forward_origin and third.reply_markup == Keyboard([[Button('Да', callback_data='yes')]])
    assert first.is_accessible
    # date=0 библиотека отдаёт обычным Message, но с is_accessible=False
    pressed = received[3]
    assert not pressed.callback_query.message.is_accessible
    assert type(pressed.callback_query.message) is Message and pressed.effective_message.message_id == 6
    assert (received[4].inline_query.query, received[4].inline_query.chat_type) == ('что', 'sender')


def test_inaccessible_message_only_by_class():
    chat = telegram.Chat(-100, 'supergroup')
    query = telegram.CallbackQuery('cb', telegram.User(7, 'Ann', False), 'x',
                                   message=telegram.InaccessibleMessage(chat, 6))

    converted = adapter._update(telegram.Update(1, callback_query=query))

    assert converted.callback_query.message == InaccessibleMessage(converted.effective_chat, 6)
    assert converted.effective_message is None and converted.effective_chat.id == -100


@pytest.mark.parametrize('kind', ['photo', 'document', 'audio', 'voice', 'video', 'animation'])
async def test_send_media_kinds(api, client, kind):
    await getattr(client, f'send_{kind}')(7, b'data', caption='подпись', filename='a.bin', parse_mode='HTML')

    fields, files = api.last(f'send{kind.capitalize()}')
    assert fields['caption'] == 'подпись' and fields['parse_mode'] == 'HTML'
    assert list(files.values()) == [('a.bin', b'data')]


async def test_send_file_sources(api, client, tmp_path):
    path = tmp_path / 'report.txt'
    path.write_bytes(b'content')

    with path.open('rb') as handle:
        await client.send_document(7, handle)
    assert list(api.last('sendDocument')[1].values()) == [('report.txt', b'content')]
    await client.send_document(7, io.BytesIO(b'mem'), filename='m.txt')
    assert list(api.last('sendDocument')[1].values()) == [('m.txt', b'mem')]
    await client.send_document(7, UploadFile(b'up', 'u.txt'))
    assert list(api.last('sendDocument')[1].values()) == [('u.txt', b'up')]
    for source in (path, str(path)):
        await client.send_document(7, source)
        assert api.last('sendDocument') == ({'chat_id': '7', 'document': path.as_uri()}, {})
    for source in ('https://example.com/a.pdf', 'AgACfileid'):
        await client.send_document(7, source)
        assert api.last('sendDocument') == ({'chat_id': '7', 'document': source}, {})


async def test_get_file_and_download(api, client, tmp_path):
    source = tmp_path / 'stored.bin'
    source.write_bytes(b'content')
    api.file_path = str(source)  # только абсолютный путь: относительный ушёл бы на api.telegram.org

    remote = await client.get_file('f1')

    assert (remote.file_id, remote.file_size) == ('f1', 7)
    assert await remote.download_as_bytearray() == bytearray(b'content')
    target = tmp_path / 'copy.bin'
    assert await remote.download_to_drive(target) == target
    assert target.read_bytes() == b'content'


async def test_allow_sending_without_reply(api, client):
    await client.send_message(7, 'x', reply_to_message_id=5)
    await client.send_rich(7, '**x**', reply_to_message_id=5, allow_sending_without_reply=True)

    for method in ('sendMessage', 'sendRichMessage'):
        reply = json.loads(api.last(method)[0]['reply_parameters'])
        assert reply == {'message_id': 5, 'allow_sending_without_reply': True}


async def test_send_message_options(api, client):
    entities = [TextEntity('bold', 0, 1), TextEntity('text_mention', 2, 1, user={'id': 7, 'is_bot': False,
                                                                                 'first_name': 'Ann'})]

    message = await client.send_message(
        '7', 'a b', entities=entities, disable_web_page_preview=True, message_thread_id=3,
        reply_markup=ForceReply(selective=True), api_kwargs={'custom': 'yes'},
    )

    fields = api.last('sendMessage')[0]
    assert [e['type'] for e in json.loads(fields['entities'])] == ['bold', 'text_mention']
    assert json.loads(fields['link_preview_options']) == {'is_disabled': True}
    assert json.loads(fields['reply_markup']) == {'force_reply': True, 'selective': True}
    assert fields['message_thread_id'] == '3' and fields['custom'] == 'yes' and 'parse_mode' not in fields
    assert message.chat_id == 7 and message.text == 'a b'


async def test_send_rich_and_draft(api, client):
    api.results['sendRichMessage'] = {
        'message_id': 99, 'date': 0, 'chat': {'id': 7, 'type': 'private'}, 'rich_message': {'blocks': []},
    }

    message = await client.send_rich(7, '**x**', message_thread_id=4, reply_markup=KEYBOARD, is_rtl=True,
                                     skip_entity_detection=False, api_kwargs={'allow_paid_broadcast': False})
    await client.send_rich_draft(7, 55, '_y_', message_thread_id=4)

    assert (message.message_id, message.chat_id) == (99, 7)
    fields = api.last('sendRichMessage')[0]
    assert json.loads(fields['rich_message']) == {
        'markdown': '**x**', 'is_rtl': True, 'skip_entity_detection': False}
    assert json.loads(fields['reply_markup'])['inline_keyboard'][0][0] == {'text': 'Да', 'callback_data': 'yes'}
    assert fields['message_thread_id'] == '4' and fields['allow_paid_broadcast'] == 'false'
    draft = api.last('sendRichMessageDraft')[0]
    assert (draft['chat_id'], draft['draft_id'], draft['message_thread_id']) == ('7', '55', '4')
    assert json.loads(draft['rich_message']) == {'markdown': '_y_'}


async def test_edit_delete_and_actions(api, client):
    edited = await client.edit_message_text('новый', chat_id=7, message_id=5, parse_mode='HTML')
    assert (edited.message_id, edited.text) == (5, 'новый')
    assert await client.edit_message_text('в inline', inline_message_id='abc') is True
    assert api.last('editMessageText')[0] == {'inline_message_id': 'abc', 'text': 'в inline'}
    await client.edit_message_caption(chat_id=7, message_id=5, caption='c')
    assert api.last('editMessageCaption')[0]['caption'] == 'c'
    # Без текста и подписи меняется только клавиатура; None убирает кнопки
    await client.edit_message_reply_markup(chat_id=7, message_id=5, reply_markup=KEYBOARD)
    assert set(api.last('editMessageReplyMarkup')[0]) == {'chat_id', 'message_id', 'reply_markup'}
    await client.edit_message_reply_markup(chat_id=7, message_id=5)
    assert set(api.last('editMessageReplyMarkup')[0]) == {'chat_id', 'message_id'}

    await client.delete_message(7, 5)
    assert api.last('deleteMessage')[0] == {'chat_id': '7', 'message_id': '5'}
    await client.send_chat_action(7, 'typing', 3)
    assert api.last('sendChatAction')[0] == {'chat_id': '7', 'action': 'typing', 'message_thread_id': '3'}
    assert await client.set_message_reaction(7, 5, '👍') is True
    assert json.loads(api.last('setMessageReaction')[0]['reaction']) == [{'type': 'emoji', 'emoji': '👍'}]
    await client.answer_inline_query(
        'iq', [InlineArticle('1', 'Заголовок', 'Текст', description='d', reply_markup=KEYBOARD)], cache_time=0)
    fields = api.last('answerInlineQuery')[0]
    assert fields['cache_time'] == '0'
    article = json.loads(fields['results'])[0]
    assert article['input_message_content'] == {'message_text': 'Текст'}
    assert (article['type'], article['title'], article['description']) == ('article', 'Заголовок', 'd')


async def test_commands_and_chat_member(api, client):
    api.results['getMyCommands'] = [{'command': 'help', 'description': 'Помощь'}]
    commands = [BotCommand('help', 'Помощь')]

    assert await client.get_my_commands(scope=CommandScope.ALL_GROUPS, language_code='ru') == tuple(commands)
    await client.set_my_commands(commands, scope=CommandScope.ALL_GROUPS, language_code='ru', read_timeout=30)
    for method in ('getMyCommands', 'setMyCommands'):
        fields = api.last(method)[0]
        assert json.loads(fields['scope']) == {'type': 'all_group_chats'} and fields['language_code'] == 'ru'
    await client.get_my_commands()
    assert api.last('getMyCommands')[0] == {}

    api.results['getChatMember'] = {'status': 'member', 'user': PERSON}
    member = await client.get_chat_member(-100, 7)
    assert member == ChatMember('member', User(7, 'Ann', 'Lee', 'ann', language_code='ru'))


@pytest.mark.parametrize(('failure', 'error', 'text'), [
    ((400, 'Bad Request: message is not modified', None), BadRequest, 'Message is not modified'),
    ((403, 'Forbidden: bot was blocked by the user', None), Forbidden, 'Forbidden: bot was blocked by the user'),
    ((429, 'Too Many Requests', {'retry_after': 7}), RetryAfter, 'Flood control exceeded. Retry in 7 seconds'),
    ((409, 'Conflict: terminated by other getUpdates request', None), MessengerError,
     'Conflict: terminated by other getUpdates request'),
    ((502, 'Bad Gateway', None), NetworkError, 'Bad Gateway'),
])
async def test_errors(api, client, failure, error, text):
    api.failures['sendMessage'] = failure

    with pytest.raises(error) as caught:
        await client.send_message(7, 'x')

    assert type(caught.value) is error
    assert caught.value.message == text
    if error is RetryAfter:
        retry_after = caught.value.retry_after
        assert getattr(retry_after, 'total_seconds', lambda: retry_after)() == 7


async def test_timeout_keeps_cause(api, client):
    api.delays['sendMessage'] = 0.5

    with pytest.raises(TimedOut) as caught:
        await client.send_message(7, 'x', read_timeout=0.05)

    assert type(caught.value.__cause__).__name__ == 'ReadTimeout'


class _Builder:
    def __init__(self):
        self.calls = {}

    def __getattr__(self, name):
        def record(*args):
            if name == 'build':
                return self
            self.calls.setdefault(name, []).append(args[0])
            return self
        return record


@pytest.mark.parametrize(('config', 'local_mode', 'base_url', 'proxy'), [
    ({}, True, ['http://localhost:8081/bot'], None),
    ({'telegram_local_mode': True, 'telegram_base_url': 'http://telegram-api.local/bot'},
     True, ['http://telegram-api.local/bot'], None),
    ({'telegram_local_mode': False, 'telegram_base_url': 'http://telegram-api.local/bot'}, False, None, None),
    ({'proxy': 'http://proxy.local:8080'}, True, ['http://localhost:8081/bot'], ['http://proxy.local:8080']),
])
def test_builder_settings(monkeypatch, config, local_mode, base_url, proxy):
    builder = _Builder()
    monkeypatch.setattr(adapter, 'ApplicationBuilder', lambda: builder)

    adapter.create_messenger({'token': 'telegram-token', **config})._build()

    assert builder.calls['token'] == ['telegram-token']
    assert builder.calls['concurrent_updates'] == [True]
    assert builder.calls['defaults'][0].allow_sending_without_reply is True
    assert builder.calls['local_mode'] == [local_mode]
    assert builder.calls.get('base_url') == base_url
    assert builder.calls.get('proxy') == proxy
    assert builder.calls.get('get_updates_proxy') == proxy


async def test_close_runs_bot_shutdown_and_clears_app_on_error():
    calls = []

    class FakeBot:
        async def shutdown(self):
            calls.append('bot.shutdown')

    class FakeApp:
        updater = None
        running = False
        bot = FakeBot()

        async def shutdown(self):
            calls.append('app.shutdown')
            raise telegram.error.NetworkError('boom')

    messenger = adapter.create_messenger({'token': TOKEN})
    messenger._app = FakeApp()

    with pytest.raises(NetworkError):
        await messenger.close()

    assert calls == ['app.shutdown', 'bot.shutdown']
    assert messenger._app is None
    await messenger.close()  # повторный вызов безопасен


def test_waits_a_minute_for_telegram_reply():
    app = adapter.TelegramMessenger({'token': TOKEN})._build()

    assert app.bot.request.read_timeout == 60
