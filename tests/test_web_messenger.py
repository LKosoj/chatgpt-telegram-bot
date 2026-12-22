"""Бот без Telegram: настоящий Application слоя поверх SimpleMessenger и веб-чата, без внешней сети."""
import asyncio
import os
import socket
import subprocess
import sys
from pathlib import Path

import aiohttp
import pytest

from bot.config import missing_required_env
from bot.messengers import (
    Application, BadRequest, Button, CallbackQueryHandler, CommandHandler, ForceReply, Keyboard, MediaContent,
    MessageHandler, NetworkError, OutgoingMessage, TextEntity, UploadFile, filters, load_messenger,
)
from bot.messengers.simple import SimpleMessenger
from bot.messengers.web import WebMessenger, _safe_html, parse_users

USER = 12345
PASSWORD = 'correct-horse-battery'


class MinimalMessenger(SimpleMessenger):
    """Умеет только обязательное — остальное бот должен пережить."""

    def __init__(self):
        super().__init__()
        self.sent = []
        self.edited = []
        self.stopped = False

    async def start(self, inbox):
        self.inbox = inbox

    async def stop(self):
        self.stopped = True

    async def show(self, message):
        self.sent.append(message)

    async def update(self, message):
        self.edited.append(message)


async def _listen(app):
    await app.messenger.connect()
    await app.messenger.listen(lambda update: _schedule(app, update))


async def _schedule(app, update):
    app.create_task(app.process_update(update), update=update)


@pytest.fixture()
async def simple_app(tmp_path, monkeypatch):
    monkeypatch.setenv('BOT_DATA_DIR', str(tmp_path))
    messenger = MinimalMessenger()
    app = Application(messenger)
    await messenger.connect()
    yield app, messenger
    await messenger.stop_listening()
    await messenger.close()
    assert messenger.stopped


async def _until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError('condition was not met in 5 seconds')


async def test_command_button_and_edit_round_trip(simple_app):
    app, messenger = simple_app
    markup = Keyboard([[Button('Да', callback_data='yes')]])

    async def ask(update, context):
        await update.message.reply_text('Точно?', reply_markup=markup)

    async def pressed(update, context):
        await update.callback_query.answer('ок')
        await update.callback_query.edit_message_text(f'Нажато {update.callback_query.data}')

    app.add_handler(CommandHandler('ask', ask))
    app.add_handler(CallbackQueryHandler(pressed))
    await _listen(app)
    await messenger.inbox.receive(USER, 'Имя', '/ask')
    await _until(lambda: messenger.sent)
    question = messenger.sent[0]
    assert (question.chat_id, question.text, question.buttons[0][0].callback_data) == (USER, 'Точно?', 'yes')

    assert not await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'подделка')
    assert not await messenger.inbox.press_button(777, 'Чужой', question.message_id, 'yes')
    assert await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'yes')
    await _until(lambda: messenger.edited)
    assert messenger.edited[0].message_id == question.message_id
    assert messenger.edited[0].text == 'Нажато yes'
    # После правки кнопок больше нет
    assert not await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'yes')


async def test_answer_to_force_reply_arrives_as_reply(simple_app):
    app, messenger = simple_app
    replies = []

    async def on_text(update, context):
        original = update.message.reply_to_message
        replies.append(original.text if original else None)

    app.add_handler(MessageHandler(filters.TEXT, on_text))
    await _listen(app)
    await app.bot.send_message(USER, 'Введите город', reply_markup=ForceReply())
    await messenger.inbox.receive(USER, 'Имя', 'Казань')
    await messenger.inbox.receive(USER, 'Имя', 'просто текст')
    await _until(lambda: len(replies) == 2)
    assert replies == ['Введите город', None]


@pytest.mark.parametrize(('name', 'mime', 'kind'), [
    ('a.png', 'image/png', 'photo'), ('a.mp3', 'audio/mpeg', 'audio'), ('отчёт.pdf', 'application/pdf', 'document'),
])
async def test_incoming_file_is_readable(simple_app, name, mime, kind):
    app, messenger = simple_app
    got = []

    async def on_file(update, context):
        attachment = getattr(update.message, kind)
        attachment = attachment[-1] if kind == 'photo' else attachment
        got.append((bytes(await (await context.bot.get_file(attachment.file_id)).download_as_bytearray()), update.message.caption))

    app.add_handler(MessageHandler(filters.ALL, on_file))
    await _listen(app)
    await messenger.inbox.receive(USER, 'Имя', 'подпись', file_name=name, file_mime=mime, file_content=b'data')
    await _until(lambda: got)
    assert got == [(b'data', 'подпись')]


async def test_outgoing_file_can_be_sent_again_by_id(simple_app):
    app, messenger = simple_app
    message = await app.bot.send_document(USER, b'content', filename='r.txt', caption='Готово')
    await app.bot.send_document(USER, message.document.file_id)
    first, second = messenger.sent
    assert (first.text, first.file.name, first.file.path.read_bytes()) == ('Готово', 'r.txt', b'content')
    assert second.file.path == first.file.path
    with pytest.raises(BadRequest):
        await app.bot.get_file('../../etc/passwd')


async def test_photo_by_url_becomes_link_without_download(simple_app):
    app, messenger = simple_app
    await app.bot.send_photo(USER, 'http://127.0.0.1/secret.png', caption='Фото')
    assert messenger.sent[0].text == 'Фото\nhttp://127.0.0.1/secret.png'
    assert messenger.sent[0].file is None


async def test_formatting_variants(simple_app):
    app, messenger = simple_app
    await app.bot.send_message(USER, 'жирный', entities=[TextEntity('bold', 0, 6)])
    await app.bot.send_message(USER, '*жирный*', parse_mode='Markdown')
    await app.bot.send_message(USER, '<b>жирный</b>', parse_mode='HTML')
    await app.bot.send_rich(USER, '**жирный** <script>')
    entities, markdown, html, rich = messenger.sent
    assert '<b>жирный</b>' in entities.html
    assert '<strong>жирный</strong>' in markdown.html
    assert html.text == 'жирный'
    assert '<strong>жирный</strong>' in rich.html and '<script' not in rich.html


async def test_markdown_does_not_touch_asterisks_in_code(simple_app):
    app, messenger = simple_app
    await app.bot.send_message(USER, '*да* `f(*a, *b)`\n\n```\ng(*c, *d)\n```', parse_mode='Markdown')
    html = messenger.sent[0].html
    assert '<strong>да</strong>' in html and 'f(*a, *b)' in html and 'g(*c, *d)' in html
    await app.bot.send_message(USER, r'\`*да*\`', parse_mode='Markdown')
    assert '<strong>да</strong>' in messenger.sent[1].html
    await app.bot.send_message(USER, 'Ищи `*.py` в папке src/*', parse_mode='Markdown')
    assert '<code>*.py</code> в папке src/*' in messenger.sent[2].html
    await app.bot.send_message(USER, '*две\nстроки*', parse_mode='Markdown')
    assert '<strong>две<br />\nстроки</strong>' in messenger.sent[3].html


async def test_unsupported_features_do_not_break_bot(simple_app):
    app, messenger = simple_app
    await app.bot.send_rich_draft(USER, 1, '…')
    await app.bot.send_chat_action(USER, 'typing')
    sent = await app.bot.send_message(USER, 'x')
    await app.bot.delete_message(USER, sent.message_id)
    with pytest.raises(BadRequest, match='not supported'):
        await app.bot.get_chat_member(USER, USER)
    await app.bot.answer_inline_query('1', [])
    with pytest.raises(BadRequest, match='not found'):
        await app.bot.edit_message_text('y', USER, sent.message_id)


async def test_each_action_is_delivered_once_until_stop(simple_app):
    app, messenger = simple_app
    delivered = []

    async def dispatch(update):
        delivered.append(update)

    await messenger.listen(dispatch)
    await messenger.receive(USER, 'Имя', 'a')
    await messenger.receive(USER, 'Имя', 'b')
    assert [update.message.text for update in delivered] == ['a', 'b']
    assert delivered[0].update_id < delivered[1].update_id
    await app.bot.send_message(USER, 'вопрос', reply_markup=Keyboard([[Button('Да', callback_data='yes')]]))
    await messenger.stop_listening()
    with pytest.raises(NetworkError):
        await messenger.receive(USER, 'Имя', 'c')
    with pytest.raises(NetworkError):
        await messenger.press_button(USER, 'Имя', messenger.sent[0].message_id, 'yes')
    assert len(delivered) == 2


async def test_file_is_refused_when_bot_stops_during_saving(simple_app, monkeypatch):
    _, messenger = simple_app
    delivered = []

    async def dispatch(update):
        delivered.append(update)

    await messenger.listen(dispatch)
    store = messenger._store_file

    async def slow_store(*args):
        file = await store(*args)
        await messenger.stop_listening()
        return file

    monkeypatch.setattr(messenger, '_store_file', slow_store)
    with pytest.raises(NetworkError):
        await messenger.receive(USER, 'Имя', file_name='a.txt', file_content=b'a')
    assert delivered == [] and not messenger._messages


async def test_adapter_failures_become_messenger_errors(simple_app, monkeypatch):
    app, messenger = simple_app
    sent = await app.bot.send_message(USER, 'a')

    async def broken(*args):
        raise OSError('disk')

    for name in ('show', 'update', 'hide', 'show_draft', 'typing'):
        monkeypatch.setattr(messenger, name, broken)
    for call in (
        app.bot.send_message(USER, 'a'), app.bot.send_message('не число', 'a'), sent.edit_text('b'), sent.delete(),
        app.bot.send_rich_draft(USER, 1, 'a'), app.bot.send_chat_action(USER, 'typing'),
    ):
        with pytest.raises(NetworkError):
            await call


async def test_entities_become_escaped_html(simple_app):
    app, messenger = simple_app
    text = '😀 bold italic <script> link\nконец'
    await app.bot.send_message(USER, text, entities=[
        TextEntity('italic', 8, 6), TextEntity('bold', 3, 11),
        TextEntity('text_link', 24, 4, url='https://e.test/?a="><b>'),
    ])
    assert messenger.sent[0].html == (
        '😀 <b>bold <i>italic</i></b> &lt;script&gt; '
        '<a href="https://e.test/?a=&quot;&gt;&lt;b&gt;">link</a><br>конец'
    )
    await app.bot.send_message(USER, 'x=1', entities=[TextEntity('pre', 0, 3, language='py'), TextEntity('custom_emoji', 0, 1)])
    assert messenger.sent[1].html == '<pre><code class="language-py">x=1</code></pre>'


async def test_local_path_is_sent_as_file(simple_app, tmp_path):
    app, messenger = simple_app
    source = tmp_path / 'pic.png'
    source.write_bytes(b'png')
    first = await app.bot.send_photo(USER, str(source))
    await app.bot.send_document(USER, source)
    await app.bot.send_photo(USER, UploadFile(b'raw'))
    assert first.photo[-1].file_size == 3
    assert [(shown.file.name, shown.file.mime, shown.file.path.read_bytes()) for shown in messenger.sent] == [
        ('pic.png', 'image/png', b'png'), ('pic.png', 'image/png', b'png'),
        ('application.octet-stream', 'application/octet-stream', b'raw'),
    ]
    for bad in (source.as_uri(), 'x' * 5000, str(tmp_path / 'missing')):
        with pytest.raises(BadRequest, match='not found'):
            await app.bot.send_document(USER, bad)


def test_telegram_token_is_required_only_for_telegram():
    assert missing_required_env({'OPENAI_API_KEY': 'k'}) == ['TELEGRAM_BOT_TOKEN']
    assert missing_required_env({'OPENAI_API_KEY': 'k', 'MESSENGER': ' Web '}) == []


@pytest.mark.parametrize('name', ['express', 'base', 'bridge', 'simple', '../web', ''])
def test_unknown_messenger_is_rejected(name):
    with pytest.raises(ValueError, match='Unknown MESSENGER'):
        load_messenger(name)


@pytest.mark.parametrize('value', ['', '5:short', f'abc:{PASSWORD}', f'5:{PASSWORD},6:{PASSWORD}'])
def test_unsafe_web_users_are_rejected(value):
    with pytest.raises(ValueError, match='WEB_USERS'):
        parse_users(value)


def test_model_html_is_sanitized():
    html = _safe_html('<b onclick="x()">ок</b><script>x()</script><img src=x onerror=x()><a href="javascript:x()">a</a>')
    assert '<b>ок</b>' in html
    for bad in ('onclick', 'script', '<img', 'x()'):
        assert bad not in html
    assert _safe_html('<!-- только комментарий -->') is None


@pytest.fixture()
async def web_chat(tmp_path, monkeypatch):
    monkeypatch.setenv('BOT_DATA_DIR', str(tmp_path))
    messenger = WebMessenger({USER: PASSWORD, 777: 'second-user-password'}, '127.0.0.1', 0)
    received = []
    release = asyncio.Event()

    async def handler(update, context):
        received.append(update)
        await release.wait()

    app = Application(messenger)
    app.add_handler(MessageHandler(filters.ALL, handler))
    await messenger.connect()
    await messenger.listen(lambda update: _schedule(app, update))
    port = messenger._runner.addresses[0][1]
    yield messenger, f'http://127.0.0.1:{port}', received
    release.set()
    await messenger.stop_listening()
    await messenger.close()
    await messenger.close()


async def test_web_requires_login_and_isolates_users(web_chat):
    messenger, url, received = web_chat
    headers = {'X-Bot-Web': '1'}
    file = await messenger._store_file('секрет.html', b'<script>', 'text/html')
    await messenger.send(OutgoingMessage(USER, text='только для вас', media=MediaContent('document', file.id)))

    async def session(password):
        client = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))
        async with client.post(f'{url}/api/login', data={'password': password}, headers=headers) as response:
            assert response.status == 200
        return client

    async with aiohttp.ClientSession() as guest:
        for path in ('/api/feed', f'/api/file/{file.id}'):
            async with guest.get(url + path) as response:
                assert response.status == 401
        async with guest.get(f'{url}/api/feed', cookies={'bot_session': f'{USER}.deadbeef'}) as response:
            assert response.status == 401

    async with await session(PASSWORD) as owner, await session('second-user-password') as stranger:
        async with owner.get(f'{url}/api/feed') as response:
            assert [item['text'] for item in (await response.json())['items']] == ['только для вас']
        async with stranger.get(f'{url}/api/feed') as response:
            assert (await response.json())['items'] == []
        async with stranger.get(f'{url}/api/file/{file.id}') as response:
            assert response.status == 404
        async with owner.get(f'{url}/api/file/{file.id}') as response:
            assert response.headers['Content-Disposition'].startswith('attachment')
            assert await response.read() == b'<script>'
        # Запрос с чужого сайта: cookie есть, нашего заголовка нет
        async with owner.post(f'{url}/api/message', data={'text': 'x'}) as response:
            assert response.status == 403
        async with owner.post(f'{url}/api/message', data={'text': 'привет'}, headers=headers) as response:
            assert response.status == 200
    # Ответ на POST пришёл, хотя обработчик ещё работает
    await _until(lambda: received)
    assert received[0].message.from_user.id == USER

    await messenger.stop_listening()
    async with await session(PASSWORD) as owner:
        for path, data in (('message', {'text': 'x'}), ('button', {'message_id': '1', 'data': 'x'})):
            async with owner.post(f'{url}/api/{path}', data=data, headers=headers) as response:
                assert response.status == 503


async def test_web_close_survives_failed_start(tmp_path, monkeypatch):
    monkeypatch.setenv('BOT_DATA_DIR', str(tmp_path))
    with socket.socket() as busy:
        busy.bind(('127.0.0.1', 0))
        busy.listen()
        messenger = WebMessenger({USER: PASSWORD}, '127.0.0.1', busy.getsockname()[1])
        await messenger.close()  # без start
        await messenger.connect()
        with pytest.raises(OSError):
            await messenger.listen(lambda update: None)
        await messenger.stop_listening()
        await messenger.close()
        await messenger.close()


def test_web_layer_works_without_telegram_library(tmp_path):
    # Отдельный процесс: в этом telegram уже загружен соседними тестами
    code = '''
import sys
sys.modules['telegram'] = None  # любой import упадёт
import asyncio
import bot.messengers
import bot.messengers.base, bot.messengers.client, bot.messengers.errors, bot.messengers.filters
import bot.messengers.models, bot.messengers.router, bot.messengers.simple, bot.messengers.web


async def main():
    messenger = bot.messengers.load_messenger('web')
    client = bot.messengers.BotClient(messenger)
    got = []

    async def dispatch(update):
        got.append(update)

    await messenger.connect()
    await messenger.listen(dispatch)
    await client.send_message(12345, '*ok*', parse_mode='Markdown')
    await messenger.receive(12345, 'name', '/start')
    await messenger.stop_listening()
    await messenger.close()
    assert len(got) == 1


asyncio.run(main())
assert not [k for k, v in sys.modules.items() if v is not None and (k == 'telegram' or k.startswith('telegram.'))]
'''
    env = os.environ | {'WEB_USERS': f'12345:{PASSWORD}', 'WEB_PORT': '0', 'WEB_HOST': '127.0.0.1',
                        'BOT_DATA_DIR': str(tmp_path), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run(
        [sys.executable, '-c', code], cwd=Path(__file__).parent.parent, env=env, capture_output=True, text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


async def test_simple_messenger_does_not_treat_paths_or_cyrillic_as_commands(simple_app):
    app, messenger = simple_app
    texts, commands = [], []

    async def on_cmd(update, context):
        commands.append(update.message.text)

    async def on_text(update, context):
        texts.append(update.message.text)

    app.add_handler(CommandHandler('ask', on_cmd))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), on_text))
    await _listen(app)

    await messenger.inbox.receive(USER, 'Имя', '/etc/hosts')
    await messenger.inbox.receive(USER, 'Имя', '/привет мир')
    await messenger.inbox.receive(USER, 'Имя', '/ask@otherbot')
    await messenger.inbox.receive(USER, 'Имя', '/ask@bot ok')
    await _until(lambda: len(texts) == 2 and len(commands) == 1)

    assert texts == ['/etc/hosts', '/привет мир']
    assert commands == ['/ask@bot ok']


def test_web_messenger_caps_published_files(tmp_path, monkeypatch):
    from bot.messengers import web as web_mod
    from bot.messengers.simple import StoredFile

    monkeypatch.setattr(web_mod, '_MAX_REMEMBERED_FILES', 2)
    messenger = WebMessenger({USER: PASSWORD}, '127.0.0.1', 0)
    for idx in range(3):
        messenger._publish_file(USER, StoredFile(f'f{idx}', f'{idx}.txt', 'text/plain', tmp_path / f'{idx}.txt'))
    assert list(messenger._files) == ['f1', 'f2']
