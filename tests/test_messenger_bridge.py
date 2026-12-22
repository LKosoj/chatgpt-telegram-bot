"""Бот без Telegram: настоящая библиотека и обработчики поверх моста, без сети."""
import asyncio

import aiohttp
import pytest
from telegram import ForceReply, InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity
from telegram.error import BadRequest
from telegram.ext import ApplicationBuilder, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from bot.config import missing_required_env
from bot.messengers import load_messenger
from bot.messengers.base import Messenger
from bot.messengers.bridge import BRIDGE_TOKEN, MessengerBridge
from bot.messengers.web import WebMessenger, _safe_html, parse_users
from bot.telegram_rich import send_rich_markdown, send_rich_markdown_draft

USER = 12345
PASSWORD = 'correct-horse-battery'


class MinimalMessenger(Messenger):
    """Умеет только обязательное — остальное бот должен пережить."""

    def __init__(self):
        self.sent = []
        self.edited = []
        self.stopped = False

    async def start(self, inbox):
        self.inbox = inbox

    async def stop(self):
        self.stopped = True

    async def send(self, message):
        self.sent.append(message)

    async def edit(self, message):
        self.edited.append(message)


@pytest.fixture()
async def bridge_app(tmp_path, monkeypatch):
    monkeypatch.setenv('BOT_DATA_DIR', str(tmp_path))
    messenger = MinimalMessenger()
    bridge = MessengerBridge(messenger)
    app = ApplicationBuilder().token(BRIDGE_TOKEN).request(bridge).get_updates_request(bridge).build()
    await app.initialize()
    yield app, messenger
    if app.running:
        await app.updater.stop()
        await app.stop()
    await app.shutdown()
    assert messenger.stopped


async def _run(app):
    await app.start()
    await app.updater.start_polling()


async def _until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError('condition was not met in 5 seconds')


async def test_command_button_and_edit_round_trip(bridge_app):
    app, messenger = bridge_app
    markup = InlineKeyboardMarkup([[InlineKeyboardButton('Да', callback_data='yes')]])

    async def ask(update, context):
        await update.message.reply_text('Точно?', reply_markup=markup)

    async def pressed(update, context):
        await update.callback_query.answer('ок')
        await update.callback_query.edit_message_text(f'Нажато {update.callback_query.data}')

    app.add_handler(CommandHandler('ask', ask))
    app.add_handler(CallbackQueryHandler(pressed))
    await _run(app)
    await messenger.inbox.receive(USER, 'Имя', '/ask')
    await _until(lambda: messenger.sent)
    question = messenger.sent[0]
    assert (question.chat_id, question.text, question.buttons[0][0].data) == (USER, 'Точно?', 'yes')

    assert not await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'подделка')
    assert not await messenger.inbox.press_button(777, 'Чужой', question.message_id, 'yes')
    assert await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'yes')
    await _until(lambda: messenger.edited)
    assert messenger.edited[0].message_id == question.message_id
    assert messenger.edited[0].text == 'Нажато yes'
    # После правки кнопок больше нет
    assert not await messenger.inbox.press_button(USER, 'Имя', question.message_id, 'yes')


async def test_answer_to_force_reply_arrives_as_reply(bridge_app):
    app, messenger = bridge_app
    replies = []

    async def on_text(update, context):
        original = update.message.reply_to_message
        replies.append(original.text if original else None)

    app.add_handler(MessageHandler(filters.TEXT, on_text))
    await _run(app)
    await app.bot.send_message(USER, 'Введите город', reply_markup=ForceReply())
    await messenger.inbox.receive(USER, 'Имя', 'Казань')
    await messenger.inbox.receive(USER, 'Имя', 'просто текст')
    await _until(lambda: len(replies) == 2)
    assert replies == ['Введите город', None]


@pytest.mark.parametrize(('name', 'mime', 'kind'), [
    ('a.png', 'image/png', 'photo'), ('a.mp3', 'audio/mpeg', 'audio'), ('отчёт.pdf', 'application/pdf', 'document'),
])
async def test_incoming_file_is_readable(bridge_app, name, mime, kind):
    app, messenger = bridge_app
    got = []

    async def on_file(update, context):
        attachment = getattr(update.message, kind)
        attachment = attachment[-1] if kind == 'photo' else attachment
        got.append((bytes(await (await context.bot.get_file(attachment.file_id)).download_as_bytearray()), update.message.caption))

    app.add_handler(MessageHandler(filters.ALL, on_file))
    await _run(app)
    await messenger.inbox.receive(USER, 'Имя', 'подпись', file_name=name, file_mime=mime, file_content=b'data')
    await _until(lambda: got)
    assert got == [(b'data', 'подпись')]


async def test_outgoing_file_can_be_sent_again_by_id(bridge_app):
    app, messenger = bridge_app
    message = await app.bot.send_document(USER, b'content', filename='r.txt', caption='Готово')
    await app.bot.send_document(USER, message.document.file_id)
    first, second = messenger.sent
    assert (first.text, first.file.name, first.file.path.read_bytes()) == ('Готово', 'r.txt', b'content')
    assert second.file.path == first.file.path
    with pytest.raises(BadRequest):
        await app.bot.get_file('../../etc/passwd')


async def test_photo_by_url_becomes_link_without_download(bridge_app):
    app, messenger = bridge_app
    await app.bot.send_photo(USER, 'http://127.0.0.1/secret.png', caption='Фото')
    assert messenger.sent[0].text == 'Фото\nhttp://127.0.0.1/secret.png'
    assert messenger.sent[0].file is None


async def test_formatting_variants(bridge_app):
    app, messenger = bridge_app
    await app.bot.send_message(USER, 'жирный', entities=[MessageEntity('bold', 0, 6)])
    await app.bot.send_message(USER, '*жирный*', parse_mode='Markdown')
    await app.bot.send_message(USER, '<b>жирный</b>', parse_mode='HTML')
    await send_rich_markdown(app.bot, chat_id=USER, markdown='**жирный** <script>')
    entities, markdown, html, rich = messenger.sent
    assert '<b>жирный</b>' in entities.html
    assert '<strong>жирный</strong>' in markdown.html
    assert html.text == 'жирный'
    assert '<strong>жирный</strong>' in rich.html and '<script' not in rich.html


async def test_unsupported_features_do_not_break_bot(bridge_app):
    app, messenger = bridge_app
    await send_rich_markdown_draft(app.bot, chat_id=USER, draft_id=1, markdown='…')
    await app.bot.send_chat_action(USER, 'typing')
    sent = await app.bot.send_message(USER, 'x')
    await app.bot.delete_message(USER, sent.message_id)
    with pytest.raises(BadRequest, match='not supported'):
        await app.bot.send_dice(USER)
    with pytest.raises(BadRequest, match='not found'):
        await app.bot.edit_message_text('y', USER, sent.message_id)


async def test_update_is_repeated_until_confirmed(bridge_app):
    app, messenger = bridge_app
    await messenger.inbox.receive(USER, 'Имя', 'a')
    first, = await app.bot.get_updates(timeout=0)
    again, = await app.bot.get_updates(timeout=0)
    assert first.update_id == again.update_id
    assert await app.bot.get_updates(offset=first.update_id + 1, timeout=0) == ()


def test_telegram_token_is_required_only_for_telegram():
    assert missing_required_env({'OPENAI_API_KEY': 'k'}) == ['TELEGRAM_BOT_TOKEN']
    assert missing_required_env({'OPENAI_API_KEY': 'k', 'MESSENGER': ' Web '}) == []


@pytest.mark.parametrize('name', ['express', 'base', 'bridge', '../web', ''])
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


@pytest.fixture()
async def web_chat(tmp_path, monkeypatch):
    monkeypatch.setenv('BOT_DATA_DIR', str(tmp_path))
    messenger = WebMessenger({USER: PASSWORD, 777: 'second-user-password'}, '127.0.0.1', 0)
    bridge = MessengerBridge(messenger)
    await bridge.initialize()
    port = messenger._runner.addresses[0][1]
    yield bridge, messenger, f'http://127.0.0.1:{port}'
    await bridge.shutdown()


async def test_web_requires_login_and_isolates_users(web_chat):
    bridge, messenger, url = web_chat
    headers = {'X-Bot-Web': '1'}
    file = await bridge._store_file('секрет.html', b'<script>', 'text/html')
    await bridge._send(USER, {}, 'только для вас', None, file)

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
    assert bridge._updates[0]['message']['from']['id'] == USER
