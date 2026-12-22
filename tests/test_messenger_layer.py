"""Слой мессенджеров: сверка маршрутизации с python-telegram-bot и поведение клиента и приложения."""
import ast
import asyncio
import contextvars
import io
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import telegram
import telegram.constants
import telegram.error
import telegram.ext

from bot import messengers as m
from bot.messengers import filters

ROOT = Path(__file__).resolve().parents[1]
LAYER_FILES = ['__init__', 'errors', 'models', 'base', 'client', 'filters', 'router']


class FakeMessenger(m.Messenger):
    me = m.User(1, 'Bot', username='MyBot', is_bot=True)

    def __init__(self):
        self.calls = []
        self.fail_send = None
        self.dispatch = None
        self.updates = []
        self.fail_connect = None

    async def connect(self):
        self.calls.append('connect')

    async def listen(self, dispatch):
        self.calls.append('listen')
        self.dispatch = dispatch
        for update in self.updates:
            await dispatch(update)

    async def stop_listening(self):
        self.calls.append('stop_listening')

    async def close(self):
        self.calls.append('close')

    async def send(self, message):
        if self.fail_send:
            raise self.fail_send
        self.calls.append(('send', message))
        return m.Message(100, m.Chat(message.chat_id, 'private'), text=message.text)

    async def edit(self, message):
        self.calls.append(('edit', message))
        return None

    @property
    def last(self):
        return self.calls[-1][1]


# --- Сверка с python-telegram-bot на одних и тех же данных ---

PTB_BOT = telegram.Bot('1:a')
PTB_BOT._bot_user = telegram.User(1, 'Bot', True, username='MyBot')

USER = {'id': 5, 'is_bot': False, 'first_name': 'Ann', 'last_name': 'Lee'}
NAMED = {'id': 6, 'is_bot': False, 'first_name': 'Bo', 'username': 'bo'}
PRIVATE = {'id': 5, 'type': 'private'}
GROUP = {'id': -10, 'type': 'group', 'title': 'g'}
SUPERGROUP = {'id': -100, 'type': 'supergroup', 'title': 's'}


def _cmd(text, length=None, offset=0, **extra):
    length = len(text.split()[0]) if length is None else length
    return dict(text=text, entities=[{'type': 'bot_command', 'offset': offset, 'length': length}], **extra)


def _msg(chat=PRIVATE, date=1, user=USER, **fields):
    return {'message_id': 7, 'date': date, 'chat': chat, 'from': user, **fields}


def _file(**extra):
    return {'file_id': 'f', 'file_unique_id': 'u', **extra}


def _doc(mime=None):
    return {'document': _file(**({'mime_type': mime} if mime else {}))}


_PHOTO = [_file(width=1, height=1)]
_VIDEO = _file(width=1, height=1, duration=1)

MESSAGES = {
    't1_text': _msg(text='hello'),
    't1_service': _msg(),
    't2_start': _msg(**_cmd('/start')),
    't2_args': _msg(**_cmd('/start a  b')),
    't2_upper': _msg(**_cmd('/START')),
    't2_own': _msg(**_cmd('/start@mybot x')),
    't2_other': _msg(**_cmd('/start@other')),
    't2_empty_addressee': _msg(**_cmd('/start@')),
    't2_space': _msg(text=' /start'),
    't2_middle': _msg(**_cmd('hi /start', length=6, offset=3)),
    't2_no_entity': _msg(text='/start'),
    't3_caption': _msg(photo=_PHOTO, caption='/image x',
                       caption_entities=[{'type': 'bot_command', 'offset': 0, 'length': 6}]),
    't5_group': _msg(GROUP, **_cmd('/chat q')),
    't5_super': _msg(SUPERGROUP, **_cmd('/chat q')),
    't5_private': _msg(**_cmd('/chat q')),
    't6_reply': _msg(text='yes', reply_to_message=_msg(text='q')),
    't6_reply_cmd': _msg(reply_to_message=_msg(text='q'), **_cmd('/start')),
    **{f't7_{mime}': _msg(**_doc(mime)) for mime in (
        'text/plain', 'image/png', 'audio/mpeg', 'video/mp4', 'application/pdf', 'application/rtf',
        'text/markdown', 'application/msword',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document', None)},
    't8_animation': _msg(animation=_VIDEO, **_doc('video/mp4')),
    't8_voice': _msg(voice=_file(duration=1)),
    't8_video_note': _msg(video_note=_file(length=1, duration=1)),
    't8_video': _msg(video=_VIDEO),
    't8_audio': _msg(audio=_file(duration=1)),
    't8_photo': _msg(photo=_PHOTO),
    't11_emoji': _msg(text='😀 /start', entities=[{'type': 'bot_command', 'offset': 3, 'length': 6}]),
    't11_inside': _msg(text='a😀b @x #t', entities=[
        {'type': 'bold', 'offset': 0, 'length': 4}, {'type': 'mention', 'offset': 5, 'length': 2},
        {'type': 'hashtag', 'offset': 8, 'length': 2}]),
}

CALLBACKS = {
    'with_message': {'data': 'prompt:1', 'message': _msg(GROUP, text='m')},
    'inline': {'data': 'gpt:x', 'inline_message_id': 'i1'},
    'inaccessible': {'data': 'promptback', 'message': _msg(date=0)},
    'foreign': {'data': 'zzz', 'message': _msg(text='m')},
    'no_data': {'message': _msg(text='m')},
}

UPDATES = {
    **{name: {'message': data} for name, data in MESSAGES.items()},
    **{f't4_{name}': {'edited_message': MESSAGES[name]} for name in ('t1_text', 't2_args', 't7_text/plain')},
    **{f't9_{name}': {'callback_query': {'id': 'c', 'from': NAMED, 'chat_instance': 'x', **data}}
       for name, data in CALLBACKS.items()},
    **{f't10_{chat_type}': {'inline_query': {
        'id': 'q', 'from': NAMED, 'query': 'find me', 'offset': '', 'chat_type': chat_type}}
       for chat_type in ('private', 'group', 'sender')},
}


def _build(model, data):
    if data is None:
        return None
    data = dict(data)
    if 'from' in data:
        data['from_user'] = m.User(**data.pop('from'))
    if model in (m.Message, m.InaccessibleMessage):
        data['chat'] = m.Chat(**data['chat'])
    if model is m.InaccessibleMessage:
        return model(data['chat'], data['message_id'])
    if model is m.Message:
        for key in ('entities', 'caption_entities'):
            data[key] = tuple(m.TextEntity(**item) for item in data.get(key, ()))
        data['photo'] = tuple(m.Attachment(**item) for item in data.get('photo', ()))
        for key in ('document', 'audio', 'voice', 'video', 'animation', 'video_note'):
            if key in data:
                data[key] = m.Attachment(**{k: v for k, v in data[key].items() if k != 'length'})
        data['reply_to_message'] = _build(m.Message, data.get('reply_to_message'))
    if model is m.CallbackQuery:
        data.pop('chat_instance')
        message = data.get('message')
        if message:
            data['message'] = _build(m.InaccessibleMessage if message['date'] == 0 else m.Message, message)
    if model is m.InlineQuery:
        data.pop('offset')
    return model(**data)


def _pair(name):
    data = UPDATES[name]
    theirs = telegram.Update.de_json({'update_id': 1, **data}, PTB_BOT)
    old = data.get('callback_query', {}).get('message')
    if old and old['date'] == 0:
        # de_json библиотеки строит обычный Message; сверяем с её классом недоступного сообщения
        with theirs.callback_query._unfrozen():
            theirs.callback_query.message = telegram.InaccessibleMessage(theirs.callback_query.message.chat, 7)
    types = {'message': m.Message, 'edited_message': m.Message,
             'callback_query': m.CallbackQuery, 'inline_query': m.InlineQuery}
    ours = m.Update(1, **{key: _build(types[key], value) for key, value in data.items()})
    return ours.bind(m.BotClient(FakeMessenger())), theirs


def _filters(lib):
    d = lib.Document
    plugin_docs = (d.TXT | d.DOC | d.DOCX | d.MimeType('application/pdf') | d.MimeType('application/rtf')
                   | d.MimeType('text/markdown'))
    return {
        'ALL': lib.ALL, 'TEXT': lib.TEXT, 'COMMAND': lib.COMMAND, 'REPLY': lib.REPLY, 'PHOTO': lib.PHOTO,
        'AUDIO': lib.AUDIO, 'VOICE': lib.VOICE, 'VIDEO': lib.VIDEO, 'VIDEO_NOTE': lib.VIDEO_NOTE,
        'PRIVATE': lib.ChatType.PRIVATE, 'GROUP': lib.ChatType.GROUP, 'SUPERGROUP': lib.ChatType.SUPERGROUP,
        'DOC_ALL': d.ALL, 'IMAGE': d.IMAGE, 'DOC_AUDIO': d.AUDIO, 'DOC_VIDEO': d.VIDEO,
        'TXT': d.TXT, 'DOC': d.DOC, 'DOCX': d.DOCX, 'plugin_docs': plugin_docs,
        'tail_document': d.ALL & ~d.IMAGE & ~d.AUDIO & ~d.VIDEO,
        'tail_reply': lib.REPLY & lib.TEXT,
        'tail_prompt': lib.TEXT & ~lib.COMMAND & ~lib.REPLY,
    }


async def _noop(update, context):
    pass


def _handlers(api, lib):
    groups = lib.ChatType.GROUP | lib.ChatType.SUPERGROUP
    result = {
        'start': api.CommandHandler('start', _noop),
        'chat': api.CommandHandler('chat', _noop, filters=groups),
        'message': api.MessageHandler(lib.TEXT & ~lib.COMMAND, _noop),
        'any_callback': api.CallbackQueryHandler(_noop),
        'prompt_callback': api.CallbackQueryHandler(_noop, pattern='^prompt|promptgroup|promptback'),
        'gpt_callback': api.CallbackQueryHandler(_noop, pattern='^gpt:'),
        'inline': api.InlineQueryHandler(_noop),
        'inline_types': api.InlineQueryHandler(_noop, chat_types=['group', 'supergroup', 'private']),
        'inline_pattern': api.InlineQueryHandler(_noop, pattern='^find'),
        'inline_other': api.InlineQueryHandler(_noop, pattern='^other'),
        'type': api.TypeHandler(api.Update, _noop),
    }
    return result


def _outcome(check):
    if check is None or check is False:
        return check
    if isinstance(check, tuple):
        return 'command', check[0]
    if hasattr(check, 'group'):
        return 'match', check.group(0)
    return 'yes'


@pytest.mark.parametrize('name', list(UPDATES))
def test_routing_matches_library(name):
    ours, theirs = _pair(name)
    mine, reference = _filters(filters), _filters(telegram.ext.filters)
    assert {k: bool(f.check_update(ours)) for k, f in mine.items()} == \
           {k: bool(f.check_update(theirs)) for k, f in reference.items()}
    assert {k: bool((~f).check_update(ours)) for k, f in mine.items()} == \
           {k: bool((~f).check_update(theirs)) for k, f in reference.items()}

    class Theirs:
        CommandHandler = telegram.ext.CommandHandler
        MessageHandler = telegram.ext.MessageHandler
        CallbackQueryHandler = telegram.ext.CallbackQueryHandler
        InlineQueryHandler = telegram.ext.InlineQueryHandler
        TypeHandler = telegram.ext.TypeHandler
        Update = telegram.Update

    mine = _handlers(m, filters)
    reference = _handlers(Theirs, telegram.ext.filters)
    assert {k: _outcome(h.check_update(ours)) for k, h in mine.items()} == \
           {k: _outcome(h.check_update(theirs)) for k, h in reference.items()}

    for attr in ('effective_message', 'effective_user', 'effective_chat'):
        a, b = getattr(ours, attr), getattr(theirs, attr)
        key = 'message_id' if attr == 'effective_message' else 'id'
        assert (a and getattr(a, key)) == (b and getattr(b, key)), attr
    if ours.effective_user:
        assert ours.effective_user.name == theirs.effective_user.name
    if message := ours.effective_message:
        their_message = theirs.effective_message

        def ids(attachment):
            if isinstance(attachment, (list, tuple)):
                return [a.file_id for a in attachment]
            return attachment and attachment.file_id

        assert ids(message.effective_attachment) == ids(their_message.effective_attachment)
        for types in (None, ['mention', 'bot_command']):
            assert list(message.parse_entities(types).values()) == \
                   list(their_message.parse_entities(types).values())


def test_filters_reject_callback_updates():
    ours, _ = _pair('t9_with_message')
    for f in _filters(filters).values():
        assert not f.check_update(ours)
        assert not (~f).check_update(ours)


@pytest.mark.parametrize('name,args', [
    ('BadRequest', ['Bad Request: message is not modified: specified new message content']),
    ('BadRequest', ['Error: User not found']),
    ('NetworkError', ['[Error]: boom']),
    ('TimedOut', []),
    ('RetryAfter', [5]),
    ('Forbidden', ['Forbidden: bot was blocked by the user']),
])
def test_errors_match_library(name, args):
    ours, theirs = getattr(m, name)(*args), getattr(telegram.error, name)(*args)
    assert str(ours) == str(theirs) == ours.message
    assert repr(ours) == repr(theirs)
    base = {'TelegramError': 'MessengerError'}
    for other in ('TelegramError', 'NetworkError', 'BadRequest', 'TimedOut', 'Forbidden', 'RetryAfter'):
        assert isinstance(ours, getattr(m, base.get(other, other))) == isinstance(theirs, getattr(telegram.error, other))


def test_constants_match_library():
    for attr in ('TXT', 'DOC', 'DOCX'):
        mime = getattr(telegram.ext.filters.Document, attr).mimetype
        message = m.Message(1, m.Chat(1, 'private'), document=m.Attachment('f', 'u', mime_type=mime))
        assert getattr(filters.Document, attr).check_update(m.Update(message=message))
    for ours, theirs in ((m.ParseMode, telegram.constants.ParseMode), (m.ChatType, telegram.constants.ChatType),
                         (m.ChatAction, telegram.constants.ChatAction),
                         (m.ChatMemberStatus, telegram.constants.ChatMemberStatus)):
        for member in ours:
            assert member.value == theirs[member.name].value
    assert m.CommandScope.ALL_GROUPS == telegram.BotCommandScopeAllGroupChats().type


# --- Модели ---

def test_keyboard_and_values():
    row = [m.Button('a', callback_data='1')]
    keyboard = m.Keyboard([row])
    row.append(m.Button('b'))
    assert keyboard.inline_keyboard == ((m.Button('a', callback_data='1'),),)
    assert m.BotCommand('a', 'b') == m.BotCommand('a', 'b')
    assert {m.TextEntity('text_mention', 0, 1, user={'id': 1})}
    assert m.Message(1, m.Chat(1, 'private'), text='a') == m.Message(1, m.Chat(1, 'private'), text='b')


def _message(messenger, chat_type, **fields):
    message = m.Message(7, m.Chat(-10, chat_type), **fields)
    m.Update(message=message).bind(m.BotClient(messenger))
    return message


async def test_reply_quote_and_thread():
    messenger = FakeMessenger()
    await _message(messenger, 'group').reply_text('a')
    assert messenger.last.reply_to_message_id == 7
    await _message(messenger, 'supergroup').reply_text('a', reply_to_message_id=None)
    assert messenger.last.reply_to_message_id == 7
    await _message(messenger, 'private').reply_photo('file')
    assert messenger.last.reply_to_message_id is None

    topic = _message(messenger, 'supergroup', message_thread_id=3, is_topic_message=True)
    await topic.reply_text('a')
    assert messenger.last.message_thread_id == 3
    await topic.reply_text('a', message_thread_id=None)
    assert messenger.last.message_thread_id is None
    await topic.reply_document(b'x', message_thread_id=9, filename='x.txt', read_timeout=5)
    assert messenger.last.message_thread_id == 9
    assert messenger.last.media == m.MediaContent('document', m.UploadFile(b'x', 'x.txt'))
    assert messenger.last.extra == {'read_timeout': 5}
    await _message(messenger, 'supergroup', message_thread_id=3).reply_text('a')
    assert messenger.last.message_thread_id is None


async def test_callback_edit():
    messenger = FakeMessenger()
    client = m.BotClient(messenger)
    user = m.User(5)
    inline = m.CallbackQuery('c', user, inline_message_id='i')
    m.Update(callback_query=inline).bind(client)
    assert await inline.edit_message_text('t') is True
    assert (messenger.last.inline_message_id, messenger.last.chat_id, messenger.last.message_id) == ('i', None, None)
    old = m.CallbackQuery('c', user, message=m.InaccessibleMessage(m.Chat(1, 'private'), 1))
    with pytest.raises(TypeError):
        await old.edit_message_text('t')
    with pytest.raises(TypeError):
        await old.edit_message_reply_markup()
    normal = m.CallbackQuery('c', user, message=m.Message(4, m.Chat(1, 'private')))
    m.Update(callback_query=normal).bind(client)
    await normal.edit_message_reply_markup(None)
    assert (messenger.last.message_id, messenger.last.text, messenger.last.caption) == (4, None, None)


async def test_client_files_arguments_and_on_sent(tmp_path):
    messenger = FakeMessenger()
    client = m.BotClient(messenger)
    path = tmp_path / 'a.bin'
    path.write_bytes(b'data')
    with path.open('rb') as handle:
        await client.send_photo(1, handle)
    assert messenger.last.media.content == m.UploadFile(b'data', 'a.bin')
    for content, expected in (
        (io.BytesIO(b'z'), m.UploadFile(b'z')),
        (bytearray(b'z'), m.UploadFile(b'z')),
        ('file_id', 'file_id'),
        (path, path),
    ):
        await client.send_document(1, content)
        assert messenger.last.media.content == expected
    await client.send_document(1, path, filename='new.bin')
    assert messenger.last.media.content == m.UploadFile(b'data', 'new.bin')
    await client.send_audio(1, m.UploadFile(b'z', 'old'), filename='new')
    assert messenger.last.media.content.filename == 'new'
    with pytest.raises(TypeError):
        await client.send_message(1, 'a', parse_mod='x')

    seen = []
    client.on_sent(lambda *args: 1 / 0)
    client.on_sent(lambda *args: seen.append(args))
    sent = await client.send_message('-10', 'a', message_thread_id=2)
    assert sent.get_bot() is client and sent.chat.id == -10
    await client.edit_message_text('b', chat_id=1, message_id=1)
    await client.send_rich(1, '# a', is_rtl=True)
    assert (messenger.last.rich, messenger.last.extra) == ('# a', {'is_rtl': True})
    messenger.fail_send = m.NetworkError('x')
    with pytest.raises(m.NetworkError):
        await client.send_message(1, 'a')
    assert seen == [(-10, 2)]
    assert await client.get_my_commands() == ()


# --- Приложение ---

def _text_update(text='hi', user_id=5):
    return m.Update(1, message=m.Message(1, m.Chat(user_id, 'private'), from_user=m.User(user_id), text=text))


async def test_process_update_groups_context_and_errors():
    app = m.Application(FakeMessenger())
    log, errors = [], []
    language = contextvars.ContextVar('language', default=None)

    async def first(update, context):
        language.set('ru')
        context.user_data['seen'] = True
        log.append(('first', context))

    async def broken(update, context):
        log.append(('broken', context))
        raise ValueError('boom')

    async def last(update, context):
        log.append(('last', language.get()))

    async def on_error(update, context):
        errors.append(context.error)
        raise RuntimeError('error handler is broken too')

    app.add_handler(m.MessageHandler(filters.TEXT, last), group=1)
    app.add_handler(m.MessageHandler(filters.PHOTO, broken), group=0)
    app.add_handler(m.MessageHandler(filters.TEXT, broken), group=0)
    app.add_handler(m.MessageHandler(filters.TEXT, _noop), group=0)
    app.add_handler(m.MessageHandler(filters.TEXT, first), group=-100)
    app.add_error_handler(on_error)
    with pytest.raises(TypeError):
        app.add_handler(object())

    await app.process_update(_text_update())
    assert [entry[0] for entry in log] == ['first', 'broken', 'last']
    assert log[0][1] is log[1][1]
    assert log[2][1] == 'ru'
    assert [str(e) for e in errors] == ['boom']
    assert app.user_data == {5: {'seen': True}}


async def test_edit_results_and_answer_arguments():
    messenger = FakeMessenger()
    client = m.BotClient(messenger)
    await client.edit_message_caption(chat_id=1, message_id=2)
    assert messenger.last.caption == ''
    inline = m.CallbackQuery('c', m.User(5), inline_message_id='i')
    m.Update(callback_query=inline).bind(client)
    await inline.edit_message_reply_markup()
    assert (messenger.last.inline_message_id, messenger.last.message_id) == ('i', None)
    assert await inline.answer('x', read_timeout=5) is True
    with pytest.raises(TypeError):
        await inline.answer('x', typo=5)

    async def edit(message):
        return m.Message(2, m.Chat(1, 'private'))

    messenger.edit = edit
    assert (await client.edit_message_text('t', chat_id=1, message_id=2)).get_bot() is client
    foreign = m.Message(3, m.Chat(1, 'private'), _client='other')
    m.Update(message=foreign).bind(client)
    assert foreign.get_bot() == 'other'


async def test_process_update_binds_client_and_stops_at_first_handler():
    messenger = FakeMessenger()
    app = m.Application(messenger)
    seen = []

    async def reply(update, context):
        await update.message.reply_text('ok')

    async def pressed(update, context):
        seen.append(context.matches[0].group(1))

    async def second(update, context):
        seen.append('second')

    app.add_handler(m.MessageHandler(filters.TEXT, reply))
    app.add_handler(m.MessageHandler(filters.TEXT, second))
    app.add_handler(m.CallbackQueryHandler(pressed, pattern='^go:(.+)'))
    app.add_handler(m.InlineQueryHandler(pressed, pattern='^ask (.+)'))
    await app.process_update(_text_update())
    assert messenger.last.text == 'ok'
    await app.process_update(m.Update(callback_query=m.CallbackQuery('c', m.User(5), data='go:1')))
    await app.process_update(m.Update(inline_query=m.InlineQuery('q', m.User(5), 'ask 2')))
    assert seen == ['1', '2']


async def test_dispatch_limits_concurrency():
    app = m.Application(FakeMessenger(), concurrent_updates=1)
    log, done = [], asyncio.Event()

    async def slow(update, context):
        log.append('start')
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        log.append('end')
        if len(log) == 4:
            done.set()

    app.add_handler(m.MessageHandler(filters.TEXT, slow))
    await app._dispatch(_text_update())
    await app._dispatch(_text_update())
    assert log == []
    await asyncio.wait_for(done.wait(), 5)
    assert log == ['start', 'end', 'start', 'end']


async def test_create_task_reports_errors():
    app = m.Application(FakeMessenger())
    errors = []

    async def on_error(update, context):
        errors.append((update, context.error))

    async def fail():
        raise ValueError('boom')

    app.add_error_handler(on_error)
    task = app.create_task(fail(), update='u', name='n')
    with pytest.raises(ValueError):
        await task
    assert task.get_name() == 'n' and isinstance(task.exception(), ValueError)
    assert errors == [('u', task.exception())]


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()
    asyncio.set_event_loop(None)


@pytest.mark.parametrize('close_loop', [True, False])
def test_run_order_and_stop(loop, close_loop):
    messenger = FakeMessenger()
    messenger.updates = [_text_update()]

    async def post_init(app):
        messenger.calls.append('post_init')

    async def post_shutdown(app):
        messenger.calls.append('post_shutdown')

    async def background():
        await asyncio.sleep(0.05)
        messenger.calls.append('background_done')

    async def slow(update, context):
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.05)
        context.application.create_task(background())
        messenger.calls.append('handler_done')

    app = m.Application(messenger, post_init=post_init, post_shutdown=post_shutdown)
    app.add_handler(m.MessageHandler(filters.TEXT, slow))
    app.run(close_loop=close_loop)
    assert messenger.calls == ['connect', 'post_init', 'listen', 'stop_listening', 'handler_done',
                               'background_done', 'close', 'post_shutdown']
    assert loop.is_closed() is close_loop


def test_run_post_init_failure(loop):
    messenger = FakeMessenger()

    async def post_init(app):
        raise ValueError('boom')

    async def post_shutdown(app):
        messenger.calls.append('post_shutdown')

    with pytest.raises(ValueError):
        m.Application(messenger, post_init=post_init, post_shutdown=post_shutdown).run()
    assert messenger.calls == ['connect', 'close', 'post_shutdown']


def test_layer_does_not_import_telegram():
    for name in LAYER_FILES:
        for node in ast.walk(ast.parse((ROOT / 'bot' / 'messengers' / f'{name}.py').read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            else:
                continue
            assert not [mod for mod in modules if mod.split('.')[0] in ('telegram', 'bot')], name
    code = ('import bot.messengers, sys; '
            'assert not any(n == "telegram" or n.startswith("telegram.") for n in sys.modules)')
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def test_load_messenger_rejects_service_modules():
    for name in ('base', 'router', 'simple', '../x', 'nope'):
        with pytest.raises(ValueError):
            m.load_messenger(name)


def test_command_handler_allows_bot_without_username():
    class NoUsernameMessenger(FakeMessenger):
        me = m.User(1, 'Bot', username=None, is_bot=True)

    client = m.BotClient(NoUsernameMessenger())
    handler = m.CommandHandler('start', lambda u, c: None)

    plain = m.Update(1, message=m.Message(
        1, m.Chat(5, 'private'), text='/start hi',
        entities=(m.TextEntity(m.TextEntity.BOT_COMMAND, 0, 6),),
    )).bind(client)
    targeted = m.Update(2, message=m.Message(
        2, m.Chat(5, 'private'), text='/start@other',
        entities=(m.TextEntity(m.TextEntity.BOT_COMMAND, 0, 12),),
    )).bind(client)

    assert handler.check_update(plain) == (['hi'], True)
    assert handler.check_update(targeted) is None


def test_run_continues_cleanup_when_stop_listening_fails(loop):
    class FailingStopMessenger(FakeMessenger):
        async def stop_listening(self):
            self.calls.append('stop_listening')
            raise m.NetworkError('down')

    messenger = FailingStopMessenger()
    messenger.updates = [_text_update()]

    async def post_shutdown(app):
        messenger.calls.append('post_shutdown')

    async def trigger_stop(update, context):
        os.kill(os.getpid(), signal.SIGTERM)

    app = m.Application(messenger, post_shutdown=post_shutdown)
    app.add_handler(m.MessageHandler(filters.TEXT, trigger_stop))
    app.run(close_loop=False)
    assert messenger.calls == ['connect', 'listen', 'stop_listening', 'close', 'post_shutdown']
