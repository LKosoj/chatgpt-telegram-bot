"""Мост между ботом и любым Messenger.

Бот и плагины работают через python-telegram-bot. Библиотека отправляет все запросы через один
заменяемый объект BaseRequest; мост встаёт на его место и вместо сети вызывает Messenger, а
действия человека отдаёт в ответ на getUpdates. Поэтому остальной код о замене не знает.
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import time
import uuid
from collections import OrderedDict
from typing import Any

import markdown2
from telegram import Message
from telegram.request import BaseRequest

from ..runtime_paths import runtime_data_dir
from .base import Button, Messenger, OutgoingMessage, StoredFile

logger = logging.getLogger(__name__)

# Токен нужен библиотеке только по форме: в сеть он не уходит
BRIDGE_TOKEN = '1:local'
_BOT_USER = {'id': 1, 'is_bot': True, 'first_name': 'Bot', 'username': 'bot'}
_MAX_REMEMBERED_MESSAGES = 2000
_MEDIA_FIELDS = {
    'sendPhoto': 'photo', 'sendDocument': 'document', 'sendAnimation': 'animation', 'sendAudio': 'audio',
    'sendVoice': 'voice', 'sendVideo': 'video',
}
_PHOTO_MIMES = {'image/jpeg', 'image/png', 'image/webp', 'image/gif'}


class _ApiError(Exception):
    """Ответ «400 Bad Request»: бот уже умеет обрабатывать такие отказы Telegram."""


def _render(params: dict[str, Any], text_key: str = 'text') -> tuple[str, str | None]:
    """Текст и его HTML-вариант из любого способа оформления, который использует бот."""
    rich = params.get('rich_message')
    if rich:
        return rich['markdown'], _markdown_html(rich['markdown'])
    text = str(params.get(text_key) or '')
    entities = params.get('entities') or params.get('caption_entities')
    if entities:
        message = Message.de_json(
            {'message_id': 1, 'date': 0, 'chat': {'id': 1, 'type': 'private'}, 'text': text, 'entities': entities},
            None,
        )
        return text, message.text_html.replace('\n', '<br>')
    mode = str(params.get('parse_mode') or '').lower()
    if mode == 'html':
        return re.sub(r'<[^>]+>', '', text), text.replace('\n', '<br>')
    if mode.startswith('markdown'):
        # В Telegram *так* пишется жирный, а в обычном Markdown это курсив
        text = re.sub(r'(?<![*\\])\*([^*\n]+)\*(?!\*)', r'**\1**', text)
        return text, _markdown_html(text)
    return text, None


def _markdown_html(text: str) -> str:
    return str(markdown2.markdown(
        text, safe_mode='escape', extras=['fenced-code-blocks', 'tables', 'break-on-newline', 'strike', 'cuddled-lists'],
    ))


def _buttons(markup: Any) -> list[list[Button]]:
    rows = [
        [
            Button(item['text'], item.get('callback_data'), item.get('url'))
            for item in row if item.get('callback_data') or item.get('url')
        ]
        for row in (markup or {}).get('inline_keyboard', [])
    ]
    return [row for row in rows if row]


class MessengerBridge(BaseRequest):
    def __init__(self, messenger: Messenger):
        self.messenger = messenger
        self._started = False
        self._updates: list[dict[str, Any]] = []
        self._updates_changed = asyncio.Condition()
        self._last_id = 0
        self._messages: OrderedDict[tuple[int, int], tuple[dict[str, Any], OutgoingMessage | None]] = OrderedDict()
        self._force_reply: dict[int, int] = {}
        self._callback_chats: OrderedDict[str, int] = OrderedDict()
        self._files_dir = runtime_data_dir() / 'messenger_files'

    # --- BaseRequest ---

    @property
    def read_timeout(self) -> float | None:
        return None

    async def initialize(self) -> None:
        # Библиотека вызывает это дважды: для запросов и для getUpdates
        if not self._started:
            self._started = True
            self._files_dir.mkdir(parents=True, exist_ok=True)
            await self.messenger.start(self)

    async def shutdown(self) -> None:
        if self._started:
            self._started = False
            await self.messenger.stop()

    async def do_request(self, url, method, request_data=None, *args, **kwargs) -> tuple[int, bytes]:
        endpoint = url.rsplit('/', 1)[-1]
        params = dict(request_data.parameters) if request_data else {}
        try:
            result = await self._call(endpoint, params, request_data)
        except _ApiError as exc:
            return 400, json.dumps({'ok': False, 'error_code': 400, 'description': str(exc)}).encode()
        return 200, json.dumps({'ok': True, 'result': result}).encode()

    # --- Inbox: действия человека ---

    async def receive(
        self, user_id: int, user_name: str, text: str = '', *,
        file_name: str | None = None, file_mime: str | None = None, file_content: bytes | None = None,
    ) -> int:
        message = self._message(user_id, {'id': user_id, 'is_bot': False, 'first_name': user_name})
        if file_content is not None:
            file = await self._store_file(file_name or 'file', file_content, file_mime)
            main_type = file.mime.split('/')[0]
            kind = 'photo' if file.mime in _PHOTO_MIMES else main_type if main_type in ('audio', 'video') else 'document'
            message.update(self._media(kind, file, len(file_content)))
            if text:
                message['caption'] = text
        else:
            message['text'] = text
            command = re.match(r'/\w+', text)
            if command:
                message['entities'] = [{'type': 'bot_command', 'offset': 0, 'length': command.end()}]
        # Бот просил ответить именно на его вопрос (ForceReply)
        asked = self._messages.get((user_id, self._force_reply.pop(user_id, 0)))
        if asked:
            message['reply_to_message'] = asked[0]
        self._remember(message, None)
        await self._push_update({'message': message})
        return message['message_id']

    async def press_button(self, user_id: int, user_name: str, message_id: int, data: str) -> bool:
        """False — кнопка устарела (сообщение забыто или уже изменено)."""
        message, shown = self._messages.get((user_id, message_id), (None, None))
        if shown is None or not any(button.data == data for row in shown.buttons for button in row):
            return False
        callback_id = uuid.uuid4().hex
        self._callback_chats[callback_id] = user_id
        if len(self._callback_chats) > _MAX_REMEMBERED_MESSAGES:
            self._callback_chats.popitem(last=False)
        await self._push_update({'callback_query': {
            'id': callback_id, 'chat_instance': str(user_id), 'data': data, 'message': message,
            'from': {'id': user_id, 'is_bot': False, 'first_name': user_name},
        }})
        return True

    # --- Запросы бота ---

    async def _call(self, endpoint: str, params: dict[str, Any], request_data) -> Any:
        if endpoint == 'getUpdates':
            return await self._get_updates(params)
        if endpoint == 'getMe':
            return _BOT_USER
        if endpoint == 'getMyCommands':
            return []
        if endpoint == 'getFile':
            return self._get_file(str(params.get('file_id')))
        chat_id = int(params.get('chat_id') or 0)
        if endpoint in ('sendMessage', 'sendRichMessage'):
            text, html = _render(params)
            return await self._send(chat_id, params, text, html)
        if endpoint in _MEDIA_FIELDS:
            return await self._send_media(chat_id, _MEDIA_FIELDS[endpoint], params, request_data)
        if endpoint in ('editMessageText', 'editMessageCaption', 'editMessageReplyMarkup'):
            return await self._edit(endpoint, chat_id, params)
        if endpoint == 'sendRichMessageDraft':
            await self.messenger.draft(chat_id, *_render(params))
        elif endpoint == 'deleteMessage':
            self._messages.pop((chat_id, int(params['message_id'])), None)
            await self.messenger.delete(chat_id, int(params['message_id']))
        elif endpoint == 'sendChatAction':
            await self.messenger.typing(chat_id)
        elif endpoint == 'answerCallbackQuery':
            asked_chat = self._callback_chats.pop(str(params.get('callback_query_id')), None)
            if asked_chat is not None and params.get('text'):
                await self.messenger.notify(asked_chat, params['text'])
        elif endpoint == 'setMyCommands':
            # Бот присылает список ещё и для групп и для каждого языка отдельно
            if not params.get('scope') and not params.get('language_code'):
                await self.messenger.set_commands([(c['command'], c['description']) for c in params['commands']])
        elif endpoint != 'deleteWebhook':
            logger.info('Messenger bridge: %s is not supported', endpoint)
            raise _ApiError(f'{endpoint} is not supported by this messenger')
        return True

    async def _get_updates(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Как в Telegram: обновление выдаётся, пока его не подтвердят следующим offset."""
        offset = int(params.get('offset') or 0)
        async with self._updates_changed:
            self._updates = [update for update in self._updates if update['update_id'] >= offset]
            if not self._updates:
                try:
                    await asyncio.wait_for(
                        self._updates_changed.wait_for(lambda: self._updates), float(params.get('timeout') or 0),
                    )
                except asyncio.TimeoutError:
                    pass
            return list(self._updates)

    async def _push_update(self, update: dict[str, Any]) -> None:
        async with self._updates_changed:
            self._updates.append({'update_id': self._next_id(), **update})
            self._updates_changed.notify_all()

    async def _send(
        self, chat_id: int, params: dict[str, Any], text: str, html: str | None,
        file: StoredFile | None = None, media: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message = self._message(chat_id, _BOT_USER)
        message.update(media or {})
        if text:
            message['caption' if media else 'text'] = text
        markup = params.get('reply_markup') or {}
        shown = OutgoingMessage(chat_id, message['message_id'], text, html, _buttons(markup), file)
        if shown.buttons:
            message['reply_markup'] = markup
        await self.messenger.send(shown)
        if markup.get('force_reply'):
            self._force_reply[chat_id] = message['message_id']
        self._remember(message, shown)
        return message

    async def _send_media(self, chat_id: int, kind: str, params: dict[str, Any], request_data) -> dict[str, Any]:
        text, html = _render(params, 'caption')
        uploads = request_data.multipart_data if request_data else {}
        value = str(params.get(kind) or '')
        upload = uploads.get(value.removeprefix('attach://') or kind)
        if upload is None and value.startswith(('http://', 'https://')):
            # Сами по чужой ссылке не ходим: показываем её человеку
            return await self._send(chat_id, params, f'{text}\n{value}'.strip(), None)
        if upload is not None:
            name, content, mime = upload
            content = content if isinstance(content, bytes) else await asyncio.to_thread(content.read)
            file = await self._store_file(name, content, mime)
        else:
            path = self._file_path(value)
            file = StoredFile(value, path.name, mimetypes.guess_type(path.name)[0] or 'application/octet-stream', path)
        size = file.path.stat().st_size
        return await self._send(chat_id, params, text, html, file, self._media(kind, file, size))

    async def _edit(self, endpoint: str, chat_id: int, params: dict[str, Any]) -> dict[str, Any]:
        message_id = int(params.get('message_id') or 0)
        message, shown = self._messages.get((chat_id, message_id), (None, None))
        if message is None or shown is None:
            raise _ApiError('Message to edit not found')
        if endpoint == 'editMessageReplyMarkup':
            text, html = shown.text, shown.html
        else:
            text, html = _render(params, 'caption' if endpoint == 'editMessageCaption' else 'text')
        markup = params.get('reply_markup') or {}
        shown = OutgoingMessage(chat_id, message_id, text, html, _buttons(markup), shown.file)
        message = {key: value for key, value in message.items() if key != 'reply_markup'}
        message['caption' if shown.file else 'text'] = text
        if shown.buttons:
            message['reply_markup'] = markup
        await self.messenger.edit(shown)
        self._remember(message, shown)
        return message

    # --- Сообщения и файлы ---

    def _next_id(self) -> int:
        # От времени, чтобы после перезапуска номера не повторились: по ним бот хранит файлы и ответы
        self._last_id = max(self._last_id + 1, int(time.time()))
        return self._last_id

    def _message(self, chat_id: int, sender: dict[str, Any]) -> dict[str, Any]:
        return {
            'message_id': self._next_id(), 'date': int(time.time()), 'from': sender,
            'chat': {'id': chat_id, 'type': 'private', 'first_name': 'User'},
        }

    def _remember(self, message: dict[str, Any], shown: OutgoingMessage | None) -> None:
        # Вложенные ответы на ответы не копим
        message = {key: value for key, value in message.items() if key != 'reply_to_message'}
        self._messages[(message['chat']['id'], message['message_id'])] = (message, shown)
        if len(self._messages) > _MAX_REMEMBERED_MESSAGES:
            self._messages.popitem(last=False)

    @staticmethod
    def _media(kind: str, file: StoredFile, size: int) -> dict[str, Any]:
        info = {'file_id': file.id, 'file_unique_id': file.id, 'file_size': size}
        if kind == 'photo':
            return {'photo': [{**info, 'width': 0, 'height': 0}]}
        info['mime_type'] = file.mime
        if kind != 'voice':
            info['file_name'] = file.name
        if kind != 'document':
            info['duration'] = 0
        if kind in ('video', 'animation'):
            info.update(width=0, height=0)
        return {kind: info}

    async def _store_file(self, name: str, content: bytes, mime: str | None) -> StoredFile:
        file_id = uuid.uuid4().hex
        suffix = re.search(r'\.[A-Za-z0-9]{1,10}$', name)
        path = self._files_dir / f'{file_id}{suffix[0] if suffix else ""}'
        await asyncio.to_thread(path.write_bytes, content)
        return StoredFile(file_id, name, mime or mimetypes.guess_type(name)[0] or 'application/octet-stream', path)

    def _file_path(self, file_id: str):
        paths = list(self._files_dir.glob(f'{file_id}*')) if re.fullmatch(r'[0-9a-f]{32}', file_id) else []
        if not paths:
            raise _ApiError('File not found')
        return paths[0]

    def _get_file(self, file_id: str) -> dict[str, Any]:
        path = self._file_path(file_id)
        # Локальный путь библиотека читает с диска сама
        return {'file_id': file_id, 'file_unique_id': file_id, 'file_size': path.stat().st_size, 'file_path': str(path)}
