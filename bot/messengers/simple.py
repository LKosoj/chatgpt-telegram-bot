"""Общая часть простых мессенджеров (веб и т.п.), у которых нет своего API ботов.

Здесь номера сообщений, хранение файлов, устаревшие кнопки, ответ на вопрос бота и HTML.
Адаптеру остаётся start/stop/show/update.
"""
from __future__ import annotations

import asyncio
import functools
import html
import mimetypes
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ParamSpec, Protocol, TypeVar

import markdown2

from ..runtime_paths import runtime_data_dir
from .base import MessageEdit, Messenger, OutgoingMessage, RemoteFile
from .errors import BadRequest, MessengerError, NetworkError
from .models import (
    Attachment, BotCommand, Button, CallbackQuery, Chat, ChatType, ForceReply, Message, TextEntity, Update,
    UploadFile, User,
)

_MAX_REMEMBERED_MESSAGES = 2000
_PHOTO_MIMES = {'image/jpeg', 'image/png', 'image/webp', 'image/gif'}
_ENTITY_TAGS = {
    'bold': 'b', 'italic': 'i', 'underline': 'u', 'strikethrough': 's', 'code': 'code',
    'blockquote': 'blockquote', 'expandable_blockquote': 'blockquote',
}
_P = ParamSpec('_P')
_T = TypeVar('_T')


def _network_errors(method: Callable[_P, Awaitable[_T]]) -> Callable[_P, Coroutine[Any, Any, _T]]:
    """Любой сбой адаптера ядро должно увидеть как MessengerError."""
    @functools.wraps(method)
    async def call(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return await method(*args, **kwargs)
        except MessengerError:
            raise
        except Exception as error:
            raise NetworkError(f'{type(error).__name__}: {error}') from error
    return call


@dataclass(frozen=True)
class StoredFile:
    id: str
    name: str
    mime: str
    path: Path


@dataclass(frozen=True)
class Shown:
    """Как должно выглядеть сообщение бота у человека."""
    chat_id: int
    message_id: int  # номер выдаёт SimpleMessenger; свой номер адаптер сопоставляет сам
    text: str        # простой текст или Markdown
    html: str | None = None  # тот же текст с оформлением; содержимое НЕ проверено на безопасность
    buttons: list[list[Button]] = field(default_factory=list)
    file: StoredFile | None = None


class Inbox(Protocol):
    """Сюда адаптер передаёт то, что сделал человек.

    user_id — целое число. По нему бот находит историю, настройки и права доступа.
    NetworkError — бот останавливается и действие не принял.
    """

    async def receive(
        self, user_id: int, user_name: str, text: str = '', *,
        file_name: str | None = None, file_mime: str | None = None, file_content: bytes | None = None,
    ) -> int: ...

    async def press_button(self, user_id: int, user_name: str, message_id: int, data: str) -> bool: ...


class _LocalFile(RemoteFile):
    def __init__(self, file_id: str, path: Path):
        super().__init__(file_id, path.stat().st_size)
        self._path = path

    async def download_as_bytearray(self) -> bytearray:
        return bytearray(await asyncio.to_thread(self._path.read_bytes))


def _render(message: OutgoingMessage | MessageEdit, text: str | None) -> tuple[str, str | None]:
    """Текст и его HTML-вариант из любого способа оформления, который использует бот."""
    rich = getattr(message, 'rich', None)
    if rich:
        return rich, _markdown_html(rich)
    text = str(text or '')
    if message.entities:
        return text, _entities_html(text, message.entities).replace('\n', '<br>')
    mode = str(message.parse_mode or '').lower()
    if mode == 'html':
        return re.sub(r'<[^>]+>', '', text), text.replace('\n', '<br>')
    if mode.startswith('markdown'):
        # В Telegram *так* пишется жирный, а в обычном Markdown это курсив. Прячем одиночные звёздочки от
        # разбора, затем возвращаем их в код и теги, а в остальном тексте пары делаем жирными
        hidden = re.sub(r'(?<![*\\])\*(?!\*)(?:(?<=\S\*)|(?=\S))', '\ue000', text)
        html = re.sub(r'<(pre|code)\b.*?</\1>|<[^>]*>', lambda match: match[0].replace('\ue000', '*'),
                      _markdown_html(hidden), flags=re.S)
        html = re.sub(r'\ue000(?=\S)(?!<br)((?:[^\ue000\n]|(?<=<br />)\n)+)(?<=\S)\ue000', r'<strong>\1</strong>', html)
        return text, html.replace('\ue000', '*')
    return text, None


def _markdown_html(text: str) -> str:
    return str(markdown2.markdown(
        text, safe_mode='escape', extras=['fenced-code-blocks', 'tables', 'break-on-newline', 'strike', 'cuddled-lists'],
    ))


def _entities_html(text: str, entities: tuple[TextEntity, ...]) -> str:
    encoded = text.encode('utf-16-le')  # offset и length заданы в единицах UTF-16

    def plain(start: int, end: int) -> str:
        return encoded[start * 2:end * 2].decode('utf-16-le')

    def build(start: int, end: int, items: list[TextEntity]) -> str:
        result, position, index = [], start, 0
        while index < len(items):
            entity = items[index]
            stop = min(entity.offset + entity.length, end)
            index += 1
            first_nested = index
            while index < len(items) and items[index].offset < stop:
                index += 1
            inner = build(entity.offset, stop, items[first_nested:index])
            result += [html.escape(plain(position, entity.offset)), _wrap(entity, inner, plain(entity.offset, stop))]
            position = stop
        return ''.join(result) + html.escape(plain(position, end))

    return build(0, len(encoded) // 2, sorted(entities, key=lambda item: (item.offset, -item.length)))


def _wrap(entity: TextEntity, inner: str, raw: str) -> str:
    if tag := _ENTITY_TAGS.get(entity.type):
        return f'<{tag}>{inner}</{tag}>'
    if entity.type == 'spoiler':
        return f'<span class="tg-spoiler">{inner}</span>'
    if entity.type == 'pre':
        if entity.language:
            inner = f'<code class="language-{html.escape(entity.language)}">{inner}</code>'
        return f'<pre>{inner}</pre>'
    if entity.type in ('text_link', 'url'):
        return f'<a href="{html.escape(entity.url or raw)}">{inner}</a>'
    return inner


def _buttons(markup: Any) -> list[list[Button]]:
    rows = [
        [button for button in row if button.callback_data or button.url]
        for row in getattr(markup, 'inline_keyboard', ())
    ]
    return [row for row in rows if row]


def _local_path(value: str) -> Path | None:
    try:
        path = Path(value)
        return path if path.is_file() else None
    except (OSError, ValueError):  # например, слишком длинная строка
        return None


class SimpleMessenger(Messenger):
    """Обязательны start, stop, show и update. Остальное можно не поддерживать."""

    me = User(id=1, first_name='Bot', username='bot', is_bot=True)

    def __init__(self) -> None:
        self._dispatch: Callable[[Update], Awaitable[None]] | None = None
        self._last_id = 0
        self._messages: OrderedDict[tuple[int, int], tuple[Message, Shown | None]] = OrderedDict()
        self._force_reply: dict[int, int] = {}
        self._callback_chats: OrderedDict[str, int] = OrderedDict()
        self._files_dir = runtime_data_dir() / 'messenger_files'

    # --- Что реализует адаптер ---

    async def start(self, inbox: Inbox) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        """Вызывается и без start, и после неудачного start, и повторно."""
        raise NotImplementedError

    async def show(self, shown: Shown) -> None:
        raise NotImplementedError

    async def update(self, shown: Shown) -> None:
        raise NotImplementedError

    async def hide(self, chat_id: int, message_id: int) -> None:
        """Убрать сообщение."""

    async def show_draft(self, chat_id: int, text: str, html: str | None) -> None:
        """Показать ещё не дописанный ответ; следующий show в этот чат его заменяет."""

    async def typing(self, chat_id: int) -> None:
        """Показать, что бот печатает."""

    async def notify(self, chat_id: int, text: str) -> None:
        """Короткое всплывающее уведомление после нажатия кнопки."""

    async def show_commands(self, commands: list[tuple[str, str]]) -> None:
        """Список команд бота: (имя без «/», описание)."""

    # --- Жизненный цикл ---

    async def connect(self) -> None:
        self._files_dir.mkdir(parents=True, exist_ok=True)

    async def listen(self, dispatch: Callable[[Update], Awaitable[None]]) -> None:
        self._dispatch = dispatch
        await self.start(self)

    async def stop_listening(self) -> None:
        self._dispatch = None

    async def close(self) -> None:
        # Адаптер живёт до конца: пока дописываются ответы, их надо показывать
        await self.stop()

    # --- Inbox: действия человека ---

    def _listening(self) -> Callable[[Update], Awaitable[None]]:
        if self._dispatch is None:
            raise NetworkError('Messenger is not listening')
        return self._dispatch

    async def receive(
        self, user_id: int, user_name: str, text: str = '', *,
        file_name: str | None = None, file_mime: str | None = None, file_content: bytes | None = None,
    ) -> int:
        self._listening()
        message = self._new_message(user_id, User(id=user_id, first_name=user_name))
        if file_content is not None:
            file = await self._store_file(file_name or 'file', file_content, file_mime)
            main_type = file.mime.split('/')[0]
            kind = 'photo' if file.mime in _PHOTO_MIMES else main_type if main_type in ('audio', 'video') else 'document'
            self._attach(message, kind, file)
            message.caption = text or None
        else:
            message.text = text
            if command := re.match(r'/[a-zA-Z0-9_]{1,32}(?:@[a-zA-Z0-9_]+)?(?=\s|$)', text):
                message.entities = (TextEntity(TextEntity.BOT_COMMAND, 0, command.end()),)
        dispatch = self._listening()  # пока сохраняли файл, бот мог начать останавливаться
        # Бот просил ответить именно на его вопрос (ForceReply)
        if asked := self._messages.get((user_id, self._force_reply.pop(user_id, 0))):
            message.reply_to_message = replace(asked[0])
        self._remember(message, None)
        await dispatch(Update(update_id=self._next_id(), message=message))
        return message.message_id

    async def press_button(self, user_id: int, user_name: str, message_id: int, data: str) -> bool:
        """False — кнопка устарела (сообщение забыто или уже изменено)."""
        dispatch = self._listening()
        message, shown = self._messages.get((user_id, message_id), (None, None))
        if message is None or shown is None \
                or not any(button.callback_data == data for row in shown.buttons for button in row):
            return False
        callback_id = uuid.uuid4().hex
        self._callback_chats[callback_id] = user_id
        if len(self._callback_chats) > _MAX_REMEMBERED_MESSAGES:
            self._callback_chats.popitem(last=False)
        query = CallbackQuery(callback_id, User(id=user_id, first_name=user_name), data, replace(message))
        await dispatch(Update(update_id=self._next_id(), callback_query=query))
        return True

    # --- Запросы бота ---

    @_network_errors
    async def send(self, message: OutgoingMessage) -> Message:
        chat_id = int(message.chat_id)
        text, markup_html = _render(message, message.text)
        file, media = None, message.media
        if media:
            content = media.content
            if isinstance(content, str) and content.startswith(('http://', 'https://')):
                # Сами по чужой ссылке не ходим: показываем её человеку
                text, markup_html = f'{text}\n{content}'.strip(), None
            else:
                file = await self._media_file(content)
        sent = self._new_message(chat_id, self.me)
        if media is None or file is None:
            sent.text = text or None
        else:
            sent.caption = text or None
            self._attach(sent, media.kind, file)
        shown = Shown(chat_id, sent.message_id, text, markup_html, _buttons(message.reply_markup), file)
        if shown.buttons:
            sent.reply_markup = message.reply_markup
        await self.show(shown)
        if isinstance(message.reply_markup, ForceReply):
            self._force_reply[chat_id] = sent.message_id
        self._remember(sent, shown)
        return sent

    @_network_errors
    async def edit(self, message: MessageEdit) -> Message:
        # Для inline-сообщений записи нет: тот же отказ
        chat_id, message_id = int(message.chat_id or 0), int(message.message_id or 0)
        stored, shown = self._messages.get((chat_id, message_id), (None, None))
        if stored is None or shown is None:
            raise BadRequest('Message to edit not found')
        if message.text is None and message.caption is None:
            text, markup_html = shown.text, shown.html
        else:
            text, markup_html = _render(message, message.text if message.text is not None else message.caption)
        shown = Shown(chat_id, message_id, text, markup_html, _buttons(message.reply_markup), shown.file)
        edited = replace(stored, reply_markup=message.reply_markup if shown.buttons else None)
        if shown.file:
            edited.caption = text
        else:
            edited.text = text
        await self.update(shown)
        self._remember(edited, shown)
        return edited

    @_network_errors
    async def delete(self, chat_id: int | str, message_id: int) -> None:
        self._messages.pop((int(chat_id), int(message_id)), None)
        await self.hide(int(chat_id), int(message_id))

    @_network_errors
    async def draft(self, message: OutgoingMessage, draft_id: int) -> None:
        await self.show_draft(int(message.chat_id), *_render(message, message.text))

    @_network_errors
    async def chat_action(
        self, chat_id: int | str, action: str, message_thread_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        await self.typing(int(chat_id))

    @_network_errors
    async def answer_callback(
        self, callback_id: str, text: str | None = None, show_alert: bool | None = None,
        url: str | None = None, cache_time: int | None = None,
    ) -> None:
        asked_chat = self._callback_chats.pop(callback_id, None)
        if asked_chat is not None and text:
            await self.notify(asked_chat, text)

    @_network_errors
    async def set_commands(
        self, commands: list[BotCommand], scope: str | None = None, language_code: str | None = None,
    ) -> None:
        # Бот присылает список ещё и для групп и для каждого языка отдельно
        if not scope and not language_code:
            await self.show_commands([(c.command, c.description) for c in commands])

    @_network_errors
    async def get_file(self, file_id: str) -> RemoteFile:
        return _LocalFile(file_id, self._file_path(file_id))

    # --- Сообщения и файлы ---

    def _next_id(self) -> int:
        # От времени, чтобы после перезапуска номера не повторились: по ним бот хранит файлы и ответы
        self._last_id = max(self._last_id + 1, int(time.time()))
        return self._last_id

    def _new_message(self, chat_id: int, sender: User) -> Message:
        return Message(
            message_id=self._next_id(), chat=Chat(id=chat_id, type=ChatType.PRIVATE),
            date=datetime.now(timezone.utc).replace(microsecond=0), from_user=sender,
        )

    def _remember(self, message: Message, shown: Shown | None) -> None:
        # Вложенные ответы на ответы не копим
        self._messages[(message.chat_id, message.message_id)] = (replace(message, reply_to_message=None), shown)
        if len(self._messages) > _MAX_REMEMBERED_MESSAGES:
            self._messages.popitem(last=False)

    @staticmethod
    def _attach(message: Message, kind: str, file: StoredFile) -> None:
        info = Attachment(file.id, file.id, file.path.stat().st_size)
        if kind == 'photo':
            info.width = info.height = 0
            message.photo = (info,)
            return
        info.mime_type = file.mime
        if kind != 'voice':
            info.file_name = file.name
        if kind != 'document':
            info.duration = 0
        if kind in ('video', 'animation'):
            info.width = info.height = 0
        setattr(message, kind, info)

    async def _media_file(self, content: Any) -> StoredFile:
        """content: UploadFile, путь к локальному файлу или id уже сохранённого."""
        if isinstance(content, UploadFile):
            # Имя по умолчанию как у python-telegram-bot: от него зависят mime и показ картинки
            name, data = content.filename or 'application.octet-stream', content.content
        elif path := _local_path(str(content)):
            name, data = path.name, await asyncio.to_thread(path.read_bytes)
        else:
            path = self._file_path(str(content))
            return StoredFile(
                str(content), path.name, mimetypes.guess_type(path.name)[0] or 'application/octet-stream', path,
            )
        return await self._store_file(name, data, mimetypes.guess_type(name, strict=False)[0])

    async def _store_file(self, name: str, content: bytes, mime: str | None) -> StoredFile:
        file_id = uuid.uuid4().hex
        suffix = re.search(r'\.[A-Za-z0-9]{1,10}$', name)
        path = self._files_dir / f'{file_id}{suffix[0] if suffix else ""}'
        await asyncio.to_thread(path.write_bytes, content)
        return StoredFile(file_id, name, mime or mimetypes.guess_type(name)[0] or 'application/octet-stream', path)

    def _file_path(self, file_id: str) -> Path:
        paths = list(self._files_dir.glob(f'{file_id}*')) if re.fullmatch(r'[0-9a-f]{32}', file_id) else []
        if not paths:
            raise BadRequest('File not found')
        return paths[0]
