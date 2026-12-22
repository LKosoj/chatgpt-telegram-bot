"""Объекты слоя. Имена полей и методов те же, что у python-telegram-bot."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, ClassVar


class ParseMode(StrEnum):
    MARKDOWN = 'Markdown'
    MARKDOWN_V2 = 'MarkdownV2'
    HTML = 'HTML'


class ChatType(StrEnum):
    SENDER = 'sender'  # только inline-запросы
    PRIVATE = 'private'
    GROUP = 'group'
    SUPERGROUP = 'supergroup'
    CHANNEL = 'channel'


class ChatAction(StrEnum):
    TYPING = 'typing'
    UPLOAD_PHOTO = 'upload_photo'
    RECORD_VIDEO = 'record_video'
    UPLOAD_VIDEO = 'upload_video'
    RECORD_VOICE = 'record_voice'
    UPLOAD_VOICE = 'upload_voice'
    UPLOAD_DOCUMENT = 'upload_document'
    CHOOSE_STICKER = 'choose_sticker'
    FIND_LOCATION = 'find_location'
    RECORD_VIDEO_NOTE = 'record_video_note'
    UPLOAD_VIDEO_NOTE = 'upload_video_note'


class ChatMemberStatus(StrEnum):
    OWNER = 'creator'
    ADMINISTRATOR = 'administrator'
    MEMBER = 'member'
    RESTRICTED = 'restricted'
    LEFT = 'left'
    BANNED = 'kicked'


class CommandScope(StrEnum):
    ALL_GROUPS = 'all_group_chats'


@dataclass(frozen=True)
class Button:
    text: str
    callback_data: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class Keyboard:
    rows: tuple[tuple[Button, ...], ...]

    def __init__(self, rows: Iterable[Iterable[Button]]):
        object.__setattr__(self, 'rows', tuple(tuple(row) for row in rows))

    @property
    def inline_keyboard(self) -> tuple[tuple[Button, ...], ...]:
        return self.rows


@dataclass(frozen=True)
class ForceReply:
    force_reply: ClassVar[bool] = True

    selective: bool | None = None


@dataclass(frozen=True)
class TextEntity:
    """offset и length в единицах UTF-16."""
    BOT_COMMAND: ClassVar[str] = 'bot_command'

    type: str
    offset: int
    length: int
    url: str | None = None
    user: Any = field(default=None, hash=False)  # из telegramify приходит dict
    language: str | None = None
    custom_emoji_id: str | None = None
    unix_time: int | None = None
    date_time_format: str | None = None


@dataclass(frozen=True)
class BotCommand:
    command: str
    description: str


@dataclass(frozen=True)
class UploadFile:
    content: bytes
    filename: str | None = None


@dataclass(frozen=True)
class InlineArticle:
    id: str
    title: str
    text: str
    description: str | None = None
    reply_markup: Keyboard | None = None


@dataclass
class Attachment:
    file_id: str
    file_unique_id: str
    file_size: int | None = None
    file_name: str | None = None
    mime_type: str | None = None
    duration: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class User:
    id: int
    first_name: str = ''
    last_name: str | None = None
    username: str | None = None
    is_bot: bool = False
    language_code: str | None = None

    @property
    def full_name(self) -> str:
        return f'{self.first_name} {self.last_name}' if self.last_name else self.first_name

    @property
    def name(self) -> str:
        return f'@{self.username}' if self.username else self.full_name


def _require(client: Any) -> Any:
    if client is None:
        raise RuntimeError('This object has no client bound')
    return client


@dataclass
class Chat:
    id: int
    type: str
    title: str | None = None
    username: str | None = None
    _client: Any = field(default=None, repr=False, compare=False)

    async def send_action(self, action: str, message_thread_id: int | None = None, **extra: Any) -> bool:
        return await _require(self._client).send_chat_action(self.id, action, message_thread_id, **extra)


@dataclass
class ChatMember:
    status: str
    user: User
    is_member: bool | None = None


_UNSET: Any = object()  # «не передан» отличается от None


@dataclass(eq=False)
class Message:
    message_id: int
    chat: Chat
    date: datetime | None = None
    from_user: User | None = None
    text: str | None = None
    caption: str | None = None
    entities: tuple[TextEntity, ...] = ()
    caption_entities: tuple[TextEntity, ...] = ()
    reply_to_message: Message | None = None
    message_thread_id: int | None = None
    is_topic_message: bool = False
    media_group_id: str | None = None
    photo: tuple[Attachment, ...] = ()
    document: Attachment | None = None
    audio: Attachment | None = None
    voice: Attachment | None = None
    video: Attachment | None = None
    video_note: Attachment | None = None
    animation: Attachment | None = None
    via_bot: User | None = None
    quote: Any = None
    reply_markup: Any = None
    forward_origin: Any = None
    is_accessible: bool = True  # False — слишком старое сообщение под нажатой кнопкой
    _client: Any = field(default=None, repr=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Message):
            return NotImplemented
        return (self.message_id, self.chat.id) == (other.message_id, other.chat.id)

    def __hash__(self) -> int:
        return hash((self.message_id, self.chat.id))

    @property
    def chat_id(self) -> int:
        return self.chat.id

    @property
    def effective_attachment(self) -> Attachment | tuple[Attachment, ...] | None:
        return (self.animation or self.audio or self.document or self.photo
                or self.video or self.video_note or self.voice or None)

    def get_bot(self) -> Any:
        return _require(self._client)

    def parse_entities(self, types: list[str] | None = None) -> dict[TextEntity, str]:
        encoded = (self.text or '').encode('utf-16-le')
        return {
            entity: encoded[entity.offset * 2:(entity.offset + entity.length) * 2].decode('utf-16-le')
            for entity in self.entities
            if types is None or entity.type in types
        }

    def _reply_args(self, reply_to_message_id: int | None, message_thread_id: Any) -> dict[str, Any]:
        # Как библиотека: в группах ответ цитирует сообщение, тема форума наследуется
        if reply_to_message_id is None and self.chat.type != ChatType.PRIVATE:
            reply_to_message_id = self.message_id
        if message_thread_id is _UNSET:
            message_thread_id = self.message_thread_id if self.is_topic_message else None
        return {'reply_to_message_id': reply_to_message_id, 'message_thread_id': message_thread_id}

    async def reply_text(
        self, text: str, *, parse_mode: str | None = None, reply_markup: Any = None,
        entities: Any = None, disable_web_page_preview: bool | None = None,
        reply_to_message_id: int | None = None, message_thread_id: Any = _UNSET, **extra: Any,
    ) -> Message:
        return await self.get_bot().send_message(
            self.chat_id, text, parse_mode=parse_mode, reply_markup=reply_markup, entities=entities,
            disable_web_page_preview=disable_web_page_preview,
            **self._reply_args(reply_to_message_id, message_thread_id), **extra,
        )

    async def _reply_media(
        self, kind: str, media: Any, *, reply_to_message_id: int | None = None,
        message_thread_id: Any = _UNSET, **kwargs: Any,
    ) -> Message:
        send = getattr(self.get_bot(), f'send_{kind}')
        return await send(self.chat_id, media, **self._reply_args(reply_to_message_id, message_thread_id), **kwargs)

    async def reply_photo(self, photo: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('photo', photo, **kwargs)

    async def reply_document(self, document: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('document', document, **kwargs)

    async def reply_audio(self, audio: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('audio', audio, **kwargs)

    async def reply_voice(self, voice: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('voice', voice, **kwargs)

    async def reply_video(self, video: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('video', video, **kwargs)

    async def reply_animation(self, animation: Any = None, **kwargs: Any) -> Message:
        return await self._reply_media('animation', animation, **kwargs)

    async def reply_chat_action(self, action: str, message_thread_id: Any = _UNSET, **extra: Any) -> bool:
        thread = self._reply_args(None, message_thread_id)['message_thread_id']
        return await self.get_bot().send_chat_action(self.chat_id, action, thread, **extra)

    async def edit_text(
        self, text: str, parse_mode: str | None = None, reply_markup: Any = None,
        entities: Any = None, disable_web_page_preview: bool | None = None, **extra: Any,
    ) -> Any:
        return await self.get_bot().edit_message_text(
            text, chat_id=self.chat_id, message_id=self.message_id, parse_mode=parse_mode,
            reply_markup=reply_markup, entities=entities,
            disable_web_page_preview=disable_web_page_preview, **extra,
        )

    async def edit_reply_markup(self, reply_markup: Any = None, **extra: Any) -> Any:
        return await self.get_bot().edit_message_reply_markup(
            chat_id=self.chat_id, message_id=self.message_id, reply_markup=reply_markup, **extra,
        )

    async def edit_caption(
        self, caption: str | None = None, reply_markup: Any = None, parse_mode: str | None = None,
        caption_entities: Any = None, **extra: Any,
    ) -> Any:
        return await self.get_bot().edit_message_caption(
            chat_id=self.chat_id, message_id=self.message_id, caption=caption, reply_markup=reply_markup,
            parse_mode=parse_mode, caption_entities=caption_entities, **extra,
        )

    async def delete(self) -> bool:
        return await self.get_bot().delete_message(self.chat_id, self.message_id)

    async def set_reaction(self, reaction: Any = None) -> bool:
        return await self.get_bot().set_message_reaction(self.chat_id, self.message_id, reaction)


@dataclass
class InaccessibleMessage:
    """Слишком старое сообщение: отвечать на него и редактировать нельзя."""
    chat: Chat
    message_id: int
    _client: Any = field(default=None, repr=False, compare=False)

    @property
    def chat_id(self) -> int:
        return self.chat.id

    @property
    def is_accessible(self) -> bool:
        return False

    def get_bot(self) -> Any:
        return _require(self._client)


@dataclass
class CallbackQuery:
    id: str
    from_user: User
    data: str | None = None
    message: Message | InaccessibleMessage | None = None
    inline_message_id: str | None = None
    _client: Any = field(default=None, repr=False, compare=False)

    async def answer(
        self, text: str | None = None, show_alert: bool | None = None, url: str | None = None,
        cache_time: int | None = None, **extra: Any,
    ) -> Any:
        return await _require(self._client).answer_callback_query(
            self.id, text=text, show_alert=show_alert, url=url, cache_time=cache_time, **extra,
        )

    def _editable(self) -> Any:
        if self.message is None or isinstance(self.message, InaccessibleMessage):
            raise TypeError('Cannot edit an inaccessible message')
        return self.message

    async def edit_message_text(
        self, text: str, parse_mode: str | None = None, reply_markup: Any = None,
        entities: Any = None, disable_web_page_preview: bool | None = None, **extra: Any,
    ) -> Any:
        options = dict(parse_mode=parse_mode, reply_markup=reply_markup, entities=entities,
                       disable_web_page_preview=disable_web_page_preview, **extra)
        if self.inline_message_id:
            return await _require(self._client).edit_message_text(
                text, inline_message_id=self.inline_message_id, **options)
        return await self._editable().edit_text(text, **options)

    async def edit_message_reply_markup(self, reply_markup: Any = None, **extra: Any) -> Any:
        if self.inline_message_id:
            return await _require(self._client).edit_message_reply_markup(
                inline_message_id=self.inline_message_id, reply_markup=reply_markup, **extra)
        return await self._editable().edit_reply_markup(reply_markup=reply_markup, **extra)


@dataclass
class InlineQuery:
    id: str
    from_user: User
    query: str
    chat_type: str | None = None
    _client: Any = field(default=None, repr=False, compare=False)

    async def answer(self, results: Any, cache_time: int | None = None, **extra: Any) -> Any:
        return await _require(self._client).answer_inline_query(self.id, results, cache_time=cache_time, **extra)


def bind(obj: Any, client: Any) -> None:
    """Проставляет клиента объекту и вложенным; уже заданного не перетирает."""
    if not isinstance(obj, (Message, InaccessibleMessage, CallbackQuery, InlineQuery, Chat)):
        return
    if obj._client is None:
        obj._client = client
    for name in ('chat', 'reply_to_message', 'message'):
        bind(getattr(obj, name, None), client)


@dataclass
class Update:
    update_id: int = 0
    message: Message | None = None
    edited_message: Message | None = None
    callback_query: CallbackQuery | None = None
    inline_query: InlineQuery | None = None

    @property
    def effective_message(self) -> Message | None:
        if message := self.message or self.edited_message:
            return message
        pressed = self.callback_query.message if self.callback_query else None
        return None if isinstance(pressed, InaccessibleMessage) else pressed

    @property
    def effective_user(self) -> User | None:
        if message := self.message or self.edited_message:
            return message.from_user
        source = self.inline_query or self.callback_query
        return source.from_user if source else None

    @property
    def effective_chat(self) -> Chat | None:
        if message := self.message or self.edited_message:
            return message.chat
        if self.callback_query and self.callback_query.message:
            return self.callback_query.message.chat
        return None

    def bind(self, client: Any) -> Update:
        for obj in (self.message, self.edited_message, self.callback_query, self.inline_query):
            bind(obj, client)
        return self
