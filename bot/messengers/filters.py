"""Фильтры обновлений с семантикой telegram.ext.filters."""
from __future__ import annotations

from typing import Any

from .models import ChatType as _Type
from .models import Message, TextEntity


class BaseFilter:
    def check_update(self, update: Any) -> bool:
        # Как в библиотеке: без message/edited_message не проходит даже отрицание
        if not (getattr(update, 'message', None) or getattr(update, 'edited_message', None)):
            return False
        return bool(self._matches(update))

    def _matches(self, update: Any) -> bool:
        return self.filter(update.effective_message)

    def filter(self, message: Message) -> bool:
        raise NotImplementedError

    def __and__(self, other: BaseFilter) -> BaseFilter:
        return _Combined(lambda update: self.check_update(update) and other.check_update(update))

    def __or__(self, other: BaseFilter) -> BaseFilter:
        return _Combined(lambda update: self.check_update(update) or other.check_update(update))

    def __invert__(self) -> BaseFilter:
        return _Combined(lambda update: not self.check_update(update))


class MessageFilter(BaseFilter):
    """Наследники переопределяют filter(message)."""


class _Combined(BaseFilter):
    def __init__(self, matches):
        self._matches = matches


class _Predicate(MessageFilter):
    def __init__(self, predicate):
        self._predicate = predicate

    def filter(self, message: Message) -> bool:
        return bool(self._predicate(message))


ALL = _Predicate(lambda message: True)
TEXT = _Predicate(lambda message: message.text)
COMMAND = _Predicate(lambda message: message.entities
                     and message.entities[0].type == TextEntity.BOT_COMMAND and message.entities[0].offset == 0)
REPLY = _Predicate(lambda message: message.reply_to_message)
PHOTO = _Predicate(lambda message: message.photo)
AUDIO = _Predicate(lambda message: message.audio)
VOICE = _Predicate(lambda message: message.voice)
VIDEO = _Predicate(lambda message: message.video)
VIDEO_NOTE = _Predicate(lambda message: message.video_note)


def _chat_type(value: str) -> MessageFilter:
    return _Predicate(lambda message: message.chat.type == value)


class ChatType:
    PRIVATE = _chat_type(_Type.PRIVATE)
    GROUP = _chat_type(_Type.GROUP)
    SUPERGROUP = _chat_type(_Type.SUPERGROUP)


def _mime(prefix: str) -> MessageFilter:
    return _Predicate(lambda message: message.document and (message.document.mime_type or '').startswith(prefix))


class Document:
    ALL = _Predicate(lambda message: message.document)
    IMAGE = _mime('image/')
    AUDIO = _mime('audio/')
    VIDEO = _mime('video/')

    @staticmethod
    def MimeType(mime_type: str) -> MessageFilter:
        return _Predicate(lambda message: message.document and message.document.mime_type == mime_type)

    TXT: MessageFilter
    DOC: MessageFilter
    DOCX: MessageFilter


Document.TXT = Document.MimeType('text/plain')
Document.DOC = Document.MimeType('application/msword')
Document.DOCX = Document.MimeType('application/vnd.openxmlformats-officedocument.wordprocessingml.document')
