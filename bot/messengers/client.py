"""То, что ядро получает как application.bot / context.bot."""
from __future__ import annotations

import asyncio
import io
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .base import MediaContent, MessageEdit, Messenger, OutgoingMessage, RemoteFile
from .models import BotCommand, ChatMember, InlineArticle, Message, UploadFile, bind

logger = logging.getLogger(__name__)

# Таймауты и редкие параметры, которые клиент передаёт адаптеру как есть
_EXTRA = {'read_timeout', 'write_timeout', 'connect_timeout', 'pool_timeout', 'api_kwargs', 'allow_sending_without_reply'}


def _extra(extra: dict[str, Any]) -> dict[str, Any]:
    if unknown := extra.keys() - _EXTRA:
        raise TypeError(f'Unexpected arguments: {", ".join(sorted(unknown))}')
    return {key: value for key, value in extra.items() if value is not None}


def _chat_id(chat_id: Any) -> Any:
    # Напоминания берут chat_id из БД строкой
    if isinstance(chat_id, str) and chat_id.removeprefix('-').isdecimal():
        return int(chat_id)
    return chat_id


async def _upload(content: Any, filename: str | None) -> Any:
    if isinstance(content, UploadFile):
        return UploadFile(content.content, filename or content.filename)
    if hasattr(content, 'read'):
        name = getattr(content, 'name', None)
        if filename is None and isinstance(name, (str, os.PathLike)):
            filename = os.path.basename(name)
        data = content.read() if isinstance(content, io.BytesIO) else await asyncio.to_thread(content.read)
        return UploadFile(data, filename)
    if isinstance(content, (bytes, bytearray)):
        return UploadFile(bytes(content), filename)
    if filename and isinstance(content, os.PathLike):
        return UploadFile(await asyncio.to_thread(Path(content).read_bytes), filename)
    return content


class BotClient:
    def __init__(self, messenger: Messenger):
        self.messenger = messenger
        self._sent_callbacks: list[Callable[[Any, int | None], None]] = []

    @property
    def id(self) -> int:
        return self._me.id

    @property
    def username(self) -> str | None:
        return self._me.username

    @property
    def _me(self):
        me = getattr(self.messenger, 'me', None)
        if me is None:
            raise RuntimeError('Messenger is not connected')
        return me

    def on_sent(self, callback: Callable[[Any, int | None], None]) -> None:
        """callback(chat_id, message_thread_id) после каждого нового сообщения (кроме send_rich)."""
        self._sent_callbacks.append(callback)

    def _bound(self, message: Any) -> Any:
        bind(message, self)
        return message

    async def _send(self, message: OutgoingMessage) -> Message:
        sent = self._bound(await self.messenger.send(message))
        if message.rich is None:
            for callback in self._sent_callbacks:
                try:
                    callback(message.chat_id, message.message_thread_id)
                except Exception:
                    logger.exception('on_sent callback failed')
        return sent

    async def send_message(
        self, chat_id: int | str, text: str, parse_mode: str | None = None, reply_markup: Any = None,
        entities: Any = None, disable_web_page_preview: bool | None = None,
        reply_to_message_id: int | None = None, message_thread_id: int | None = None, **extra: Any,
    ) -> Message:
        return await self._send(OutgoingMessage(
            _chat_id(chat_id), text=text, parse_mode=parse_mode, entities=tuple(entities or ()),
            reply_markup=reply_markup, disable_web_page_preview=disable_web_page_preview,
            reply_to_message_id=reply_to_message_id, message_thread_id=message_thread_id, extra=_extra(extra),
        ))

    async def _send_media(
        self, kind: str, chat_id: int | str, content: Any, caption: str | None = None,
        parse_mode: str | None = None, caption_entities: Any = None, filename: str | None = None,
        reply_markup: Any = None, reply_to_message_id: int | None = None,
        message_thread_id: int | None = None, **extra: Any,
    ) -> Message:
        return await self._send(OutgoingMessage(
            _chat_id(chat_id), text=caption, parse_mode=parse_mode, entities=tuple(caption_entities or ()),
            media=MediaContent(kind, await _upload(content, filename)), reply_markup=reply_markup,
            reply_to_message_id=reply_to_message_id, message_thread_id=message_thread_id, extra=_extra(extra),
        ))

    async def send_photo(self, chat_id: int | str, photo: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('photo', chat_id, photo, *args, **kwargs)

    async def send_document(self, chat_id: int | str, document: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('document', chat_id, document, *args, **kwargs)

    async def send_audio(self, chat_id: int | str, audio: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('audio', chat_id, audio, *args, **kwargs)

    async def send_voice(self, chat_id: int | str, voice: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('voice', chat_id, voice, *args, **kwargs)

    async def send_video(self, chat_id: int | str, video: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('video', chat_id, video, *args, **kwargs)

    async def send_animation(self, chat_id: int | str, animation: Any, *args: Any, **kwargs: Any) -> Message:
        return await self._send_media('animation', chat_id, animation, *args, **kwargs)

    async def send_rich(
        self, chat_id: int | str, markdown: str, message_thread_id: int | None = None,
        reply_to_message_id: int | None = None, reply_markup: Any = None, is_rtl: bool | None = None,
        skip_entity_detection: bool | None = None, **extra: Any,
    ) -> Message:
        options = {'is_rtl': is_rtl, 'skip_entity_detection': skip_entity_detection}
        return await self._send(OutgoingMessage(
            _chat_id(chat_id), rich=markdown, reply_markup=reply_markup,
            reply_to_message_id=reply_to_message_id, message_thread_id=message_thread_id,
            extra=_extra(extra) | {key: value for key, value in options.items() if value is not None},
        ))

    async def send_rich_draft(
        self, chat_id: int | str, draft_id: int, markdown: str, message_thread_id: int | None = None,
        is_rtl: bool | None = None, skip_entity_detection: bool | None = None, **extra: Any,
    ) -> bool:
        options = {'is_rtl': is_rtl, 'skip_entity_detection': skip_entity_detection}
        await self.messenger.draft(OutgoingMessage(
            _chat_id(chat_id), rich=markdown, message_thread_id=message_thread_id,
            extra=_extra(extra) | {key: value for key, value in options.items() if value is not None},
        ), draft_id)
        return True

    async def send_chat_action(
        self, chat_id: int | str, action: str, message_thread_id: int | None = None, **extra: Any,
    ) -> bool:
        await self.messenger.chat_action(_chat_id(chat_id), action, message_thread_id, _extra(extra))
        return True

    async def _edit(self, edit: MessageEdit) -> Message | bool:
        message = await self.messenger.edit(edit)
        return True if message is None else self._bound(message)

    async def edit_message_text(
        self, text: str, chat_id: int | str | None = None, message_id: int | None = None,
        inline_message_id: str | None = None, parse_mode: str | None = None, reply_markup: Any = None,
        entities: Any = None, disable_web_page_preview: bool | None = None, **extra: Any,
    ) -> Message | bool:
        return await self._edit(MessageEdit(
            _chat_id(chat_id), message_id, inline_message_id, text=text, parse_mode=parse_mode,
            entities=tuple(entities or ()), reply_markup=reply_markup,
            disable_web_page_preview=disable_web_page_preview, extra=_extra(extra),
        ))

    async def edit_message_caption(
        self, chat_id: int | str | None = None, message_id: int | None = None,
        inline_message_id: str | None = None, caption: str | None = None, reply_markup: Any = None,
        parse_mode: str | None = None, caption_entities: Any = None, **extra: Any,
    ) -> Message | bool:
        return await self._edit(MessageEdit(
            _chat_id(chat_id), message_id, inline_message_id, caption=caption or '', parse_mode=parse_mode,
            entities=tuple(caption_entities or ()), reply_markup=reply_markup, extra=_extra(extra),
        ))

    async def edit_message_reply_markup(
        self, chat_id: int | str | None = None, message_id: int | None = None,
        inline_message_id: str | None = None, reply_markup: Any = None, **extra: Any,
    ) -> Message | bool:
        return await self._edit(MessageEdit(
            _chat_id(chat_id), message_id, inline_message_id, reply_markup=reply_markup, extra=_extra(extra),
        ))

    async def delete_message(self, chat_id: int | str, message_id: int) -> bool:
        await self.messenger.delete(_chat_id(chat_id), message_id)
        return True

    async def get_file(self, file_id: str) -> RemoteFile:
        return await self.messenger.get_file(file_id)

    async def get_my_commands(self, scope: str | None = None, language_code: str | None = None) -> tuple[BotCommand, ...]:
        return tuple(await self.messenger.get_commands(scope, language_code))

    async def set_my_commands(
        self, commands: Any, scope: str | None = None, language_code: str | None = None, **extra: Any,
    ) -> bool:
        _extra(extra)  # таймауты меню адаптеру не нужны
        await self.messenger.set_commands(list(commands), scope, language_code)
        return True

    async def get_chat_member(self, chat_id: int | str, user_id: int) -> ChatMember:
        return await self.messenger.get_chat_member(_chat_id(chat_id), user_id)

    async def answer_callback_query(
        self, callback_query_id: str, text: str | None = None, show_alert: bool | None = None,
        url: str | None = None, cache_time: int | None = None, **extra: Any,
    ) -> bool:
        _extra(extra)
        await self.messenger.answer_callback(callback_query_id, text, show_alert, url, cache_time)
        return True

    async def answer_inline_query(
        self, inline_query_id: str, results: list[InlineArticle], cache_time: int | None = None, **extra: Any,
    ) -> bool:
        _extra(extra)
        await self.messenger.answer_inline(inline_query_id, list(results), cache_time)
        return True

    async def set_message_reaction(self, chat_id: int | str, message_id: int, reaction: Any) -> bool:
        return await self.messenger.set_reaction(_chat_id(chat_id), message_id, reaction)
