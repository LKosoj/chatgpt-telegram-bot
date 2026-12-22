"""Контракт адаптера мессенджера."""
from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import BadRequest
from .models import BotCommand, ChatMember, InlineArticle, Message, Update, UploadFile, User


@dataclass
class MediaContent:
    kind: str  # photo | document | audio | voice | video | animation
    content: str | os.PathLike | UploadFile  # str: URL, file_id или путь


@dataclass
class OutgoingMessage:
    chat_id: int | str
    text: str | None = None
    parse_mode: str | None = None
    entities: tuple = ()
    rich: str | None = None  # Markdown целиком
    media: MediaContent | None = None
    reply_markup: Any = None
    reply_to_message_id: int | None = None
    message_thread_id: int | None = None
    disable_web_page_preview: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MessageEdit:
    """Если text и caption равны None, меняется только клавиатура."""
    chat_id: int | str | None = None
    message_id: int | None = None
    inline_message_id: str | None = None
    text: str | None = None
    caption: str | None = None
    parse_mode: str | None = None
    entities: tuple = ()
    reply_markup: Any = None
    disable_web_page_preview: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class RemoteFile:
    def __init__(self, file_id: str, file_size: int | None = None):
        self.file_id = file_id
        self.file_size = file_size

    async def download_as_bytearray(self) -> bytearray:
        raise NotImplementedError

    async def download_to_drive(self, path: str | os.PathLike) -> Path:
        content = await self.download_as_bytearray()
        target = Path(path)
        await asyncio.to_thread(target.write_bytes, content)
        return target


class Messenger:
    """Обязательны send и edit, остальное можно не поддерживать."""

    me: User

    async def connect(self) -> None:
        """После этого можно отправлять."""

    async def listen(self, dispatch: Callable[[Update], Awaitable[None]]) -> None:
        """Начать отдавать действия людей; dispatch только ставит их в очередь."""

    async def stop_listening(self) -> None:
        """Перестать принимать действия."""

    async def close(self) -> None:
        """Освободить ресурсы; повторный вызов безопасен."""

    async def send(self, message: OutgoingMessage) -> Message:
        raise NotImplementedError

    async def edit(self, message: MessageEdit) -> Message | None:
        raise NotImplementedError

    async def delete(self, chat_id: int | str, message_id: int) -> None:
        """Убрать сообщение."""

    async def draft(self, message: OutgoingMessage, draft_id: int) -> None:
        """Показать ещё не дописанный ответ."""

    async def chat_action(
        self, chat_id: int | str, action: str, message_thread_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Показать «печатает» и т.п."""

    async def answer_callback(
        self, callback_id: str, text: str | None = None, show_alert: bool | None = None,
        url: str | None = None, cache_time: int | None = None,
    ) -> None:
        """Ответить на нажатие кнопки."""

    async def answer_inline(
        self, query_id: str, results: list[InlineArticle], cache_time: int | None = None,
    ) -> None:
        """Ответить на inline-запрос."""

    async def set_commands(
        self, commands: list[BotCommand], scope: str | None = None, language_code: str | None = None,
    ) -> None:
        """Задать меню команд."""

    async def get_commands(self, scope: str | None = None, language_code: str | None = None) -> tuple[BotCommand, ...]:
        return ()

    async def set_reaction(self, chat_id: int | str, message_id: int, reaction: Any) -> bool:
        return False

    async def get_file(self, file_id: str) -> RemoteFile:
        raise BadRequest('File download is not supported')

    async def get_chat_member(self, chat_id: int | str, user_id: int) -> ChatMember:
        raise BadRequest('Chat members are not supported')
