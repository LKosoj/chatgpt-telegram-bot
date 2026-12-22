"""Контракт интерфейса, через который бот общается с людьми, если это не Telegram.

Про Telegram здесь ничего нет: перевод с его языка и обратно делает bridge.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Button:
    text: str
    data: str | None = None  # вернуть боту через Inbox.press_button
    url: str | None = None   # или просто открыть ссылку


@dataclass(frozen=True)
class StoredFile:
    id: str
    name: str
    mime: str
    path: Path


@dataclass(frozen=True)
class OutgoingMessage:
    chat_id: int
    message_id: int  # номер выдаёт мост; свой номер мессенджера адаптер сопоставляет сам
    text: str        # простой текст или Markdown
    html: str | None = None  # тот же текст с оформлением; содержимое НЕ проверено на безопасность
    buttons: list[list[Button]] = field(default_factory=list)
    file: StoredFile | None = None


class Inbox(Protocol):
    """Сюда адаптер передаёт то, что сделал человек.

    user_id — целое число. По нему бот находит историю, настройки и права доступа.
    """

    async def receive(
        self, user_id: int, user_name: str, text: str = '', *,
        file_name: str | None = None, file_mime: str | None = None, file_content: bytes | None = None,
    ) -> int: ...

    async def press_button(self, user_id: int, user_name: str, message_id: int, data: str) -> bool: ...


class Messenger:
    """Обязательны start, stop, send и edit. Остальное можно не поддерживать."""

    async def start(self, inbox: Inbox) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        raise NotImplementedError

    async def send(self, message: OutgoingMessage) -> None:
        raise NotImplementedError

    async def edit(self, message: OutgoingMessage) -> None:
        raise NotImplementedError

    async def delete(self, chat_id: int, message_id: int) -> None:
        """Убрать сообщение."""

    async def draft(self, chat_id: int, text: str, html: str | None) -> None:
        """Показать ещё не дописанный ответ; следующий send в этот чат его заменяет."""

    async def typing(self, chat_id: int) -> None:
        """Показать, что бот печатает."""

    async def notify(self, chat_id: int, text: str) -> None:
        """Короткое всплывающее уведомление после нажатия кнопки."""

    async def set_commands(self, commands: list[tuple[str, str]]) -> None:
        """Список команд бота: (имя без «/», описание)."""
