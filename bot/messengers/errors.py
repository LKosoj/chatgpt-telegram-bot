"""Ошибки мессенджера. Иерархия и тексты как у python-telegram-bot: ядро разбирает тексты."""
from __future__ import annotations

from datetime import timedelta


class MessengerError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        cleaned = message.removeprefix('Error: ').removeprefix('[Error]: ').removeprefix('Bad Request: ')
        self.message = cleaned.capitalize() if cleaned != message else message

    def __str__(self) -> str:
        return self.message

    def __repr__(self) -> str:
        return f"{type(self).__name__}('{self.message}')"


class NetworkError(MessengerError):
    pass


class BadRequest(NetworkError):
    pass


class TimedOut(NetworkError):
    def __init__(self, message: str | None = None):
        super().__init__(message or 'Timed out')


class Forbidden(MessengerError):
    pass


class RetryAfter(MessengerError):
    def __init__(self, retry_after: int | float | timedelta):
        self.retry_after = retry_after
        seconds = int(retry_after.total_seconds()) if isinstance(retry_after, timedelta) else retry_after
        super().__init__(f'Flood control exceeded. Retry in {seconds} seconds')
