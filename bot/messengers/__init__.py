"""Замена Telegram другим интерфейсом: MESSENGER=<имя модуля в этом пакете>."""
from __future__ import annotations

import importlib
import importlib.util

from .base import Messenger

TELEGRAM = 'telegram'
_SERVICE_MODULES = {'base', 'bridge'}


def load_messenger(name: str) -> Messenger:
    """Модуль bot/messengers/<name>.py должен содержать create_messenger()."""
    if not name.isidentifier() or name in _SERVICE_MODULES or not importlib.util.find_spec(f'{__name__}.{name}'):
        raise ValueError(f'Unknown MESSENGER: {name!r}')
    return importlib.import_module(f'{__name__}.{name}').create_messenger()
