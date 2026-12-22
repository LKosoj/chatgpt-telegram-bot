"""Единый слой мессенджеров: ядро и плагины берут всё отсюда."""
from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from . import filters
from .base import MediaContent, MessageEdit, Messenger, OutgoingMessage, RemoteFile
from .client import BotClient
from .errors import BadRequest, Forbidden, MessengerError, NetworkError, RetryAfter, TimedOut
from .models import (
    Attachment, BotCommand, Button, CallbackQuery, Chat, ChatAction, ChatMember, ChatMemberStatus, ChatType,
    CommandScope, ForceReply, InaccessibleMessage, InlineArticle, InlineQuery, Keyboard, Message, ParseMode,
    TextEntity, Update, UploadFile, User,
)
from .router import (
    Application, CallbackQueryHandler, CommandHandler, Context, Handler, InlineQueryHandler, MessageHandler,
    TypeHandler,
)

__all__ = [
    'TELEGRAM', 'load_messenger', 'filters',
    'Application', 'Attachment', 'BadRequest', 'BotClient', 'BotCommand', 'Button', 'CallbackQuery',
    'CallbackQueryHandler', 'Chat', 'ChatAction', 'ChatMember', 'ChatMemberStatus', 'ChatType',
    'CommandHandler', 'CommandScope', 'Context', 'Forbidden', 'ForceReply', 'Handler', 'InaccessibleMessage',
    'InlineArticle', 'InlineQuery', 'InlineQueryHandler', 'Keyboard', 'MediaContent', 'Message', 'MessageEdit',
    'MessageHandler', 'Messenger', 'MessengerError', 'NetworkError', 'OutgoingMessage', 'ParseMode', 'RemoteFile',
    'RetryAfter', 'TextEntity', 'TimedOut', 'TypeHandler', 'Update', 'UploadFile', 'User',
]

TELEGRAM = 'telegram'
_SERVICE_MODULES = {'base', 'client', 'errors', 'filters', 'models', 'router', 'simple'}


def load_messenger(name: str, config: Any = None) -> Messenger:
    """Модуль bot/messengers/<name>.py должен содержать create_messenger(config)."""
    if not name.isidentifier() or name in _SERVICE_MODULES or not importlib.util.find_spec(f'{__name__}.{name}'):
        raise ValueError(f'Unknown MESSENGER: {name!r}')
    return importlib.import_module(f'{__name__}.{name}').create_messenger(config)
