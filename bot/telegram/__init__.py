from __future__ import annotations

import logging
import os
import sys
from typing import cast

from telegram import CallbackQuery, Message, Update

logger = logging.getLogger(__name__)


def _read_file_bytes_for_telegram(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _write_text_file(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def require_message(update: Update) -> Message | None:
    """update.message может быть None (напр. edited_message-апдейт). Вызывающий код сам
    решает, что делать при None — как и сейчас, обычно ранний return."""
    if update.message is None:
        logger.warning(
            "telegram handler %s: update has no message (update_id=%s)",
            sys._getframe(1).f_code.co_name,
            getattr(update, "update_id", None),
        )
        return None
    return update.message


def require_query(update: Update) -> CallbackQuery | None:
    """update.callback_query может быть None для не-callback апдейтов."""
    if update.callback_query is None:
        logger.warning(
            "telegram handler %s: update has no callback_query (update_id=%s)",
            sys._getframe(1).f_code.co_name,
            getattr(update, "update_id", None),
        )
        return None
    return update.callback_query


def require_accessible_message(query: CallbackQuery) -> Message | None:
    """query.message бывает MaybeInaccessibleMessage (Bot API 7.0: callback на сообщение
    старше 48 часов или иначе ставшее недоступным — такой объект не имеет методов отправки)
    или None. Этот проект отдельно ветку MaybeInaccessibleMessage не обрабатывает ни до, ни
    после этого рефакторинга, поэтому здесь достаточно типовой узости через cast, без рантайм
    isinstance-проверки: она отсекала бы валидные дак-тайпинг-объекты (например, тестовые
    дублёры), которых MaybeInaccessibleMessage в реальности никогда не касается."""
    msg = query.message
    if msg is None:
        logger.warning(
            "telegram handler %s: callback_query has no accessible message",
            sys._getframe(1).f_code.co_name,
        )
        return None
    return cast(Message, msg)


from .auth_guard import TelegramAuthMixin, _AuthWrappedCallback  # noqa: E402
from .menus_controller import (  # noqa: E402
    LANGUAGE_MENU_PAGE_SIZE,
    SETTINGS_DESCRIPTION_TEXT_MAX_CHARS,
    SETTINGS_MENU_PAGE_SIZE,
    TelegramMenusMixin,
)
from .message_buffer import MessageBufferMixin  # noqa: E402
from .reply_files import ReplyFilesMixin  # noqa: E402

__all__ = [
    "LANGUAGE_MENU_PAGE_SIZE",
    "MessageBufferMixin",
    "ReplyFilesMixin",
    "SETTINGS_DESCRIPTION_TEXT_MAX_CHARS",
    "SETTINGS_MENU_PAGE_SIZE",
    "TelegramAuthMixin",
    "TelegramMenusMixin",
    "_AuthWrappedCallback",
    "_read_file_bytes_for_telegram",
    "require_accessible_message",
    "require_message",
    "require_query",
]
