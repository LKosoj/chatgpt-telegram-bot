from __future__ import annotations

from .messengers import ChatType, Update


def get_conversation_key(update: Update) -> int:
    if update.effective_chat and update.effective_chat.type in (
        ChatType.GROUP,
        ChatType.SUPERGROUP,
    ):
        return update.effective_chat.id
    assert update.effective_user is not None
    return update.effective_user.id


__all__ = ["get_conversation_key"]
