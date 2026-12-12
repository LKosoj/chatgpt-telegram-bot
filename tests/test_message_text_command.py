from telegram import Message, MessageEntity, Chat
from datetime import datetime, timezone

from bot.utils import message_text


def test_message_text_only_removes_initial_command():
    text = '/image@mybot draw /image and /image@mybot'
    message = Message(1, datetime.now(timezone.utc), Chat(1, 'private'), text=text,
                      entities=[MessageEntity('bot_command', 0, len('/image@mybot')),
                                MessageEntity('bot_command', 18, len('/image'))])
    assert message_text(message) == 'draw /image and /image@mybot'


def test_message_text_preserves_noninitial_command():
    text = ' draw /image '
    message = Message(1, datetime.now(timezone.utc), Chat(1, 'private'), text=text,
                      entities=[MessageEntity('bot_command', 6, 6)])
    assert message_text(message) == text
