"""Адаптер Telegram: единственное место, где используется python-telegram-bot."""
from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import telegram
from telegram import error as tg_error
from telegram.ext import Application, ApplicationBuilder, Defaults, TypeHandler

from ..config import DEFAULT_TELEGRAM_BASE_URL
from ..telegram_rich import build_send_rich_message_draft_payload, build_send_rich_message_payload
from .base import MessageEdit, Messenger, OutgoingMessage, RemoteFile
from .errors import BadRequest, Forbidden, MessengerError, NetworkError, RetryAfter, TimedOut
from .models import (
    Attachment, BotCommand, Button, CallbackQuery, Chat, ChatMember, CommandScope, ForceReply, InaccessibleMessage,
    InlineArticle, InlineQuery, Keyboard, Message, TextEntity, Update, UploadFile, User,
)

logger = logging.getLogger(__name__)

# Telegram подтверждает приём файла не сразу: за стандартные 5 секунд доставленный файл выглядел ошибкой
READ_TIMEOUT_SECONDS = 60


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except tg_error.BadRequest as error:
        raise BadRequest(error.message) from error
    except tg_error.TimedOut as error:
        # Напоминания по исходной причине решают, повторять ли отправку
        raise TimedOut(error.message) from error.__cause__
    except tg_error.NetworkError as error:
        raise NetworkError(error.message) from error
    except tg_error.Forbidden as error:
        raise Forbidden(error.message) from error
    except tg_error.RetryAfter as error:
        raise RetryAfter(error.retry_after) from error
    except tg_error.TelegramError as error:
        raise MessengerError(error.message) from error


# Из Telegram в объекты слоя

def _user(user: Any) -> Any:
    if user is None:
        return None
    return User(user.id, user.first_name, user.last_name, user.username, user.is_bot, user.language_code)


def _chat(chat: Any) -> Chat:
    return Chat(chat.id, chat.type, chat.title, chat.username)


def _entity(entity: Any) -> TextEntity:
    return TextEntity(
        entity.type, entity.offset, entity.length, url=entity.url, user=_user(entity.user),
        language=entity.language, custom_emoji_id=entity.custom_emoji_id,
        unix_time=int(entity.unix_time.timestamp()) if entity.unix_time else None,
        date_time_format=entity.date_time_format,
    )


def _attachment(item: Any) -> Any:
    if item is None:
        return None
    names = ('file_id', 'file_unique_id', 'file_size', 'file_name', 'mime_type', 'duration', 'width', 'height')
    # Не getattr: duration у объекта библиотеки в разных версиях то число, то timedelta
    data = item.to_dict()
    return Attachment(**{name: data.get(name) for name in names})


def _keyboard(markup: Any) -> Keyboard | None:
    if markup is None:
        return None
    return Keyboard(tuple(
        tuple(Button(button.text, button.callback_data, button.url) for button in row)
        for row in markup.inline_keyboard
    ))


def _message(message: Any) -> Any:
    if message is None:
        return None
    if isinstance(message, telegram.InaccessibleMessage):
        return InaccessibleMessage(_chat(message.chat), message.message_id)
    return Message(
        message.message_id, _chat(message.chat), date=message.date, from_user=_user(message.from_user),
        text=message.text, caption=message.caption,
        entities=tuple(map(_entity, message.entities)),
        caption_entities=tuple(map(_entity, message.caption_entities)),
        reply_to_message=_message(message.reply_to_message), message_thread_id=message.message_thread_id,
        is_topic_message=bool(message.is_topic_message), media_group_id=message.media_group_id,
        photo=tuple(map(_attachment, message.photo)), document=_attachment(message.document),
        audio=_attachment(message.audio), voice=_attachment(message.voice), video=_attachment(message.video),
        video_note=_attachment(message.video_note), animation=_attachment(message.animation),
        via_bot=_user(message.via_bot), quote=message.quote.text if message.quote else None,
        reply_markup=_keyboard(message.reply_markup),
        # Ядру важен только сам факт пересылки: такой текст считается чужим
        forward_origin=True if message.forward_origin else None,
        is_accessible=message.is_accessible,
    )


def _update(update: telegram.Update) -> Update | None:
    """None: вид обновления ядру не нужен (в том числе публикации в каналах)."""
    query, inline = update.callback_query, update.inline_query
    if not (update.message or update.edited_message or query or inline):
        return None
    return Update(
        update.update_id, message=_message(update.message), edited_message=_message(update.edited_message),
        callback_query=CallbackQuery(
            query.id, _user(query.from_user), query.data, _message(query.message), query.inline_message_id,
        ) if query else None,
        inline_query=InlineQuery(inline.id, _user(inline.from_user), inline.query, inline.chat_type)
        if inline else None,
    )


# Из объектов слоя в Telegram

def _markup(markup: Any) -> Any:
    if isinstance(markup, Keyboard):
        return telegram.InlineKeyboardMarkup([
            [telegram.InlineKeyboardButton(b.text, callback_data=b.callback_data, url=b.url) for b in row]
            for row in markup.rows
        ])
    if isinstance(markup, ForceReply):
        return telegram.ForceReply(selective=markup.selective)
    return markup


def _entities(entities: tuple) -> list[telegram.MessageEntity] | None:
    result = []
    for entity in entities:
        user = entity.user
        if isinstance(user, dict):
            user = telegram.User.de_json(user, None)
        elif user is not None:
            user = telegram.User(
                user.id, user.first_name, user.is_bot, last_name=user.last_name, username=user.username,
                language_code=user.language_code,
            )
        result.append(telegram.MessageEntity(
            entity.type, entity.offset, entity.length, url=entity.url, user=user, language=entity.language,
            custom_emoji_id=entity.custom_emoji_id, unix_time=entity.unix_time,
            date_time_format=entity.date_time_format,
        ))
    return result or None


def _scope(scope: str | None) -> Any:
    return telegram.BotCommandScopeAllGroupChats() if scope == CommandScope.ALL_GROUPS else None


class _TelegramFile(RemoteFile):
    def __init__(self, file: telegram.File):
        super().__init__(file.file_id, file.file_size)
        self._file = file

    async def download_as_bytearray(self) -> bytearray:
        with _errors():
            return await self._file.download_as_bytearray()

    async def download_to_drive(self, path: str | os.PathLike) -> Path:
        with _errors():
            return await self._file.download_to_drive(Path(path))


class TelegramMessenger(Messenger):
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self._app: Application | None = None

    @property
    def _connected(self) -> Application:
        if self._app is None:
            raise RuntimeError('Messenger is not connected')
        return self._app

    @property
    def _bot(self) -> Any:
        return self._connected.bot

    def _build(self) -> Application:
        builder = ApplicationBuilder() \
            .token(self.config['token']) \
            .concurrent_updates(True) \
            .read_timeout(READ_TIMEOUT_SECONDS) \
            .defaults(Defaults(allow_sending_without_reply=True))
        local_mode = self.config.get('telegram_local_mode', True)
        base_url = self.config.get('telegram_base_url', DEFAULT_TELEGRAM_BASE_URL)
        builder = builder.local_mode(local_mode)
        if local_mode and base_url:
            builder = builder.base_url(base_url)
        if proxy := self.config.get('proxy'):
            builder = builder.proxy(proxy).get_updates_proxy(proxy)
        return builder.build()

    async def connect(self) -> None:
        self._app = self._build()
        with _errors():
            await self._app.initialize()
        self.me = _user(self._app.bot.bot)

    async def listen(self, dispatch: Callable[[Update], Awaitable[None]]) -> None:
        async def forward(update: telegram.Update, _context: Any) -> None:
            if converted := _update(update):
                await dispatch(converted)

        async def log_error(_update: object, context: Any) -> None:
            logger.error('Exception while handling an update error=%s', type(context.error).__name__)

        def polling_error(error: tg_error.TelegramError) -> None:
            logger.error('Exception while handling an update error=%s', type(error).__name__)

        app = self._connected
        updater = app.updater
        assert updater is not None  # builder всегда создаёт updater
        app.add_handler(TypeHandler(telegram.Update, forward))
        app.add_error_handler(log_error)
        with _errors():
            await updater.start_polling(error_callback=polling_error)
            await app.start()

    async def stop_listening(self) -> None:
        app = self._app
        if app is None:
            return
        with _errors():
            if app.updater and app.updater.running:
                await app.updater.stop()
            if app.running:
                await app.stop()

    async def close(self) -> None:
        app, self._app = self._app, None
        if app is None:
            return
        first_error: Exception | None = None
        try:
            with _errors():
                if app.updater and app.updater.running:
                    await app.updater.stop()
                if app.running:
                    await app.stop()
        except Exception as error:
            first_error = error
        try:
            with _errors():
                await app.shutdown()
        except Exception as error:
            first_error = first_error or error
        try:
            with _errors():
                # После неудачного connect() app.shutdown() ничего не делает, а соединения уже открыты
                await app.bot.shutdown()
        except Exception as error:
            first_error = first_error or error
        if first_error is not None:
            raise first_error

    async def send(self, message: OutgoingMessage) -> Message:
        extra = dict(message.extra)
        common = dict(
            chat_id=message.chat_id, reply_markup=_markup(message.reply_markup),
            message_thread_id=message.message_thread_id,
        )
        with _errors():
            if message.rich is not None:
                extra.pop('allow_sending_without_reply', None)  # уже есть в reply_parameters
                payload = build_send_rich_message_payload(
                    markdown=message.rich, reply_to_message_id=message.reply_to_message_id,
                    is_rtl=extra.pop('is_rtl', None),
                    skip_entity_detection=extra.pop('skip_entity_detection', None), **common,
                )
                result = await self._bot._post('sendRichMessage', data=payload, **extra)
                if not (isinstance(result, dict) and 'message_id' in result and 'chat' in result):
                    return result
                return _message(telegram.Message.de_json(result, self._bot))
            common.update(parse_mode=message.parse_mode, reply_to_message_id=message.reply_to_message_id)
            if message.media is None:
                sent = await self._bot.send_message(
                    text=message.text, entities=_entities(message.entities),
                    disable_web_page_preview=message.disable_web_page_preview, **common, **extra,
                )
            else:
                kind = message.media.kind
                content: Any = message.media.content
                # Пути, URL и file_id библиотека разбирает сама с учётом local mode
                if isinstance(content, UploadFile):
                    content = telegram.InputFile(content.content, filename=content.filename)
                sent = await getattr(self._bot, f'send_{kind}')(
                    **{kind: content}, caption=message.text, caption_entities=_entities(message.entities),
                    **common, **extra,
                )
        return _message(sent)

    async def edit(self, message: MessageEdit) -> Message | None:
        common = dict(
            chat_id=message.chat_id, message_id=message.message_id, inline_message_id=message.inline_message_id,
            reply_markup=_markup(message.reply_markup), **message.extra,
        )
        with _errors():
            if message.text is not None:
                result = await self._bot.edit_message_text(
                    message.text, parse_mode=message.parse_mode, entities=_entities(message.entities),
                    disable_web_page_preview=message.disable_web_page_preview, **common,
                )
            elif message.caption is not None:
                result = await self._bot.edit_message_caption(
                    caption=message.caption, parse_mode=message.parse_mode,
                    caption_entities=_entities(message.entities), **common,
                )
            else:
                result = await self._bot.edit_message_reply_markup(**common)
        # Для inline-сообщений Telegram отвечает просто True
        return None if result is True else _message(result)

    async def delete(self, chat_id: int | str, message_id: int) -> None:
        with _errors():
            await self._bot.delete_message(chat_id, message_id)

    async def draft(self, message: OutgoingMessage, draft_id: int) -> None:
        extra = dict(message.extra)
        payload = build_send_rich_message_draft_payload(
            chat_id=int(message.chat_id), draft_id=draft_id, markdown=message.rich or '',
            message_thread_id=message.message_thread_id, is_rtl=extra.pop('is_rtl', None),
            skip_entity_detection=extra.pop('skip_entity_detection', None),
        )
        with _errors():
            await self._bot._post('sendRichMessageDraft', data=payload, **extra)

    async def chat_action(
        self, chat_id: int | str, action: str, message_thread_id: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        with _errors():
            await self._bot.send_chat_action(chat_id, action, message_thread_id=message_thread_id, **(extra or {}))

    async def answer_callback(
        self, callback_id: str, text: str | None = None, show_alert: bool | None = None,
        url: str | None = None, cache_time: int | None = None,
    ) -> None:
        with _errors():
            await self._bot.answer_callback_query(
                callback_id, text=text, show_alert=show_alert, url=url, cache_time=cache_time,
            )

    async def answer_inline(
        self, query_id: str, results: list[InlineArticle], cache_time: int | None = None,
    ) -> None:
        articles = [
            telegram.InlineQueryResultArticle(
                id=item.id, title=item.title, input_message_content=telegram.InputTextMessageContent(item.text),
                description=item.description, reply_markup=_markup(item.reply_markup),
            )
            for item in results
        ]
        with _errors():
            await self._bot.answer_inline_query(query_id, articles, cache_time=cache_time)

    async def set_commands(
        self, commands: list[BotCommand], scope: str | None = None, language_code: str | None = None,
    ) -> None:
        with _errors():
            await self._bot.set_my_commands(
                [telegram.BotCommand(c.command, c.description) for c in commands],
                scope=_scope(scope), language_code=language_code, read_timeout=30,
            )

    async def get_commands(self, scope: str | None = None, language_code: str | None = None) -> tuple[BotCommand, ...]:
        with _errors():
            commands = await self._bot.get_my_commands(scope=_scope(scope), language_code=language_code)
        return tuple(BotCommand(c.command, c.description) for c in commands)

    async def set_reaction(self, chat_id: int | str, message_id: int, reaction: Any) -> bool:
        with _errors():
            return await self._bot.set_message_reaction(chat_id, message_id, reaction)

    async def get_file(self, file_id: str) -> RemoteFile:
        with _errors():
            return _TelegramFile(await self._bot.get_file(file_id))

    async def get_chat_member(self, chat_id: int | str, user_id: int) -> ChatMember:
        with _errors():
            member = await self._bot.get_chat_member(chat_id, user_id)
        return ChatMember(member.status, _user(member.user), getattr(member, 'is_member', None))


def create_messenger(config: dict[str, Any]) -> TelegramMessenger:
    return TelegramMessenger(config)
