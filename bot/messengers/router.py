"""Обработчики и приложение: маршрутизация как в telegram.ext."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import signal
from collections.abc import Callable, Coroutine, Iterable
from typing import Any

from . import filters as _filters
from .base import Messenger
from .client import BotClient
from .models import TextEntity, Update

logger = logging.getLogger(__name__)

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGABRT)


class Handler:
    def __init__(self, callback: Callable):
        self.callback = callback

    def check_update(self, update: object) -> Any:
        """None или False — не подходит."""
        raise NotImplementedError

    def collect_context(self, context: Context, check: Any) -> None:
        pass


class CommandHandler(Handler):
    def __init__(self, command: str | Iterable[str], callback: Callable, filters: _filters.BaseFilter | None = None):
        super().__init__(callback)
        names = [command] if isinstance(command, str) else command
        self.commands = frozenset(name.lower() for name in names)
        for name in self.commands:
            if not re.match(r'^[\da-z_]{1,32}$', name):
                raise ValueError(f'Command `{name}` is not a valid bot command')
        self.filters = filters if filters is not None else _filters.ALL

    def check_update(self, update: object) -> Any:
        if not isinstance(update, Update) or not (message := update.effective_message):
            return None
        entity = message.entities[0] if message.entities else None
        if not (entity and entity.type == TextEntity.BOT_COMMAND and entity.offset == 0 and message.text):
            return None
        bot = message.get_bot()
        cmd, sep, target = message.text[1:entity.length].partition('@')
        if cmd.lower() not in self.commands:
            return None
        if sep and (not bot.username or target.lower() != bot.username.lower()):
            return None
        if not self.filters.check_update(update):
            return False
        return message.text.split()[1:], True

    def collect_context(self, context: Context, check: Any) -> None:
        context.args = check[0]


class MessageHandler(Handler):
    def __init__(self, filters: _filters.BaseFilter | None, callback: Callable):
        super().__init__(callback)
        self.filters = filters if filters is not None else _filters.ALL

    def check_update(self, update: object) -> Any:
        if not isinstance(update, Update):
            return None
        return self.filters.check_update(update)


class CallbackQueryHandler(Handler):
    def __init__(self, callback: Callable, pattern: str | re.Pattern | None = None):
        super().__init__(callback)
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern

    def check_update(self, update: object) -> Any:
        if not isinstance(update, Update) or not update.callback_query:
            return None
        data = update.callback_query.data
        if self.pattern is None or not data:
            return True
        return self.pattern.match(data) or False

    def collect_context(self, context: Context, check: Any) -> None:
        if isinstance(check, re.Match):
            context.matches = [check]


class InlineQueryHandler(Handler):
    def __init__(self, callback: Callable, pattern: str | re.Pattern | None = None,
                 chat_types: list[str] | None = None):
        super().__init__(callback)
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern
        self.chat_types = chat_types

    def check_update(self, update: object) -> Any:
        if not isinstance(update, Update) or not update.inline_query:
            return None
        if self.chat_types is not None and update.inline_query.chat_type not in self.chat_types:
            return False
        if self.pattern is None:
            return True
        return self.pattern.match(update.inline_query.query)

    def collect_context(self, context: Context, check: Any) -> None:
        if isinstance(check, re.Match):
            context.matches = [check]


class TypeHandler(Handler):
    def __init__(self, type: type, callback: Callable):
        super().__init__(callback)
        self.type = type

    def check_update(self, update: object) -> Any:
        return isinstance(update, self.type)


class Context:
    def __init__(self, application: Application, update: object = None):
        self.application = application
        self.args: list[str] | None = None
        self.matches: list[re.Match] | None = None
        self.error: BaseException | None = None
        self._update = update

    @property
    def bot(self) -> BotClient:
        return self.application.bot

    @property
    def user_data(self) -> dict | None:
        user = self._update.effective_user if isinstance(self._update, Update) else None
        return self.application.user_data.setdefault(user.id, {}) if user else None

    @property
    def chat_data(self) -> dict | None:
        chat = self._update.effective_chat if isinstance(self._update, Update) else None
        return self.application.chat_data.setdefault(chat.id, {}) if chat else None


class Application:
    def __init__(self, messenger: Messenger, post_init: Callable | None = None,
                 post_shutdown: Callable | None = None, concurrent_updates: int = 256):
        self.messenger = messenger
        self.bot = BotClient(messenger)
        self.post_init = post_init
        self.post_shutdown = post_shutdown
        self.handlers: dict[int, list[Handler]] = {}
        self.error_handlers: list[Callable] = []
        self.user_data: dict[int, dict] = {}
        self.chat_data: dict[int, dict] = {}
        self.running = False
        self._tracking = False  # ждать ли созданные задачи при остановке
        self._tasks: set[asyncio.Task] = set()
        self._semaphore = asyncio.Semaphore(concurrent_updates)

    def add_handler(self, handler: Handler, group: int = 0) -> None:
        if not isinstance(handler, Handler):
            raise TypeError(f'handler is not an instance of {Handler.__name__}')
        self.handlers.setdefault(group, []).append(handler)

    def add_error_handler(self, callback: Callable) -> None:
        self.error_handlers.append(callback)

    async def process_update(self, update: object) -> None:
        if isinstance(update, Update):
            update.bind(self.bot)
        context = None
        for group in sorted(self.handlers):
            try:
                for handler in list(self.handlers[group]):
                    check = handler.check_update(update)
                    if check is None or check is False:
                        continue
                    context = context or Context(self, update)
                    handler.collect_context(context, check)
                    # Без create_task: ContextVar из ранней группы должен дойти до следующих
                    await handler.callback(update, context)
                    break
            except Exception as error:
                await self.process_error(update, error)

    async def process_error(self, update: object, error: BaseException) -> None:
        if not self.error_handlers:
            logger.error('No error handlers are registered, logging exception.', exc_info=error)
            return
        for callback in list(self.error_handlers):
            context = Context(self, update)
            context.error = error
            try:
                await callback(update, context)
            except Exception:
                logger.exception('An error handler raised an exception')

    def create_task(self, coroutine: Coroutine, update: object = None, *, name: str | None = None) -> asyncio.Task:
        async def run() -> Any:
            try:
                return await coroutine
            except Exception as error:
                await self.process_error(update, error)
                raise

        task = asyncio.create_task(run(), name=name)
        if self._tracking:
            self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        with contextlib.suppress(asyncio.CancelledError):
            task.exception()  # уже ушло в error handler

    async def _dispatch(self, update: Update) -> None:
        async def limited() -> None:
            async with self._semaphore:
                await self.process_update(update)

        self.create_task(limited(), update=update)

    async def _drain(self) -> None:
        while self._tasks:
            done = list(self._tasks)
            await asyncio.gather(*done, return_exceptions=True)
            self._tasks.difference_update(done)
        self._tracking = False

    def run(self, *, close_loop: bool = True) -> None:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        def stop() -> None:
            raise SystemExit

        installed_signals: list[signal.Signals] = []
        try:
            for sig in _STOP_SIGNALS:
                loop.add_signal_handler(sig, stop)
                installed_signals.append(sig)
        except (NotImplementedError, ValueError) as error:
            logger.warning('Could not add signal handlers: %r', error)

        listening = False
        try:
            loop.run_until_complete(self.messenger.connect())
            if self.post_init:
                loop.run_until_complete(self.post_init(self))
            self.running = self._tracking = listening = True
            loop.run_until_complete(self.messenger.listen(self._dispatch))
            loop.run_forever()
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            for sig in installed_signals:
                with contextlib.suppress(NotImplementedError, ValueError):
                    loop.remove_signal_handler(sig)
            try:
                if listening:
                    try:
                        loop.run_until_complete(self.messenger.stop_listening())
                    except Exception:
                        logger.exception('Failed to stop listening during shutdown')
                self.running = False
                try:
                    loop.run_until_complete(self._drain())
                except Exception:
                    logger.exception('Failed to drain background tasks during shutdown')
                try:
                    loop.run_until_complete(self.messenger.close())
                except Exception:
                    logger.exception('Failed to close messenger during shutdown')
                if self.post_shutdown:
                    try:
                        loop.run_until_complete(self.post_shutdown(self))
                    except Exception:
                        logger.exception('post_shutdown failed')
            finally:
                if close_loop:
                    loop.close()
