"""Веб-чат (MESSENGER=web): одна страница и небольшой HTTP-сервер.

Настройки: WEB_USERS=<id>:<пароль>,... (обязательно), WEB_HOST, WEB_PORT.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import secrets
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aiohttp import web
from lxml.etree import ParserError
from lxml_html_clean import Cleaner

from .errors import NetworkError
from .simple import Inbox, Shown, SimpleMessenger, StoredFile

logger = logging.getLogger(__name__)

_PAGE = Path(__file__).with_name('web.html')
_COOKIE = 'bot_session'
_USER_ID = web.RequestKey('user_id', int)
_MIN_PASSWORD_LENGTH = 16
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_MAX_FEED_ITEMS = 500
_MAX_REMEMBERED_FILES = 2000
_POLL_SECONDS = 25
_INLINE_IMAGES = {'image/jpeg', 'image/png', 'image/webp', 'image/gif'}
# Ответ модели — чужой текст: оставляем только оформление, остальное вырезаем
_CLEANER = Cleaner(
    allow_tags=[
        'a', 'b', 'blockquote', 'br', 'code', 'del', 'div', 'em', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'i', 'li',
        'ol', 'p', 'pre', 's', 'span', 'strong', 'table', 'tbody', 'td', 'th', 'thead', 'tr', 'u', 'ul',
    ],
    remove_unknown_tags=False, safe_attrs_only=True, safe_attrs={'href'}, add_nofollow=True,
)


def parse_users(value: str) -> dict[int, str]:
    users: dict[int, str] = {}
    for item in filter(None, (part.strip() for part in value.split(','))):
        user_id, _, password = item.partition(':')
        if not user_id.isdecimal() or int(user_id) <= 1 or len(password) < _MIN_PASSWORD_LENGTH:
            raise ValueError(
                f'WEB_USERS must look like <numeric id>:<password of at least {_MIN_PASSWORD_LENGTH} characters>,...'
            )
        users[int(user_id)] = password
    if not users:
        raise ValueError('WEB_USERS is required when MESSENGER=web')
    if len(set(users.values())) != len(users):
        raise ValueError('WEB_USERS passwords must be different: the password identifies the user')
    return users


class _Feed:
    """Что сейчас видно в чате одного человека. version растёт с каждым изменением."""

    def __init__(self) -> None:
        self.items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.version = int(time.time() * 1000)
        self.typing_until = 0.0
        self.changed = asyncio.Event()

    def put(self, key: str, item: dict[str, Any]) -> None:
        self.version += 1
        self.items[key] = {'key': key, 'version': self.version, **item}
        while len(self.items) > _MAX_FEED_ITEMS:
            self.items.popitem(last=False)
        self.changed.set()
        self.changed = asyncio.Event()

    def since(self, version: int) -> list[dict[str, Any]]:
        return [item for item in self.items.values() if item['version'] > version]


class WebMessenger(SimpleMessenger):
    def __init__(self, users: dict[int, str], host: str, port: int):
        super().__init__()
        self._users = users
        self._host = host
        self._port = port
        self._feeds = {user_id: _Feed() for user_id in users}
        self._files: OrderedDict[str, tuple[int, StoredFile]] = OrderedDict()
        self._commands: list[tuple[str, str]] = []
        self._runner: web.AppRunner | None = None
        self._inbox: Inbox | None = None
        self.app = web.Application(client_max_size=_MAX_UPLOAD_BYTES, middlewares=[self._guard])
        self.app.add_routes([
            web.get('/', self._page),
            web.post('/api/login', self._login),
            web.post('/api/logout', self._logout),
            web.get('/api/feed', self._feed),
            web.post('/api/message', self._message),
            web.post('/api/button', self._button),
            web.get('/api/file/{file_id}', self._file),
        ])

    # --- SimpleMessenger ---

    async def start(self, inbox: Inbox) -> None:
        self._inbox = inbox
        self._runner = web.AppRunner(self.app, access_log=None, shutdown_timeout=1)
        await self._runner.setup()
        await web.TCPSite(self._runner, self._host, self._port).start()
        logger.info('Web interface is available at http://%s:%s', self._host, self._port)

    async def stop(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()

    async def show(self, shown: Shown) -> None:
        feed = self._user_feed(shown.chat_id)
        if 'draft' in feed.items:
            feed.put('draft', {'deleted': True})
        feed.typing_until = 0
        self._put(feed, shown)

    async def update(self, shown: Shown) -> None:
        self._put(self._user_feed(shown.chat_id), shown)

    async def hide(self, chat_id: int, message_id: int) -> None:
        self._user_feed(chat_id).put(str(message_id), {'deleted': True})

    async def show_draft(self, chat_id: int, text: str, html: str | None) -> None:
        self._user_feed(chat_id).put('draft', {'role': 'bot', 'text': text, 'html': _safe_html(html)})

    async def typing(self, chat_id: int) -> None:
        feed = self._user_feed(chat_id)
        feed.typing_until = time.monotonic() + 6
        feed.changed.set()
        feed.changed = asyncio.Event()

    async def notify(self, chat_id: int, text: str) -> None:
        self._user_feed(chat_id).put('notice', {'role': 'notice', 'text': text, 'time': time.time()})

    async def show_commands(self, commands: list[tuple[str, str]]) -> None:
        self._commands = commands

    def _user_feed(self, chat_id: int) -> _Feed:
        feed = self._feeds.get(chat_id)
        if feed is None:
            # Например, напоминание человеку, который остался в Telegram
            raise RuntimeError('This user has no access to the web interface')
        return feed

    def _put(self, feed: _Feed, shown: Shown) -> None:
        feed.put(str(shown.message_id), {
            'id': shown.message_id, 'role': 'bot', 'text': shown.text, 'html': _safe_html(shown.html),
            'buttons': [
                [{'text': b.text, 'data': b.callback_data, 'url': b.url} for b in row] for row in shown.buttons
            ],
            'file': self._publish_file(shown.chat_id, shown.file),
        })

    def _publish_file(self, user_id: int, file: StoredFile | None) -> dict[str, Any] | None:
        if file is None:
            return None
        self._files[file.id] = (user_id, file)
        while len(self._files) > _MAX_REMEMBERED_FILES:
            self._files.popitem(last=False)
        return {'url': f'/api/file/{file.id}', 'name': file.name, 'image': file.mime in _INLINE_IMAGES}

    # --- HTTP ---

    @web.middleware
    async def _guard(self, request: web.Request, handler):
        # Чужой сайт не может добавить свой заголовок, поэтому не нажмёт кнопки от имени вошедшего
        if request.method == 'POST' and request.headers.get('X-Bot-Web') != '1':
            raise web.HTTPForbidden()
        if request.path.startswith('/api/') and request.path != '/api/login':
            user_id = self._session_user(request.cookies.get(_COOKIE, ''))
            if user_id is None:
                raise web.HTTPUnauthorized()
            request[_USER_ID] = user_id
        try:
            response = await handler(request)
        except NetworkError:  # бот останавливается
            raise web.HTTPServiceUnavailable() from None
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers.setdefault('Cache-Control', 'no-store')
        return response

    def _session(self, user_id: int) -> str:
        # Подпись паролем: вход переживает перезапуск бота, а смена пароля его отменяет
        signature = hmac.new(self._users[user_id].encode(), f'web-session:{user_id}'.encode(), hashlib.sha256)
        return f'{user_id}.{signature.hexdigest()}'

    def _session_user(self, cookie: str) -> int | None:
        for user_id in self._users:
            if hmac.compare_digest(self._session(user_id).encode(), cookie.encode('utf-8', 'surrogateescape')):
                return user_id
        return None

    async def _page(self, request: web.Request) -> web.Response:
        nonce = secrets.token_urlsafe(16)
        return web.Response(
            text=_PAGE.read_text(encoding='utf-8').replace('__NONCE__', nonce), content_type='text/html',
            headers={'Content-Security-Policy': (
                f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; img-src 'self'; "
                "connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
            )},
        )

    async def _login(self, request: web.Request) -> web.Response:
        password = str((await request.post()).get('password', '')).encode()
        for user_id, expected in self._users.items():
            if hmac.compare_digest(expected.encode(), password):
                response = web.json_response({'ok': True})
                response.set_cookie(
                    _COOKIE, self._session(user_id), max_age=30 * 24 * 3600, httponly=True, samesite='Strict',
                    secure=request.secure or request.headers.get('X-Forwarded-Proto') == 'https',
                )
                return response
        await asyncio.sleep(1)  # замедляет подбор пароля
        raise web.HTTPUnauthorized()

    async def _logout(self, request: web.Request) -> web.Response:
        response = web.json_response({'ok': True})
        response.del_cookie(_COOKIE)
        return response

    async def _feed(self, request: web.Request) -> web.Response:
        feed = self._feeds[request[_USER_ID]]
        try:
            since = int(request.query.get('since', 0))
        except ValueError:
            raise web.HTTPBadRequest() from None
        was_typing = request.query.get('typing') == '1'
        if since and not feed.since(since) and was_typing == (feed.typing_until > time.monotonic()):
            # Если бот печатает, просыпаемся сами, чтобы вовремя погасить надпись
            left = feed.typing_until - time.monotonic()
            try:
                await asyncio.wait_for(feed.changed.wait(), left if left > 0 else _POLL_SECONDS)
            except asyncio.TimeoutError:
                pass
        return web.json_response({
            'version': feed.version, 'items': feed.since(since), 'typing': feed.typing_until > time.monotonic(),
            'commands': self._commands,
        })

    async def _message(self, request: web.Request) -> web.Response:
        assert self._inbox is not None
        user_id = request[_USER_ID]
        form = await request.post()
        text = str(form.get('text', '')).strip()
        upload = form.get('file')
        if isinstance(upload, web.FileField):
            content = await asyncio.to_thread(upload.file.read)
            message_id = await self._inbox.receive(
                user_id, f'web-{user_id}', text,
                file_name=upload.filename, file_mime=upload.content_type, file_content=content,
            )
            shown = f'📎 {upload.filename}\n{text}'.strip()
        elif text:
            message_id = await self._inbox.receive(user_id, f'web-{user_id}', text)
            shown = text
        else:
            raise web.HTTPBadRequest()
        self._feeds[user_id].put(str(message_id), {'id': message_id, 'role': 'user', 'text': shown})
        return web.json_response({'ok': True})

    async def _button(self, request: web.Request) -> web.Response:
        assert self._inbox is not None
        user_id = request[_USER_ID]
        form = await request.post()
        try:
            message_id = int(str(form.get('message_id', '')))
        except ValueError:
            raise web.HTTPBadRequest() from None
        pressed = await self._inbox.press_button(user_id, f'web-{user_id}', message_id, str(form.get('data', '')))
        if not pressed:
            await self.notify(user_id, 'Эта кнопка устарела')
        return web.json_response({'ok': pressed})

    async def _file(self, request: web.Request) -> web.StreamResponse:
        owner, file = self._files.get(request.match_info['file_id'], (None, None))
        if file is None or owner != request[_USER_ID] or not file.path.is_file():
            raise web.HTTPNotFound()
        inline = file.mime in _INLINE_IMAGES
        return web.FileResponse(file.path, headers={
            'Content-Type': file.mime if inline else 'application/octet-stream',
            'Content-Disposition': f"{'inline' if inline else 'attachment'}; filename*=UTF-8''{quote(file.name, safe='')}",
            'Content-Security-Policy': "default-src 'none'; sandbox",
        })


def _safe_html(html: str | None) -> str | None:
    if not html or not html.strip():
        return None
    try:
        return _CLEANER.clean_html(html)
    except ParserError:  # разметка без содержимого, например один комментарий
        return None


def create_messenger(config: Any = None) -> WebMessenger:
    return WebMessenger(
        parse_users(os.environ.get('WEB_USERS', '')),
        os.environ.get('WEB_HOST') or '127.0.0.1',
        int(os.environ.get('WEB_PORT') or 8080),
    )
