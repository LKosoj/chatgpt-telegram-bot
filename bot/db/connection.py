"""SQLite connection lifecycle, locking, single-worker executor, and schema migrations."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import hashlib
import json
import logging
import math
import os
import sqlite3
import sys
import threading
from contextlib import contextmanager
from types import FrameType
from typing import Any, Dict, Generator, Optional

logger = logging.getLogger("bot.database")

_UNSET = object()

_DB_HANDLE_TRANSACTION_LOCK_BYPASS = contextvars.ContextVar(
    "db_handle_transaction_lock_bypass",
    default=False,
)


class _TransactionMarker:
    """Tracks one open ``DbHandle.transaction()``: whether it is still active,
    and which task actually opened it.

    Both fields exist to defeat two different false-positive traps caused by
    ``asyncio.create_task()`` copying the current ``contextvars.Context`` at
    task-creation time:

    - Without ``active``: a task spawned *inside* an open transaction body
      keeps its own copy of the ContextVar entry for as long as it runs —
      including after the owning task's ``__aexit__`` has already returned
      (resetting a ContextVar only affects the context that performed the
      reset, not copies already forked off it). That spawned task would look
      "inside" the transaction forever. ``__aexit__`` flips ``active = False``
      on this shared object in place, so every context-copy observes the
      transaction as closed, regardless of how many task copies exist.
    - Without ``owner_task``: a task spawned *inside* an open transaction body
      (e.g. `asyncio.create_task(db._run_in_db_thread(...))`, a real, tested
      pattern — see `test_direct_database_async_call_waits_outside_dbhandle_transaction`
      in tests/test_db_handle.py) inherits a context-copy where the ContextVar
      is still set to this *active* marker, even though it is a genuinely
      independent task that is supposed to simply wait its turn on the
      handle-wide transaction lock, not be treated as the same logical call
      re-entering a lock it already holds. Comparing against
      ``asyncio.current_task()`` at guard-check time (a live runtime lookup,
      not something propagated via context-copying) distinguishes "the exact
      task that opened this transaction, awaiting inline" from "some other
      task that happens to have inherited a copy of the same ContextVar
      value".
    """

    __slots__ = ("active", "owner_task")

    def __init__(self, owner_task: Any) -> None:
        self.active = True
        self.owner_task = owner_task


_DB_HANDLE_TRANSACTION_OPEN: contextvars.ContextVar = contextvars.ContextVar(
    "db_handle_transaction_open",
    default=None,
)


def _is_transaction_open_on_current_task() -> bool:
    """True iff the task currently executing is the one that opened the
    still-active `DbHandle.transaction()` visible through
    `_DB_HANDLE_TRANSACTION_OPEN` in this context. See `_TransactionMarker`."""
    marker = _DB_HANDLE_TRANSACTION_OPEN.get()
    if marker is None or not marker.active:
        return False
    try:
        current_task = asyncio.current_task()
    except RuntimeError:
        return False
    return current_task is marker.owner_task


# Call-sites, для которых уже выдано предупреждение о синхронном вызове из event loop.
_SYNC_CALL_WARNED_SITES: set[str] = set()
_SYNC_CALL_WARNED_SITES_LOCK = threading.Lock()

_DB_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_DATABASE_FACADE_PATH = os.path.normpath(
    os.path.join(_DB_PACKAGE_DIR, os.pardir, "database.py")
)


class DatabaseLockTimeoutError(RuntimeError):
    """``Database._op_lock`` could not be acquired within the configured timeout.

    Raised instead of blocking the calling thread forever. The main scenario this
    guards against: a `DbHandle.transaction()` opened on the DB-worker thread is
    suspended between two `await`s (control has returned to the event loop), and
    the event-loop thread itself makes a *synchronous* `Database.*` call that
    contends for the same `_op_lock` — see
    docs/remediation_2026-09-04/T08-db-deadlock.md.
    """


SQLITE_JOURNAL_MODES = frozenset({"DELETE", "TRUNCATE", "PERSIST", "MEMORY", "WAL", "OFF"})

# Слепки prompt_start каждого режима из bot/chat_modes.yml ДО правок T06 (2026-09-25,
# HEAD 08bc457). Нужны, чтобы миграция 3 могла определить mode_key старых сессий, чей
# system-контент совпадает с ТЕКСТОМ ДО правки промптов, а не с текущим YAML.
# sha256(prompt_start.strip()) -> mode_key
LEGACY_PROMPT_FINGERPRINTS = {
    "b2c1c8abd73b2c73e540f0373f48303f1c09370ea0f73bc120fec97ab1eaef08": "assistant",
    "9be4c9b324b6a539d3ff61a4b081ba5e4110c3fedf1d4867e181b5abb6062e98": "text_improver",
    "7933d561247b29bb3010001a6bba9901b0c7b701c163797d666eee00ebf0ee87": "travel_guide",
    "b5d714aed40a91e8d6764d640c95e6ed5ae9ef912d42aaf46b177e2b66a5391a": "content_creator",
    "6d7202e82a2ea741d7f4be75afa5eb23a24bf85f443251a534bdd99ed36c1bd6": "technical_writer",
    "7ee9d354b4d76eb1169705ec95eb6b2d489d1d24923bc5caf8d9449bdd9ba312": "summary_assistant",
    "b6ca32103b07a5eca6b3319387679f3d831fb0f82b49bd16e4b33ed3f38208ab": "primitives",
    "f025f6641ea8c5a20238971c27e0ce66da6cf9fda8100f27d7bf5d7d4573775d": "chief_assistant",
    "065d4af6dba74620b9793a2eaacd0af408600db3f9f653d8638e43821a2594af": "medical_assistant",
    "cbe60fa1973fa9447eb97acf1a0ef269736aa31b50cb0f56d14add122556d0c4": "legal_assistant_ru",
    "3fb6127506423b9afe41c530021d8ce7c2ea263132ab8b9fec9271a1f41d0b47": "code_assistant",
    "c8656f9a7e3552eabfdb76569a657d08fa536943968f70562eb4b9da37267074": "sql_assistant",
    "64f4189c68d50ea0230beb85535a3521c1e880114e53792f0079c0f093d601e4": "artist",
    "f405f6e049ce7228ab0cc2a55e956d63703b5d93d7d1b9e073e836276c097ba9": "english_tutor",
    "9e124562a5fb93c1d01fae5f877f417df0991f6bffc2d2065fbb3c730a732dc7": "psychologist",
    "3c232872069309f3726f10a64a14b76fe88c231b510558f299363fe8013557c4": "movie_expert",
    "db5685b99655ca1eab5f9527f75aa62f37ce81a513a69c22610f57daeb613c0a": "school_tutor",
    "210dd566b31af11655af47fe77a7d30a5e637b5ef70ec759f3570a749b3b553d": "code_interpreter",
    "a7d0a0741577c59037d23411a3e7e51ef15327226ec6428f5b1e693ee2d51d9e": "startup_idea_generator",
    "ac8baf5213845478928347370f322a342b2edd7499996281e8c6ca3eefbd869b": "money_maker",
    "79f72e51feb8707d25d01919084c59d75656d57e28f2d9990261a31f83bd1921": "accountant",
    "8f61cbd329dd4429c00457424e991084a2bc972b0fcbb5caccaad43f1e8276a9": "project_manager",
    "c776c0d7598ed7a35bc43f80f1b3f3f2e8d12e5c5608d393ef132ea6a210ddc3": "meta_writer",
    "7697f97a7fbafaa604efafe8d8a9316b2b920eaa9fd2b0e40a1ced84563096e2": "personal_finance_planner",
    "9367c6a4cccb4cc6ab3b6f8d1f55fca35f03a1fa400eb4ca34edf99cae0ffaca": "skills_agent",
}


def _first_openai_model_from_env() -> str:
    return next(
        (model.strip() for model in os.getenv("OPENAI_MODEL", "").split(",") if model.strip()),
        "",
    )


def _normalize_journal_mode(raw_mode: str) -> str:
    mode = (raw_mode or "").strip().upper()
    if mode not in SQLITE_JOURNAL_MODES:
        logger.warning("Invalid SQLITE_JOURNAL_MODE=%r; falling back to WAL", raw_mode)
        return "WAL"
    return mode


def _sqlite_journal_mode_from_env() -> str:
    return _normalize_journal_mode(os.getenv("SQLITE_JOURNAL_MODE", "WAL"))


def _numeric_env(name: str, default: Any, cast: Any, *, minimum: Any = None) -> Any:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    raw_value = raw_value.strip()
    if raw_value == "":
        return default
    try:
        value = cast(raw_value)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; falling back to %r", name, raw_value, default)
        return default
    if isinstance(value, float) and not math.isfinite(value):
        logger.warning("Invalid %s=%r; falling back to %r", name, raw_value, default)
        return default
    if minimum is not None and value < minimum:
        logger.warning("Invalid %s=%r; falling back to %r", name, raw_value, default)
        return default
    return value


class SqliteConnectionManager:
    """Non-singleton SQLite infrastructure layer.

    Owns connection lifecycle (thread-local connections, WAL mode, PRAGMAs),
    ``_op_lock`` reentrant locking with timeout, a single-worker
    ``ThreadPoolExecutor(max_workers=1)`` for async DB calls, transaction
    management, schema creation, and versioned migrations.
    """

    _connection_lock = threading.Lock()
    _configured: Dict[str, Any] = {}
    _local: threading.local
    db_path: str
    _op_lock: threading.RLock
    _executor: Optional[concurrent.futures.ThreadPoolExecutor]
    _shutdown_started: bool
    _instance_config: Dict[str, Any]

    # Текущая целевая версия схемы. Миграция 1 — переход с legacy-таблицы
    # `conversation_context` без session_id на новую схему с сессиями.
    # Миграция 2 — добавление колонки version (монотонный счётчик ревизий).
    # Миграция 3 — чисто дата-миграция (без изменения колонок): backfill
    # mode_key внутрь messages[0] системного сообщения в JSON `context` для
    # сессий, сохранённых до появления mode_key. См. LEGACY_PROMPT_FINGERPRINTS.
    # Миграция 4 — чисто дата-миграция: перевод сессий с удалёнными legacy-режимами
    # (например, artist, code_assistant и т.п.) на режим `assistant`.
    TARGET_SCHEMA_VERSION = 4

    # Миграции 1 и 2 меняют колонки conversation_context — их можно проверить по форме
    # таблицы. Миграция 3+ — чисто дата-миграции (mode_key живёт в JSON, не в колонке),
    # форма таблицы их не отражает. Поэтому reconcile не пытается судить о версиях выше
    # этого потолка — иначе завершённая миграция 3 выглядела бы «убежавшей вперёд формы»
    # и откатывалась бы на каждом старте.
    SHAPE_VERIFIABLE_SCHEMA_VERSION = 2

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        journal_mode: Optional[str] = None,
        max_sessions: Optional[int] = None,
        default_model: Optional[str] = None,
        init: bool = True,
    ) -> None:
        self._init_connection_manager(
            db_path=db_path,
            journal_mode=journal_mode,
            max_sessions=max_sessions,
            default_model=default_model,
            init=init,
        )

    def _init_connection_manager(
        self,
        *,
        db_path: Optional[str] = None,
        journal_mode: Optional[str] = None,
        max_sessions: Optional[int] = None,
        default_model: Optional[str] = None,
        init: bool = True,
    ) -> None:
        bot_dir = os.path.dirname(_DB_PACKAGE_DIR)
        self._instance_config = {}
        if journal_mode is not None:
            self._instance_config["journal_mode"] = _normalize_journal_mode(journal_mode)
        if max_sessions is not None:
            self._instance_config["max_sessions"] = int(max_sessions)
        if default_model is not None:
            self._instance_config["default_model"] = default_model

        self.db_path = (
            db_path
            or self._configured.get("db_path")
            or os.getenv("DB_PATH")
            or os.path.join(bot_dir, "user_data.db")
        )
        self._op_lock = threading.RLock()
        self._executor = None
        self._shutdown_started = False
        self._local = threading.local()
        if init:
            try:
                self.init_db()
            except Exception:
                self.shutdown()
                self._close_db_thread_connection()
                raise

    def _get_configured(self, key: str) -> Any:
        instance_cfg = getattr(self, "_instance_config", None)
        if isinstance(instance_cfg, dict) and key in instance_cfg:
            return instance_cfg[key]
        return self._configured.get(key)

    @staticmethod
    def _warn_if_sync_call_from_event_loop() -> None:
        """Логирует WARNING (один раз на каждое место вызова), если синхронный
        `Database.*` вызван из потока event loop.

        Такой вызов блокирует loop и может упереться в `_op_lock`, который держит
        приостановленная `DbHandle.transaction()` (см. `DatabaseLockTimeoutError`).
        Уровень именно WARNING: дефолтный уровень бота — INFO (`bot/__main__.py`),
        и DEBUG-сообщение в прод-логах никогда бы не появилось. Ограничение
        «один раз на call-site» — чтобы горячие пути (`/help`, `/stats`, ...)
        не засоряли лог на каждом запросе.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        frame: FrameType | None = sys._getframe(1)
        while frame is not None:
            filename = os.path.normpath(frame.f_code.co_filename)
            if (
                filename == _DATABASE_FACADE_PATH
                or filename.startswith(_DB_PACKAGE_DIR + os.sep)
                or filename.endswith("contextlib.py")
            ):
                frame = frame.f_back
                continue
            break
        site = f"{frame.f_code.co_filename}:{frame.f_lineno}" if frame is not None else "<unknown>"
        with _SYNC_CALL_WARNED_SITES_LOCK:
            if site in _SYNC_CALL_WARNED_SITES:
                return
            _SYNC_CALL_WARNED_SITES.add(site)
        logger.warning(
            "Sync Database call from the event loop thread at %s; prefer the "
            "*_async method to avoid blocking the loop (logged once per call site).",
            site,
            stack_info=True,
        )

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Контекстный менеджер для потокобезопасного доступа к соединению.

        Реентерабельный: вложенные `with get_connection()` в одном потоке
        переиспользуют одно соединение и коммитят/откатывают только на самом
        внешнем выходе. Это нужно, чтобы `transaction()` мог обернуть несколько
        существующих `with get_connection()`-блоков в одну атомарную единицу.
        """
        self._warn_if_sync_call_from_event_loop()
        if not hasattr(self._local, "connection"):
            with self._connection_lock:
                timeout = _numeric_env("SQLITE_TIMEOUT", 5.0, float, minimum=0.0)
                self._local.connection = sqlite3.connect(self.db_path, timeout=timeout)
                self._local.connection.row_factory = sqlite3.Row
                self._local.connection.execute("PRAGMA foreign_keys = ON")
                journal_mode = self._get_configured("journal_mode") or _sqlite_journal_mode_from_env()
                try:
                    self._local.connection.execute(f"PRAGMA journal_mode = {journal_mode}")
                except sqlite3.Error:
                    self._local.connection.execute("PRAGMA journal_mode = WAL")
                busy_timeout = _numeric_env("SQLITE_BUSY_TIMEOUT_MS", 5000, int, minimum=0)
                self._local.connection.execute(f"PRAGMA busy_timeout = {busy_timeout}")
        if not hasattr(self._local, "depth"):
            self._local.depth = 0

        lock_timeout = _numeric_env("DB_OP_LOCK_TIMEOUT_SECONDS", 15.0, float, minimum=0.0)
        if not self._op_lock.acquire(timeout=lock_timeout):
            raise DatabaseLockTimeoutError(
                f"Timed out after {lock_timeout}s waiting for Database._op_lock; "
                "an open DbHandle.transaction() may be holding it while suspended "
                "on the event loop, or a slow query is running concurrently. See "
                "docs/remediation_2026-09-04/T08-db-deadlock.md."
            )
        self._local.depth += 1
        is_outer = self._local.depth == 1
        try:
            yield self._local.connection
        except BaseException:
            if is_outer:
                try:
                    self._local.connection.rollback()
                except sqlite3.Error:
                    pass
            raise
        else:
            if is_outer:
                try:
                    self._local.connection.commit()
                except sqlite3.Error:
                    try:
                        self._local.connection.rollback()
                    except sqlite3.Error:
                        pass
                    raise
        finally:
            self._local.depth -= 1
            self._op_lock.release()

    @contextmanager
    def transaction(self, immediate: bool = True) -> Generator[sqlite3.Connection, None, None]:
        """Атомарная транзакция поверх (возможно нескольких) `get_connection()`.

        На самом внешнем уровне открывает `BEGIN IMMEDIATE`, чтобы захватить
        write-lock сразу и не зависеть от sqlite3 deferred-режима. Вложенные
        вызовы переиспользуют ту же транзакцию (тогда BEGIN не повторяется и
        управляющий commit/rollback делает внешний `transaction()`).
        """
        with self.get_connection() as conn:
            started = False
            if self._local.depth == 1 and not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
                started = True
            try:
                yield conn
            except BaseException:
                if started:
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                raise

    def __del__(self) -> None:
        """Закрываем соединение текущего треда при сборке объекта."""
        try:
            self.shutdown()
        except Exception:
            pass
        try:
            self._close_db_thread_connection()
        except Exception:
            pass

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """Лениво создаёт и возвращает ThreadPoolExecutor с одним воркером.

        max_workers=1 гарантирует ровно одно thread-local соединение воркера
        и сериализацию async-операций БД без дополнительных локов.
        """
        if self._executor is not None:
            return self._executor
        with self._op_lock:
            if self._shutdown_started:
                # После shutdown() новый пул не создаём: иначе «зависшая» фоновая
                # задача, сделавшая async-вызов к БД во время остановки, молча
                # породила бы осиротевший воркер-поток и ещё одно соединение.
                raise RuntimeError("Database is shut down; async DB access is no longer available")
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="db-worker"
                )
        return self._executor

    def _close_db_thread_connection(self) -> None:
        """Закрывает thread-local соединение текущего потока (вызывается из воркера)."""
        local = getattr(self, "_local", None)
        if local is None:
            return
        conn = getattr(local, "connection", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            try:
                del local.connection
            except AttributeError:
                pass

    def shutdown(self) -> None:
        """Закрывает воркер-соединение и останавливает executor (best-effort)."""
        try:
            with self._op_lock:
                self._shutdown_started = True
                executor = self._executor
                if executor is None:
                    return
                self._executor = None
            try:
                future = executor.submit(self._close_db_thread_connection)
                future.result(timeout=5)
            except Exception:
                pass
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass
        except Exception:
            pass

    async def _run_in_db_thread(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Запускает sync-функцию в единственном db-worker потоке.

        ВНИМАНИЕ: нельзя вызывать `db`/`db_handle` методы (кроме
        `tx.execute`/`tx.fetch_one`/`tx.fetch_all`) изнутри тела
        `async with db_handle.transaction() as tx:` — тот же таск уже держит
        `_db_handle_transaction_lock`, а `asyncio.Lock` не реентерабелен;
        вместо зависания здесь вылетает понятная ошибка.
        """
        lock = getattr(self, "_db_handle_transaction_lock", None)
        if lock is not None and not _DB_HANDLE_TRANSACTION_LOCK_BYPASS.get():
            if _is_transaction_open_on_current_task():
                raise RuntimeError(
                    "Database call attempted from inside an open "
                    "DbHandle.transaction() body on the same task; use "
                    "tx.execute/tx.fetch_one/tx.fetch_all instead."
                )
            async with lock:
                return await self._run_in_db_thread_unlocked(func, *args, **kwargs)
        return await self._run_in_db_thread_unlocked(func, *args, **kwargs)

    async def _run_in_db_thread_unlocked(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(
            self._get_executor(),
            lambda: ctx.run(func, *args, **kwargs),
        )

    async def _run_db_method(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        return await self._run_in_db_thread(getattr(self, method_name), *args, **kwargs)

    def init_db(self) -> None:
        """Инициализация базы данных и создание необходимых таблиц."""
        try:
            logger.info(f"Initializing database at {self.db_path}")
            with self.get_connection() as conn:
                cursor = conn.cursor()

                # Версионирование схемы. Раньше миграция запускалась по
                # «сниффингу» наличия колонки session_id; при крэше посередине
                # миграции БД могла остаться в состоянии без conversation_context,
                # но с conversation_context_old — последующий init_db не понимал
                # этого. Теперь храним версию явно и восстанавливаем _old.
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_version (
                        version INTEGER PRIMARY KEY,
                        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                self._recover_from_failed_migration(cursor)

                # Таблица для пользовательских настроек
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_settings (
                        user_id INTEGER PRIMARY KEY,
                        settings TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_settings (
                        chat_id TEXT PRIMARY KEY,
                        settings TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tool_call_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT,
                        chat_id TEXT,
                        user_id TEXT,
                        plugin_name TEXT,
                        function_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        duration_ms INTEGER NOT NULL DEFAULT 0,
                        error TEXT,
                        direct_result INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_tool_call_events_chat_created
                    ON tool_call_events(chat_id, created_at)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_tool_call_events_created_at
                    ON tool_call_events(created_at)
                    """
                )

                # Таблица для контекста разговора с поддержкой сессий
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_context (
                        user_id INTEGER,
                        context TEXT NOT NULL,
                        model TEXT NOT NULL,
                        parse_mode TEXT NOT NULL,
                        temperature FLOAT NOT NULL,
                        max_tokens_percent INTEGER DEFAULT 100,
                        session_id TEXT,
                        session_name TEXT DEFAULT NULL,
                        is_active INTEGER DEFAULT 0,
                        message_count INTEGER DEFAULT 0,
                        version INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (user_id, session_id)
                    )
                    """
                )

                # Таблица для хранения информации об изображениях
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        chat_id INTEGER NOT NULL,
                        file_id TEXT NOT NULL,
                        file_id_hash TEXT NOT NULL,
                        file_path TEXT,
                        status TEXT NOT NULL DEFAULT 'pending',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES user_settings(user_id)
                    )
                    """
                )

                # Добавляем индекс для быстрого поиска по хешу
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_file_id_hash ON images(file_id_hash)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_images_user_created
                    ON images(user_id, created_at)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_images_user_chat_created
                    ON images(user_id, chat_id, created_at)
                    """
                )

                # Таблица единого каталога файлов текущей сессии
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS session_files (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        short_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        chat_id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        kind TEXT NOT NULL,
                        origin TEXT NOT NULL,
                        parent_short_id TEXT,
                        telegram_file_id TEXT,
                        telegram_message_id INTEGER,
                        local_path TEXT,
                        file_name TEXT,
                        mime_type TEXT,
                        size_bytes INTEGER,
                        summary TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (session_id, short_id)
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_session_files_session_id_id
                    ON session_files(session_id, id)
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_session_files_chat_msg
                    ON session_files(chat_id, telegram_message_id, session_id)
                    """
                )

                self._apply_schema_migrations(cursor)

                # Индекс для быстрого поиска сессий (создаем после миграции)
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_conversation_context_session
                    ON conversation_context(user_id, session_id, is_active)
                    """
                )

                self._deduplicate_active_sessions(cursor)
                cursor.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_conversation_context_one_active
                    ON conversation_context(user_id)
                    WHERE is_active = 1
                    """
                )

                conn.commit()
                logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing database: {e}", exc_info=True)
            raise

    def _schema_version(self, cursor: sqlite3.Cursor) -> int:
        cursor.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version")
        return int(cursor.fetchone()[0])

    def _schema_migrations(self) -> tuple[tuple[int, Any], ...]:
        return (
            (1, self._migrate_conversation_context_to_sessions),
            (2, self._migrate_conversation_context_version_column),
            (3, self._migrate_conversation_context_backfill_mode_key),
            (4, self._migrate_conversation_context_retired_modes),
        )

    def _apply_schema_migrations(self, cursor: sqlite3.Cursor) -> None:
        self._reconcile_schema_version_with_shape(cursor)
        current_version = self._schema_version(cursor)
        for version, migration in self._schema_migrations():
            if current_version >= version:
                continue
            migration(cursor)
            cursor.execute(
                "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
                (version,),
            )
            current_version = version

    def _reconcile_schema_version_with_shape(self, cursor: sqlite3.Cursor) -> None:
        columns = set(self._conversation_context_columns(cursor))
        actual_version = 0
        if "session_id" in columns:
            actual_version = 1
        if "version" in columns:
            actual_version = 2
        recorded_version = self._schema_version(cursor)
        if recorded_version <= actual_version:
            return
        if recorded_version > self.SHAPE_VERIFIABLE_SCHEMA_VERSION:
            return
        logger.warning(
            "schema_version=%s is ahead of conversation_context shape=%s; resetting to %s",
            recorded_version,
            sorted(columns),
            actual_version,
        )
        cursor.execute("DELETE FROM schema_version WHERE version > ?", (actual_version,))

    def _conversation_context_columns(self, cursor: sqlite3.Cursor) -> list[str]:
        cursor.execute("PRAGMA table_info(conversation_context)")
        return [row[1] for row in cursor.fetchall()]

    def _migrate_conversation_context_to_sessions(self, cursor: sqlite3.Cursor) -> None:
        columns = self._conversation_context_columns(cursor)
        if "session_id" in columns:
            logger.info("Migration 1: conversation_context already has session_id")
            return

        logger.warning("Migration 1: adding session support to conversation_context")
        cursor.execute("ALTER TABLE conversation_context RENAME TO conversation_context_old")
        cursor.execute(
            """
            CREATE TABLE conversation_context (
                user_id INTEGER,
                context TEXT NOT NULL,
                model TEXT NOT NULL,
                parse_mode TEXT NOT NULL,
                temperature FLOAT NOT NULL,
                max_tokens_percent INTEGER DEFAULT 100,
                session_id TEXT,
                session_name TEXT DEFAULT NULL,
                is_active INTEGER DEFAULT 0,
                message_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, session_id)
            )
            """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_conversation_context_session
            ON conversation_context(user_id, session_id, is_active)
            """
        )

        model_expr = "COALESCE(model, ?)" if "model" in columns else "?"
        default_context = '{"messages": []}'
        cursor.execute(
            f"""
            INSERT INTO conversation_context
            (user_id, context, model, parse_mode, temperature, max_tokens_percent,
             session_id, session_name, is_active, message_count, created_at, updated_at)
            SELECT
                user_id,
                COALESCE(context, ?),
                {model_expr},
                COALESCE(parse_mode, 'HTML'),
                COALESCE(temperature, 0.8),
                COALESCE(max_tokens_percent, 100),
                hex(randomblob(16)) as session_id,
                'Первоначальная сессия' as session_name,
                1 as is_active,
                0 as message_count,
                COALESCE(created_at, CURRENT_TIMESTAMP),
                COALESCE(updated_at, CURRENT_TIMESTAMP)
            FROM conversation_context_old
            """,
            (default_context, self._get_configured("default_model") or _first_openai_model_from_env()),
        )

        cursor.execute("DROP TABLE conversation_context_old")
        logger.info("Migration 1: conversation_context session migration complete")

    def _migrate_conversation_context_version_column(self, cursor: sqlite3.Cursor) -> None:
        columns = self._conversation_context_columns(cursor)
        if "version" in columns:
            logger.info("Migration 2: conversation_context already has version")
            return
        logger.info("Migration 2: adding version column to conversation_context")
        cursor.execute(
            "ALTER TABLE conversation_context ADD COLUMN version INTEGER NOT NULL DEFAULT 0"
        )

    def _migrate_conversation_context_backfill_mode_key(self, cursor: sqlite3.Cursor) -> None:
        """Миграция 3: чисто данные, без изменения колонок. Для сессий без mode_key
        в system-сообщении находит режим по sha256 старого (до правок T06) prompt_start
        и проставляет mode_key. Идемпотентна: пропускает строки, где mode_key уже есть
        или контент не совпал ни с одним слепком."""
        cursor.execute("SELECT user_id, session_id, context FROM conversation_context")
        rows = cursor.fetchall()
        updated = 0
        for user_id, session_id, context_json in rows:
            try:
                context = json.loads(context_json)
            except (TypeError, ValueError):
                continue
            messages = context.get("messages") if isinstance(context, dict) else None
            if not isinstance(messages, list) or not messages:
                continue
            first = messages[0]
            if not isinstance(first, dict) or first.get("role") != "system":
                continue
            if first.get("mode_key"):
                continue
            content = first.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            fingerprint = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
            mode_key = LEGACY_PROMPT_FINGERPRINTS.get(fingerprint)
            if not mode_key:
                continue
            first["mode_key"] = mode_key
            cursor.execute(
                "UPDATE conversation_context SET context = ?, version = version + 1 "
                "WHERE user_id = ? AND session_id = ?",
                (json.dumps(context, ensure_ascii=False), user_id, session_id),
            )
            updated += 1
        logger.info("Migration 3: backfilled mode_key for %d session(s)", updated)

    def _migrate_conversation_context_retired_modes(self, cursor: sqlite3.Cursor) -> None:
        """Миграция 4: чисто данные, без изменения колонок. Переводит сессии,
        у которых в system-сообщении остался один из удалённых legacy-режимов
        (есть в LEGACY_PROMPT_FINGERPRINTS, но отсутствует в текущем chat_modes.yml),
        на режим `assistant` с актуальным системным промптом. Идемпотентна."""
        from ..chat_modes_registry import ChatModesRegistry

        modes_path = os.path.join(os.path.dirname(_DB_PACKAGE_DIR), "chat_modes.yml")
        registry = ChatModesRegistry(modes_path)
        all_modes = registry.all_modes()
        valid_modes = set(all_modes.keys())
        if not valid_modes or "assistant" not in valid_modes:
            logger.warning("Migration 4: skipped (chat_modes.yml unavailable at %s)", modes_path)
            return

        retired_modes = set(LEGACY_PROMPT_FINGERPRINTS.values()) - valid_modes
        if not retired_modes:
            return

        assistant_cfg = all_modes.get("assistant") or {}
        assistant_prompt = assistant_cfg.get("prompt_start")

        cursor.execute("SELECT user_id, session_id, context FROM conversation_context")
        rows = cursor.fetchall()
        updated = 0
        for user_id, session_id, context_json in rows:
            try:
                context = json.loads(context_json)
            except (TypeError, ValueError):
                continue
            messages = context.get("messages") if isinstance(context, dict) else None
            if not isinstance(messages, list) or not messages:
                continue
            first = messages[0]
            if not isinstance(first, dict) or first.get("role") != "system":
                continue
            mode_key = first.get("mode_key")
            if mode_key not in retired_modes:
                continue
            first["mode_key"] = "assistant"
            if isinstance(assistant_prompt, str) and assistant_prompt.strip():
                first["content"] = assistant_prompt
            cursor.execute(
                "UPDATE conversation_context SET context = ?, version = version + 1 "
                "WHERE user_id = ? AND session_id = ?",
                (json.dumps(context, ensure_ascii=False), user_id, session_id),
            )
            updated += 1
        logger.info("Migration 4: migrated %d session(s) from retired modes to assistant", updated)

    def _recover_from_failed_migration(self, cursor: sqlite3.Cursor) -> None:
        """Восстанавливает БД, если предыдущая миграция упала между RENAME и DROP."""
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_context_old'"
        )
        if cursor.fetchone() is None:
            return
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_context'"
        )
        has_new = cursor.fetchone() is not None
        if not has_new:
            logger.warning("Recovering conversation_context from _old after crashed migration")
            cursor.execute("ALTER TABLE conversation_context_old RENAME TO conversation_context")
            cursor.execute("DELETE FROM schema_version WHERE version >= 1")
            return
        # Why: DROP _old делаем только если new — это уже мигрированная схема
        # (имеет session_id). Иначе мы рискуем потерять данные пользователей.
        cursor.execute("PRAGMA table_info(conversation_context)")
        new_columns = {row[1] for row in cursor.fetchall()}
        if "session_id" not in new_columns:
            logger.error(
                "Refusing to drop conversation_context_old: new table lacks session_id, "
                "manual intervention required."
            )
            return
        # Compare row counts: if _old has more rows than new, the migration was partial
        # and data is safer in _old — restore it rather than losing rows.
        cursor.execute("SELECT COUNT(*) FROM conversation_context_old")
        old_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM conversation_context")
        new_count = cursor.fetchone()[0]
        if old_count > new_count:
            logger.warning(
                "conversation_context_old has more rows (%d) than new table (%d); "
                "migration was partial — dropping incomplete new table and restoring _old",
                old_count,
                new_count,
            )
            cursor.execute("DROP TABLE conversation_context")
            cursor.execute("ALTER TABLE conversation_context_old RENAME TO conversation_context")
            cursor.execute("DELETE FROM schema_version WHERE version >= 1")
            return
        logger.warning("Dropping stale conversation_context_old leftover")
        cursor.execute("DROP TABLE conversation_context_old")

    def _deduplicate_active_sessions(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute(
            """
            SELECT user_id
            FROM conversation_context
            WHERE is_active = 1
            GROUP BY user_id
            HAVING COUNT(*) > 1
            """
        )
        user_ids = [row[0] for row in cursor.fetchall()]
        for user_id in user_ids:
            cursor.execute(
                """
                SELECT rowid
                FROM conversation_context
                WHERE user_id = ? AND is_active = 1
                ORDER BY updated_at DESC, created_at DESC, rowid DESC
                """,
                (user_id,),
            )
            rows = cursor.fetchall()
            if not rows:
                continue
            keep_rowid = rows[0][0]
            cursor.execute(
                """
                UPDATE conversation_context
                SET is_active = 0
                WHERE user_id = ? AND is_active = 1 AND rowid != ?
                """,
                (user_id, keep_rowid),
            )

    def migrate_conversation_context(self) -> None:
        """Атомарная миграция conversation_context на схему с session_id.

        Раньше: ALTER+CREATE+INSERT+DROP делались внутри `with get_connection`
        самой `init_db`, что коммитило промежуточные DDL вместе с другими
        CREATE'ами init_db (ALTER RENAME уже виден другим коннекшнам). При
        крэше между RENAME и DROP БД оставалась без основной таблицы и теряла
        все сессии. Сейчас вся миграция — отдельный `transaction()` с BEGIN
        IMMEDIATE и финальным INSERT в schema_version. Восстановление _old
        выполняется в _recover_from_failed_migration на старте.
        """
        try:
            logger.info("Начало миграции conversation_context")
            with self.transaction() as conn:
                cursor = conn.cursor()
                if self._schema_version(cursor) >= 1:
                    return
                self._migrate_conversation_context_to_sessions(cursor)
                cursor.execute(
                    "INSERT OR IGNORE INTO schema_version (version) VALUES (1)",
                )
                logger.info("Миграция conversation_context завершена успешно")
        except Exception as e:
            logger.error(f"Ошибка миграции базы данных: {e}", exc_info=True)
            raise

    def _ensure_user(self, cursor: sqlite3.Cursor, user_id: int) -> None:
        """Гарантирует наличие строки в user_settings для user_id.

        Раньше тот же INSERT OR IGNORE инлайнился в save_image (FK requirement)
        и нигде больше, из-за чего conversation_context/save_user_model могли
        работать без user_settings. Helper унифицирует паттерн.
        """
        cursor.execute(
            "INSERT OR IGNORE INTO user_settings (user_id, settings) VALUES (?, ?)",
            (user_id, "{}"),
        )
