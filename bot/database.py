"""Facade combining ``SqliteConnectionManager`` and domain repositories.

Supports both:
- Direct non-singleton instantiation for DI and isolated tests:
  ``Database(db_path=..., singleton=False)`` or ``SqliteConnectionManager(db_path=...)``.
- Backwards-compatible default singleton behavior:
  ``Database.configure(...)``, ``Database()``, ``Database._reset_singleton()``.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional

from .db.connection import (
    LEGACY_PROMPT_FINGERPRINTS,
    SQLITE_JOURNAL_MODES,
    DatabaseLockTimeoutError,
    SqliteConnectionManager,
    _DB_HANDLE_TRANSACTION_LOCK_BYPASS,
    _DB_HANDLE_TRANSACTION_OPEN,
    _SYNC_CALL_WARNED_SITES,
    _SYNC_CALL_WARNED_SITES_LOCK,
    _TransactionMarker,
    _UNSET,
    _first_openai_model_from_env,
    _is_transaction_open_on_current_task,
    _normalize_journal_mode,
    _numeric_env,
    _sqlite_journal_mode_from_env,
)
from .db.events_repo import EventsRepositoryMixin
from .db.files_repo import FilesRepositoryMixin
from .db.sessions_repo import (
    ConversationContextCorruptError,
    ConversationContextError,
    ConversationContextResult,
    SessionsRepositoryMixin,
)
from .db.settings_repo import SettingsRepositoryMixin

logger = logging.getLogger(__name__)


class Database(
    SessionsRepositoryMixin,
    SettingsRepositoryMixin,
    FilesRepositoryMixin,
    EventsRepositoryMixin,
    SqliteConnectionManager,
):
    """Unified database facade over SQLite connection management and domain repos."""

    _instance: Optional["Database"] = None
    _lock = threading.Lock()
    _configured: Dict[str, Any] = {}  # explicit overrides set via configure(), empty by default

    @classmethod
    def configure(
        cls,
        *,
        db_path: Optional[str] = None,
        max_sessions: Optional[int] = None,
        journal_mode: Optional[str] = None,
        default_model: Optional[str] = None,
    ) -> None:
        """Explicit config for values otherwise read from env inside this module.

        Call before the first ``Database()`` construction (``bot/__main__.py``
        does this right before ``db = Database()``). Any argument left as
        ``None`` keeps today's env-var fallback for that value untouched —
        this is what the tests that ``monkeypatch.setenv(...)`` and call
        ``_reset_singleton()`` without ever calling ``configure()`` rely on.
        """
        if db_path is not None:
            cls._configured["db_path"] = db_path
        if max_sessions is not None:
            cls._configured["max_sessions"] = int(max_sessions)
        if journal_mode is not None:
            cls._configured["journal_mode"] = _normalize_journal_mode(journal_mode)
        if default_model is not None:
            cls._configured["default_model"] = default_model

    def __new__(
        cls,
        db_path: Optional[str] = None,
        *,
        singleton: Optional[bool] = None,
        journal_mode: Optional[str] = None,
        max_sessions: Optional[int] = None,
        default_model: Optional[str] = None,
    ) -> "Database":
        use_singleton = (db_path is None) if singleton is None else singleton
        if not use_singleton:
            instance = super(Database, cls).__new__(cls)
            instance._init_connection_manager(
                db_path=db_path,
                journal_mode=journal_mode,
                max_sessions=max_sessions,
                default_model=default_model,
            )
            return instance

        with cls._lock:
            if cls._instance is None:
                instance = super(Database, cls).__new__(cls)
                instance._init_connection_manager(
                    db_path=db_path,
                    journal_mode=journal_mode,
                    max_sessions=max_sessions,
                    default_model=default_model,
                )
                cls._instance = instance
            return cls._instance

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        singleton: Optional[bool] = None,
        journal_mode: Optional[str] = None,
        max_sessions: Optional[int] = None,
        default_model: Optional[str] = None,
    ) -> None:
        """Этот метод может быть вызван несколько раз, поэтому здесь не должно быть инициализации."""
        pass

    @classmethod
    def _reset_singleton(cls) -> None:
        """Reset the cached singleton (intended for tests)."""
        with cls._lock:
            instance = cls._instance
            cls._instance = None
            cls._configured = {}
            if instance is not None:
                instance.shutdown()
                instance._close_db_thread_connection()


__all__ = [
    "ConversationContextCorruptError",
    "ConversationContextError",
    "ConversationContextResult",
    "Database",
    "DatabaseLockTimeoutError",
    "LEGACY_PROMPT_FINGERPRINTS",
    "SQLITE_JOURNAL_MODES",
    "SqliteConnectionManager",
    "_DB_HANDLE_TRANSACTION_LOCK_BYPASS",
    "_DB_HANDLE_TRANSACTION_OPEN",
    "_SYNC_CALL_WARNED_SITES",
    "_SYNC_CALL_WARNED_SITES_LOCK",
    "_TransactionMarker",
    "_UNSET",
    "_first_openai_model_from_env",
    "_is_transaction_open_on_current_task",
    "_normalize_journal_mode",
    "_numeric_env",
    "_sqlite_journal_mode_from_env",
]
