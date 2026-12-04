"""Modular SQLite infrastructure and domain repositories for the bot database."""

from .connection import (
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
from .events_repo import EventsRepositoryMixin
from .files_repo import FilesRepositoryMixin
from .sessions_repo import (
    ConversationContextCorruptError,
    ConversationContextError,
    ConversationContextResult,
    SessionsRepositoryMixin,
)
from .settings_repo import SettingsRepositoryMixin

__all__ = [
    "ConversationContextCorruptError",
    "ConversationContextError",
    "ConversationContextResult",
    "DatabaseLockTimeoutError",
    "EventsRepositoryMixin",
    "FilesRepositoryMixin",
    "LEGACY_PROMPT_FINGERPRINTS",
    "SQLITE_JOURNAL_MODES",
    "SessionsRepositoryMixin",
    "SettingsRepositoryMixin",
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
