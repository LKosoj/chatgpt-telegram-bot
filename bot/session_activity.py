"""Track sessions used by live and background requests in this bot process."""

from collections import Counter
from threading import RLock

# Database mutations use the same lock from the SQLite worker thread.
session_activity_lock = RLock()
_active_sessions: Counter[tuple[int, str]] = Counter()


class SessionInUseError(RuntimeError):
    """The operation would remove a session that a request is still using."""


def protected_session_ids(owner_id: int) -> set[str]:
    with session_activity_lock:
        return {session_id for owner, session_id in _active_sessions if owner == owner_id}


def remember_session(owner_id: int, session_id: str | None) -> None:
    if session_id:
        with session_activity_lock:
            _active_sessions[owner_id, session_id] += 1


def forget_session(owner_id: int, session_id: str | None) -> None:
    if session_id:
        with session_activity_lock:
            key = (owner_id, session_id)
            if _active_sessions[key] > 1:
                _active_sessions[key] -= 1
            else:
                _active_sessions.pop(key, None)
