import pytest

from bot.database import Database
from bot.db.sessions_repo import SessionCandidateChanged


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sessions.db"))
    Database._reset_singleton()
    instance = Database()
    yield instance
    Database._reset_singleton()


@pytest.mark.parametrize("broken_context", ["{", ""])
def test_corrupt_session_does_not_hide_others_or_export(db, tmp_path, monkeypatch, broken_context):
    first = db.create_session(1)
    second = db.create_session(1)
    with db.transaction() as conn:
        conn.execute("UPDATE conversation_context SET context = ? WHERE session_id = ?", (broken_context, first))
    sessions = db.list_user_sessions(1)
    assert {s["session_id"] for s in sessions} == {first, second}
    assert next(s for s in sessions if s["session_id"] == first)["context"] is None
    monkeypatch.chdir(tmp_path)
    assert db.export_sessions_to_yaml(1) is None
    assert not list(tmp_path.glob("exports/*"))


def test_delete_rechecks_version_inside_transaction(db):
    session_id = db.create_session(1)
    version = db.get_session_details(1, session_id)["version"]
    with db.transaction() as conn:
        conn.execute("UPDATE conversation_context SET version = version + 1 WHERE session_id = ?", (session_id,))
    with pytest.raises(SessionCandidateChanged):
        db.delete_session(1, session_id, expected_version=version)
    assert db.get_session_details(1, session_id) is not None


def test_replacement_rechecks_versions_in_transaction(db):
    session_id = db.create_session(1)
    version = db.get_session_details(1, session_id)["version"]
    with db.transaction() as conn:
        conn.execute("UPDATE conversation_context SET version = version + 1 WHERE session_id = ?", (session_id,))
    with pytest.raises(SessionCandidateChanged):
        db.create_session(1, max_sessions=1, expected_pruned_session_ids=[session_id], expected_pruned_versions={session_id: version})
    assert db.get_session_details(1, session_id) is not None
