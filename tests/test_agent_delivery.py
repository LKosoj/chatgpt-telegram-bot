import logging
import tempfile
from types import SimpleNamespace

import pytest
from telegram import MessageEntity

from bot.agent_delivery import send_agent_response, send_text_chunks


class FakeBot:
    def __init__(self, *, rich_exception=None):
        self.calls = []
        self.rich_exception = rich_exception

    async def send_message(self, **kwargs):
        self.calls.append(("message", kwargs))
        return SimpleNamespace(message_id=len(self.calls))

    async def _post(self, endpoint, data=None, **kwargs):
        self.calls.append(("post", {"endpoint": endpoint, "data": data, "kwargs": kwargs}))
        if self.rich_exception is not None:
            raise self.rich_exception
        return SimpleNamespace(message_id=len(self.calls))

    async def send_document(self, **kwargs):
        document = kwargs.get("document")
        kwargs = dict(kwargs)
        kwargs["document_name"] = getattr(document, "name", document)
        self.calls.append(("document", kwargs))
        return SimpleNamespace(message_id=len(self.calls))

    async def send_photo(self, **kwargs):
        self.calls.append(("photo", kwargs))
        return SimpleNamespace(message_id=len(self.calls))

    async def send_animation(self, **kwargs):
        self.calls.append(("animation", kwargs))
        return SimpleNamespace(message_id=len(self.calls))


@pytest.mark.asyncio
async def test_send_agent_response_final_sends_artifacts_before_text(tmp_path):
    artifact = tmp_path / "report.txt"
    artifact.write_text("hello", encoding="utf-8")
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response={
            "direct_result": {
                "kind": "final",
                "format": "mixed",
                "text": "**Done**",
                "artifacts": [
                    {
                        "kind": "file",
                        "format": "path",
                        "file_path": str(artifact),
                        "caption": "Report",
                    }
                ],
            }
        },
        reply_to_message_id=77,
        message_thread_id=88,
    )

    assert [kind for kind, _kwargs in bot.calls] == ["document", "message"]
    document_kwargs = bot.calls[0][1]
    assert document_kwargs["chat_id"] == 123
    assert document_kwargs["reply_to_message_id"] == 77
    assert document_kwargs["message_thread_id"] == 88
    assert document_kwargs["caption"] == "Report"
    assert document_kwargs["document_name"] == str(artifact)
    message_kwargs = bot.calls[1][1]
    assert message_kwargs["text"] == "Done"
    assert message_kwargs["reply_to_message_id"] == 77
    assert message_kwargs["message_thread_id"] == 88
    assert message_kwargs["parse_mode"] is None
    assert all(isinstance(entity, MessageEntity) for entity in message_kwargs["entities"])
    assert [message.message_id for message in sent] == [1, 2]
    assert artifact.exists()


@pytest.mark.asyncio
async def test_send_agent_response_missing_path_reports_unavailable(tmp_path):
    missing = tmp_path / "missing.txt"
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response={
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": str(missing),
            }
        },
        reply_to_message_id=77,
        message_thread_id=88,
    )

    assert sent == []
    assert [kind for kind, _kwargs in bot.calls] == ["message"]
    kwargs = bot.calls[0][1]
    assert kwargs["text"] == "Artifact path is unavailable: missing.txt"
    assert kwargs["reply_to_message_id"] == 77
    assert kwargs["message_thread_id"] == 88
    assert kwargs["parse_mode"] is None


@pytest.mark.asyncio
async def test_send_agent_response_file_path_cleans_up_after_delivery(tmp_path):
    artifact = tmp_path / "report.txt"
    artifact.write_text("hello", encoding="utf-8")
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response={
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": str(artifact),
            }
        },
    )

    assert [kind for kind, _kwargs in bot.calls] == ["document"]
    assert bot.calls[0][1]["document_name"] == str(artifact)
    assert [message.message_id for message in sent] == [1]
    assert not artifact.exists()


@pytest.mark.asyncio
async def test_send_agent_response_file_path_cleans_up_expanded_home_path(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    artifact = home / "report.txt"
    artifact.write_text("hello", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response={
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": "~/report.txt",
            }
        },
    )

    assert [kind for kind, _kwargs in bot.calls] == ["document"]
    assert bot.calls[0][1]["document_name"] == str(artifact)
    assert [message.message_id for message in sent] == [1]
    assert not artifact.exists()


@pytest.mark.asyncio
async def test_send_agent_response_rejects_path_outside_allowed_locations(
    tmp_path, monkeypatch, tmp_path_factory
):
    fake_tempdir = tmp_path / "faketemp"
    fake_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tempdir))

    outside_dir = tmp_path_factory.mktemp("outside")
    artifact = outside_dir / "report.txt"
    artifact.write_text("hello", encoding="utf-8")
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response={
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": str(artifact),
            }
        },
    )

    assert sent == []
    assert [kind for kind, _kwargs in bot.calls] == ["message"]
    kwargs = bot.calls[0][1]
    assert kwargs["text"] == f"Artifact path is unavailable: {artifact.name}"


@pytest.mark.asyncio
async def test_send_text_chunks_uses_entities_for_markdown():
    bot = FakeBot()

    await send_text_chunks(bot, chat_id=123, text="**hello**")

    kwargs = bot.calls[0][1]
    assert kwargs["text"] == "hello"
    assert kwargs["parse_mode"] is None
    assert all(isinstance(entity, MessageEntity) for entity in kwargs["entities"])


@pytest.mark.asyncio
async def test_send_agent_response_rich_enabled_sends_single_rich_message():
    bot = FakeBot()

    sent = await send_agent_response(
        bot,
        chat_id=123,
        response="**hello**",
        reply_to_message_id=77,
        message_thread_id=88,
        config={"telegram_rich_messages": "auto"},
    )

    assert [kind for kind, _kwargs in bot.calls] == ["post"]
    assert sent[0].message_id == 1
    call = bot.calls[0][1]
    assert call["endpoint"] == "sendRichMessage"
    assert call["data"] == {
        "chat_id": 123,
        "message_thread_id": 88,
        "rich_message": {"markdown": "**hello**"},
        "reply_parameters": {"message_id": 77, "allow_sending_without_reply": True},
    }
    assert call["kwargs"] == {"api_kwargs": None}


@pytest.mark.asyncio
async def test_send_text_chunks_rich_auto_failure_falls_back_with_warning(caplog):
    bot = FakeBot(rich_exception=RuntimeError("boom"))
    caplog.set_level(logging.WARNING, logger="bot.agent_delivery")

    sent = await send_text_chunks(
        bot,
        chat_id=123,
        text="**hello**",
        config={"telegram_rich_messages": "auto"},
    )

    assert [kind for kind, _kwargs in bot.calls] == ["post", "message"]
    assert sent[0].message_id == 2
    kwargs = bot.calls[1][1]
    assert kwargs["text"] == "hello"
    assert kwargs["parse_mode"] is None
    assert all(isinstance(entity, MessageEntity) for entity in kwargs["entities"])
    assert "Rich markdown delivery failed; falling back to legacy text delivery" in caplog.text


@pytest.mark.asyncio
async def test_send_text_chunks_rich_required_failure_raises():
    bot = FakeBot(rich_exception=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await send_text_chunks(
            bot,
            chat_id=123,
            text="**hello**",
            config={"telegram_rich_messages": "required"},
        )

    assert [kind for kind, _kwargs in bot.calls] == ["post"]


@pytest.mark.asyncio
async def test_send_text_chunks_reply_allows_sending_without_reply():
    bot = FakeBot()

    await send_text_chunks(bot, chat_id=1, text="hi", reply_to_message_id=5)
    await send_text_chunks(bot, chat_id=1, text="hi")

    assert bot.calls[0][1]["allow_sending_without_reply"] is True
    assert "allow_sending_without_reply" not in bot.calls[1][1]


@pytest.mark.asyncio
async def test_send_agent_response_file_reply_allows_sending_without_reply(tmp_path):
    artifact = tmp_path / "report.txt"
    artifact.write_text("hello", encoding="utf-8")
    bot = FakeBot()

    await send_agent_response(
        bot,
        chat_id=1,
        response={"direct_result": {"kind": "file", "format": "path", "file_path": str(artifact)}},
        reply_to_message_id=9,
        storage_root=str(tmp_path),
    )

    document_calls = [kw for kind, kw in bot.calls if kind == "document"]
    assert document_calls and document_calls[0]["allow_sending_without_reply"] is True


@pytest.mark.asyncio
async def test_send_agent_response_session_file_requires_session_id(tmp_path):
    from bot.session_files import session_files_workspace
    workspace = session_files_workspace(str(tmp_path), "sess-1")
    workspace.mkdir(parents=True)
    artifact = workspace / "F1_a.txt"
    artifact.write_text("hello", encoding="utf-8")
    response = {"direct_result": {"kind": "file", "format": "path", "file_path": str(artifact)}}

    rejected = FakeBot()
    await send_agent_response(rejected, chat_id=1, response=response, storage_root=str(tmp_path))
    assert [kind for kind, _ in rejected.calls] == ["message"]

    accepted = FakeBot()
    await send_agent_response(
        accepted, chat_id=1, response=response, storage_root=str(tmp_path), session_id="sess-1"
    )
    assert [kind for kind, _ in accepted.calls] == ["document"]


@pytest.mark.asyncio
async def test_resolve_delivery_session_id_returns_id_or_none_on_error():
    from bot.agent_delivery import resolve_delivery_session_id

    class Db:
        async def get_active_session_id_async(self, chat_id):
            return "s-1"

    class BrokenDb:
        async def get_active_session_id_async(self, chat_id):
            raise RuntimeError("db down")

    assert await resolve_delivery_session_id(SimpleNamespace(db=Db()), 1) == "s-1"
    assert await resolve_delivery_session_id(SimpleNamespace(db=BrokenDb()), 1) is None
