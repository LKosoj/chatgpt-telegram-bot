import importlib.util
import io
import logging
import sys
import tempfile
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import MessageEntity
from telegram.constants import ReactionEmoji
from telegram.error import BadRequest


_INSERTED_MODULES = []


def _install_module_if_missing(name, module):
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = module
        _INSERTED_MODULES.append(name)


_markdown2 = types.ModuleType("markdown2")
_markdown2.markdown = lambda text, *args, **kwargs: text
_install_module_if_missing("markdown2", _markdown2)

from bot.utils import (  # noqa: E402
    cleanup_intermediate_files,
    direct_result_inline_fallback_text,
    handle_direct_result,
    is_direct_result,
    should_send_text_as_file,
)

for _module_name in _INSERTED_MODULES:
    sys.modules.pop(_module_name, None)


def _config():
    return {"enable_quoting": False}


def _reaction_response(value="👍"):
    return {
        "direct_result": {
            "kind": "reaction",
            "value": value,
        }
    }


class FakeReactionTarget:
    def __init__(self):
        self.set_reaction = AsyncMock(return_value=True)


class FakeMessage:
    def __init__(self, reply_to_message=None):
        self.message_id = 100
        self.is_topic_message = False
        self.message_thread_id = None
        self.reply_to_message = reply_to_message
        self.reply_text = AsyncMock(return_value=SimpleNamespace(message_id=200))
        self.reply_photo = AsyncMock(return_value=SimpleNamespace(message_id=203))
        self.reply_document = AsyncMock(return_value=SimpleNamespace(message_id=201))
        self.reply_animation = AsyncMock(return_value=SimpleNamespace(message_id=202))


class FakeUpdate:
    def __init__(self, message):
        self.message = message
        self.effective_message = message
        self.callback_query = None
        self.effective_chat = SimpleNamespace(id=123, type="private")


class FakeRichBot:
    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result if result is not None else {"ok": True}
        self.error = error

    async def _post(self, endpoint, data=None, **kwargs):
        self.calls.append((endpoint, data, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.mark.asyncio
async def test_handle_direct_result_reaction_without_format_sets_reply_target_reaction():
    target = FakeReactionTarget()
    message = FakeMessage(reply_to_message=target)
    response = _reaction_response(ReactionEmoji.FIRE.value)
    assert "format" not in response["direct_result"]

    await handle_direct_result(_config(), FakeUpdate(message), response)

    target.set_reaction.assert_awaited_once()
    reaction_call = target.set_reaction.await_args
    assert (
        reaction_call.args == (ReactionEmoji.FIRE.value,)
        or reaction_call.kwargs.get("reaction") == ReactionEmoji.FIRE.value
    )
    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_handle_direct_result_reaction_without_reply_target_sends_fallback_message():
    message = FakeMessage()

    sent_messages = await handle_direct_result(_config(), FakeUpdate(message), _reaction_response())

    message.reply_text.assert_awaited_once()
    assert message.reply_text.await_args.kwargs["text"].strip()
    assert sent_messages == [message.reply_text.return_value]


@pytest.mark.asyncio
async def test_handle_direct_result_text_branch_replies_with_entities():
    message = FakeMessage()

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "**hello** with [link](https://example.com)",
            }
        },
    )

    message.reply_text.assert_awaited_once()
    kwargs = message.reply_text.await_args.kwargs
    assert kwargs["text"] == "hello with link"
    assert kwargs["parse_mode"] is None
    assert all(isinstance(entity, MessageEntity) for entity in kwargs["entities"])
    assert {entity.type for entity in kwargs["entities"]} >= {"bold", "text_link"}
    assert sent_messages == [message.reply_text.return_value]


@pytest.mark.asyncio
async def test_handle_direct_result_text_branch_uses_rich_markdown():
    message = FakeMessage()
    bot = FakeRichBot()

    sent_messages = await handle_direct_result(
        {"enable_quoting": False, "telegram_rich_messages": "auto"},
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "**hello**",
            }
        },
        bot=bot,
    )

    message.reply_text.assert_not_called()
    assert bot.calls == [
        (
            "sendRichMessage",
            {
                "chat_id": 123,
                "rich_message": {"markdown": "**hello**"},
            },
            {"api_kwargs": None},
        )
    ]
    assert sent_messages == [{"ok": True}]


@pytest.mark.asyncio
async def test_handle_direct_result_text_branch_rich_auto_falls_back_with_warning(caplog):
    message = FakeMessage()
    bot = FakeRichBot(error=RuntimeError("rich unavailable"))

    caplog.set_level(logging.WARNING)
    sent_messages = await handle_direct_result(
        {"enable_quoting": False, "telegram_rich_messages": "auto"},
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": "**hello**",
            }
        },
        bot=bot,
    )

    message.reply_text.assert_awaited_once()
    assert message.reply_text.await_args.kwargs["text"] == "hello"
    assert sent_messages == [message.reply_text.return_value]
    assert "Telegram rich delivery failed; falling back to legacy delivery" in caplog.text


@pytest.mark.asyncio
async def test_handle_direct_result_text_branch_rich_required_raises():
    message = FakeMessage()
    bot = FakeRichBot(error=RuntimeError("rich unavailable"))

    with pytest.raises(RuntimeError, match="rich unavailable"):
        await handle_direct_result(
            {"enable_quoting": False, "telegram_rich_messages": "required"},
            FakeUpdate(message),
            {
                "direct_result": {
                    "kind": "text",
                    "format": "markdown",
                    "value": "**hello**",
                }
            },
            bot=bot,
        )

    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_final_skips_unavailable_optional_photo_and_sends_next_photo_and_text():
    message = FakeMessage()
    message.reply_photo.side_effect = [
        BadRequest("Failed to get http url content"),
        SimpleNamespace(message_id=203),
    ]
    photos = [
        {"kind": "photo", "format": "url", "value": url, "optional": True}
        for url in ("https://example.com/1.jpg", "https://example.com/2.jpg")
    ]
    response = {"direct_result": {"kind": "final", "artifacts": photos, "text": "Рецепты"}}

    sent = await handle_direct_result(_config(), FakeUpdate(message), response)

    assert message.reply_photo.await_args.kwargs["photo"] == photos[1]["value"]
    assert message.reply_text.await_args.kwargs["text"] == "Рецепты"
    assert [item.message_id for item in sent] == [203, 200]


@pytest.mark.asyncio
async def test_handle_direct_result_final_sends_artifacts_before_text(tmp_path):
    first_artifact = tmp_path / "one.pptx"
    second_artifact = tmp_path / "two.xlsx"
    first_artifact.write_bytes(b"one")
    second_artifact.write_bytes(b"two")
    message = FakeMessage()
    calls = []

    async def reply_document_side_effect(*args, **kwargs):
        calls.append(("document", kwargs["document"].name))
        return SimpleNamespace(message_id=201)

    async def reply_text_side_effect(*args, **kwargs):
        calls.append(("text", kwargs["text"]))
        return SimpleNamespace(message_id=200)

    message.reply_document.side_effect = reply_document_side_effect
    message.reply_text.side_effect = reply_text_side_effect

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "final",
                "format": "mixed",
                "text": "summary",
                "artifacts": [
                    {"kind": "file", "format": "path", "value": str(first_artifact)},
                    {"kind": "file", "format": "path", "value": str(second_artifact)},
                ],
            }
        },
    )

    message.reply_text.assert_awaited_once()
    assert message.reply_text.await_args.kwargs["text"] == "summary"
    assert message.reply_document.await_count == 2
    assert calls == [
        ("document", str(first_artifact)),
        ("document", str(second_artifact)),
        ("text", "summary"),
    ]
    assert [message.message_id for message in sent_messages] == [201, 201, 200]
    assert first_artifact.exists()
    assert second_artifact.exists()


@pytest.mark.asyncio
async def test_handle_direct_result_final_accepts_file_path_artifacts(tmp_path):
    artifact = tmp_path / "report.pdf"
    artifact.write_bytes(b"pdf")
    message = FakeMessage()
    calls = []

    async def reply_document_side_effect(*args, **kwargs):
        calls.append(("document", kwargs["document"].name, kwargs.get("caption")))
        return SimpleNamespace(message_id=201)

    async def reply_text_side_effect(*args, **kwargs):
        calls.append(("text", kwargs["text"], None))
        return SimpleNamespace(message_id=200)

    message.reply_document.side_effect = reply_document_side_effect
    message.reply_text.side_effect = reply_text_side_effect

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "final",
                "format": "mixed",
                "text": "summary",
                "artifacts": [
                    {
                        "kind": "file",
                        "format": "path",
                        "file_path": str(artifact),
                        "caption": "Report",
                    },
                ],
            }
        },
    )

    assert calls == [
        ("document", str(artifact), "Report"),
        ("text", "summary", None),
    ]
    assert [message.message_id for message in sent_messages] == [201, 200]
    assert artifact.exists()


@pytest.mark.asyncio
async def test_handle_direct_result_final_does_not_send_text_when_artifact_delivery_fails(tmp_path):
    artifact = tmp_path / "broken.pptx"
    artifact.write_bytes(b"data")
    message = FakeMessage()
    message.reply_document.side_effect = RuntimeError("telegram delivery failed")

    with pytest.raises(RuntimeError, match="telegram delivery failed"):
        await handle_direct_result(
            _config(),
            FakeUpdate(message),
            {
                "direct_result": {
                    "kind": "final",
                    "format": "mixed",
                    "text": "summary",
                    "artifacts": [
                        {"kind": "file", "format": "path", "value": str(artifact)},
                    ],
                }
            },
        )

    message.reply_document.assert_awaited_once()
    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_handle_direct_result_final_does_not_send_text_when_artifact_is_not_delivered(tmp_path):
    artifact = tmp_path / "broken.pptx"
    artifact.write_bytes(b"data")
    message = FakeMessage()

    with pytest.raises(RuntimeError, match="final artifact was not delivered"):
        await handle_direct_result(
            _config(),
            FakeUpdate(message),
            {
                "direct_result": {
                    "kind": "final",
                    "format": "mixed",
                    "text": "summary",
                    "artifacts": [
                        {"kind": "file", "format": "unknown", "value": str(artifact)},
                    ],
                }
            },
        )

    message.reply_document.assert_not_called()
    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_handle_direct_result_final_not_delivered_error_includes_artifact_payload(tmp_path, caplog):
    secret_path = tmp_path / "secret-client-path.pptx"
    message = FakeMessage()

    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError) as exc_info:
        await handle_direct_result(
            _config(),
            FakeUpdate(message),
            {
                "direct_result": {
                    "kind": "final",
                    "format": "mixed",
                    "text": "summary",
                    "artifacts": [
                        {"kind": "file", "format": "unknown", "value": str(secret_path)},
                    ],
                }
            },
        )

    error_text = str(exc_info.value)
    assert "final artifact was not delivered" in error_text
    assert "artifact_shape" in error_text
    assert "redacted" not in error_text
    assert "secret-client-path" in error_text
    assert "secret-client-path" in caplog.text
    message.reply_text.assert_not_called()
    message.reply_document.assert_not_called()


@pytest.mark.asyncio
async def test_handle_direct_result_photo_path_failure_logs_values(tmp_path, monkeypatch, caplog):
    import bot.utils as utils

    secret_path = tmp_path / "secret-image-path.png"
    message = FakeMessage()

    def fail_image_size(_path):
        raise OSError("secret image path leaked by PIL")

    def fake_resize(_path):
        return io.BytesIO(b"png"), "PNG"

    monkeypatch.setattr(utils, "get_image_size", fail_image_size)
    monkeypatch.setattr(utils, "resize_image_if_needed", fake_resize)

    caplog.set_level(logging.INFO)
    await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "photo",
                "format": "path",
                "value": str(secret_path),
            }
        },
    )

    message.reply_photo.assert_awaited_once()
    assert "Error handling photo direct result" in caplog.text
    assert "value_shape" in caplog.text
    assert "OSError: secret image path leaked by PIL" in caplog.text
    assert "secret-image-path" in caplog.text


@pytest.mark.asyncio
async def test_handle_direct_result_file_path_read_failure_logs_value(tmp_path, caplog):
    secret_path = tmp_path / "secret-report-path.pdf"
    message = FakeMessage()

    caplog.set_level(logging.INFO)
    with pytest.raises(FileNotFoundError):
        await handle_direct_result(
            _config(),
            FakeUpdate(message),
            {
                "direct_result": {
                    "kind": "file",
                    "format": "path",
                    "value": str(secret_path),
                }
            },
        )

    assert "Handling direct result" in caplog.text
    assert "value_shape" in caplog.text
    assert "secret-report-path" in caplog.text
    message.reply_document.assert_not_called()


@pytest.mark.asyncio
async def test_handle_direct_result_rejects_photo_path_outside_allowed_locations(
    tmp_path, monkeypatch, tmp_path_factory
):
    fake_tempdir = tmp_path / "faketemp"
    fake_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tempdir))

    outside_dir = tmp_path_factory.mktemp("outside")
    artifact_path = outside_dir / "secret.png"
    artifact_path.write_bytes(b"png")

    message = FakeMessage()

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "photo",
                "format": "path",
                "value": str(artifact_path),
            }
        },
    )

    message.reply_text.assert_awaited_once()
    assert "Artifact path is unavailable" in message.reply_text.await_args.kwargs["text"]
    message.reply_photo.assert_not_called()
    message.reply_document.assert_not_called()
    assert sent_messages == [message.reply_text.return_value]


@pytest.mark.asyncio
async def test_handle_direct_result_rejects_file_path_without_raising(
    tmp_path, monkeypatch, tmp_path_factory
):
    fake_tempdir = tmp_path / "faketemp"
    fake_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tempdir))

    outside_dir = tmp_path_factory.mktemp("outside")
    artifact_path = outside_dir / "secret-report.pdf"
    artifact_path.write_bytes(b"pdf")

    message = FakeMessage()

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": str(artifact_path),
            }
        },
    )

    message.reply_text.assert_awaited_once()
    assert "Artifact path is unavailable" in message.reply_text.await_args.kwargs["text"]
    message.reply_document.assert_not_called()
    assert sent_messages == [message.reply_text.return_value]


def test_cleanup_intermediate_files_skips_protected_path(tmp_path, monkeypatch):
    db_path = tmp_path / "user_data.db"
    db_path.write_bytes(b"sqlite")
    monkeypatch.setenv("DB_PATH", str(db_path))

    cleanup_intermediate_files({"direct_result": {"format": "path", "value": str(db_path)}})

    assert db_path.exists()


@pytest.mark.asyncio
async def test_handle_direct_result_text_reply_failure_logs_values(caplog):
    message = FakeMessage()
    message.reply_text.side_effect = [
        RuntimeError("secret direct result chunk"),
        SimpleNamespace(message_id=200),
    ]

    caplog.set_level(logging.INFO)
    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "text",
                "format": "text",
                "value": "secret direct result chunk",
            }
        },
    )

    assert [message.message_id for message in sent_messages] == [200]
    assert message.reply_text.await_count == 2
    assert "Unexpected error in handle_direct_result" in caplog.text
    assert "RuntimeError: secret direct result chunk" in caplog.text
    assert "chunk_shape" in caplog.text
    assert "secret direct result chunk" in caplog.text


@pytest.mark.asyncio
async def test_handle_direct_result_file_path_passes_caption(tmp_path):
    artifact = tmp_path / "report.pptx"
    artifact.write_bytes(b"data")
    message = FakeMessage()

    await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "file",
                "format": "path",
                "value": str(artifact),
                "caption": "Sales overview",
            }
        },
    )

    message.reply_document.assert_awaited_once()
    assert not artifact.exists()
    assert message.reply_document.await_args.kwargs["caption"] == "Sales overview"


@pytest.mark.asyncio
async def test_handle_direct_result_gif_path_uses_reply_animation(tmp_path):
    gif_path = tmp_path / "anim.gif"
    gif_path.write_bytes(b"GIF89a")
    message = FakeMessage()

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "gif",
                "format": "path",
                "value": str(gif_path),
            }
        },
    )

    message.reply_animation.assert_awaited_once()
    message.reply_document.assert_not_called()
    assert sent_messages == [message.reply_animation.return_value]


@pytest.mark.asyncio
async def test_handle_direct_result_gif_url_uses_reply_animation():
    message = FakeMessage()

    await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "gif",
                "format": "url",
                "value": "https://example.com/anim.gif",
            }
        },
    )

    message.reply_animation.assert_awaited_once()
    message.reply_document.assert_not_called()


def test_is_direct_result_requires_dict_payload_with_kind():
    assert is_direct_result({"direct_result": {"kind": "text", "value": "hi"}}) is True
    assert is_direct_result({"direct_result": True}) is False
    assert is_direct_result({"direct_result": {"value": "no kind"}}) is False
    assert is_direct_result({"other": "x"}) is False
    assert is_direct_result("not json at all") is False
    assert is_direct_result('{"direct_result": {"kind": "text", "value": "hi"}}') is True


def test_direct_result_inline_fallback_preserves_text_and_artifact_names(tmp_path):
    artifact = tmp_path / "report.pdf"
    artifact.write_bytes(b"pdf")

    text = direct_result_inline_fallback_text(
        {
            "direct_result": {
                "kind": "final",
                "text": "summary",
                "artifacts": [{"kind": "file", "format": "path", "value": str(artifact)}],
            }
        },
        "unavailable",
    )

    assert "summary" in text
    assert "report.pdf" in text
    assert "inline mode cannot attach files" in text


def test_markdown_tables_are_sent_as_html_file_when_large():
    table = "| A | B |\n| --- | --- |\n" + "\n".join("| x | y |" for _ in range(300))
    assert should_send_text_as_file(table)


@pytest.mark.asyncio
async def test_handle_direct_result_skips_payload_without_kind():
    message = FakeMessage()
    sent = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {"direct_result": {"value": "missing kind"}},
    )
    message.reply_text.assert_not_called()
    assert sent == []


@pytest.mark.asyncio
async def test_handle_direct_result_final_long_text_goes_as_html_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    message = FakeMessage()

    sent_messages = await handle_direct_result(
        _config(),
        FakeUpdate(message),
        {
            "direct_result": {
                "kind": "final",
                "format": "mixed",
                "text": "x" * 4097,
                "artifacts": [],
            }
        },
    )

    message.reply_text.assert_not_called()
    message.reply_document.assert_awaited_once()
    assert message.reply_document.await_args.kwargs["filename"].endswith(".html")
    assert sent_messages == [message.reply_document.return_value]
