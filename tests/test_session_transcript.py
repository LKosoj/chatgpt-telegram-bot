from unittest.mock import AsyncMock

import pytest

from bot.session_transcript import render_session_transcript, transcript_download_name
from bot.telegram_bot import ChatGPTTelegramBot
from tests.test_group_session_flow import _group_update, _make_bot, _make_context


def _render(messages, files=None, **overrides):
    params = dict(
        session_name="Notes",
        created_at="2026-01-01 10:00:00",
        messages=messages,
        files=files or [],
        user_label="User",
        assistant_label="Agent",
        files_label="Files",
        attachment_label="[Attachment]",
        created_label="Created: {created_at}",
    )
    params.update(overrides)
    return render_session_transcript(**params)


def test_transcript_keeps_dialogue_and_file_links_without_tool_output():
    long_answer = "answer " + "x" * 400
    text = _render([
        {"role": "system", "content": "secret system"},
        {"role": "tool", "content": "secret tool dump"},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "search"}}]},
        {"role": "user", "content": "Function search returned: secret tool dump"},
        {"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "https://cdn.example/a.png"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRETBASE64"}},
        ]},
        {"role": "assistant", "content": long_answer},
    ], files=[
        {"short_id": "F1", "file_name": "my notes.pdf", "local_path": "/tmp/my notes.pdf"},
        {"short_id": "F2", "file_name": "photo.jpg"},
    ])

    assert text.startswith("# Notes\n\nCreated: 2026-01-01 10:00:00\n")
    assert "## User\n\nhello\n[Attachment](https://cdn.example/a.png)\n[Attachment]" in text
    assert long_answer in text
    assert "[F1 — my notes.pdf](</tmp/my notes.pdf>)" in text
    assert "- F2 — photo.jpg" in text
    assert "secret" not in text.lower()
    assert "SECRETBASE64" not in text
    assert "search" not in text


def test_transcript_is_empty_without_dialogue_or_files():
    assert _render([{"role": "system", "content": "hidden"}, {"role": "tool", "content": "hidden"}]) is None


def test_transcript_download_name_uses_session_title():
    assert transcript_download_name("My notes") == "My notes.md"
    assert transcript_download_name("already.md") == "already.md"
    assert transcript_download_name(None) == "session.md"


@pytest.mark.asyncio
async def test_markdown_download_is_only_inside_session_preview():
    sessions = [{"session_id": "s1", "session_name": "One", "is_active": True, "message_count": 1}]
    bot = _make_bot(active_sessions=sessions)
    bot.openai.get_current_model_async = AsyncMock(return_value="model")
    bot.reset = ChatGPTTelegramBot.reset.__get__(bot)
    menu = _group_update("session:back")
    await bot.handle_session_callback(menu, _make_context())
    menu_buttons = [button for row in menu.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard for button in row]
    assert not any(button.callback_data == "session:export_md:s1" for button in menu_buttons)

    bot.db.get_session_details.return_value = {"session_name": "One", "created_at": "today", "version": 0}
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer"},
    ]}, "HTML", 0.1, 80, "s1")
    preview = _group_update("session:preview:s1")
    await bot.handle_session_callback(preview, _make_context())
    preview_buttons = [button for row in preview.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard for button in row]
    assert any(button.callback_data == "session:export_md:s1" for button in preview_buttons)
    assert "hello" in preview.callback_query.edit_message_text.await_args.args[0]


@pytest.mark.asyncio
async def test_markdown_export_sends_dialogue_file_and_removes_temp_copy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = _make_bot()
    bot.db.get_session_details.return_value = {"session_name": "Notes", "created_at": "today", "version": 0}
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "user", "content": "full user text " + "y" * 300},
        {"role": "tool", "content": "tool output must stay out"},
        {"role": "assistant", "content": "full agent text"},
    ]}, "HTML", 0.1, 80, "session-1")
    bot.db.list_session_files_async = AsyncMock(return_value=[
        {"short_id": "F3", "file_name": "report.md", "local_path": "/data/report.md"},
    ])
    update = _group_update("session:export_md:session-1")

    await bot.handle_session_callback(update, _make_context())

    update.callback_query.edit_message_text.assert_not_awaited()
    sent = update.callback_query.message.reply_document.await_args
    body = sent.kwargs["document"].decode("utf-8")
    assert "full user text" in body and "yyy" in body
    assert "full agent text" in body
    assert "tool output must stay out" not in body
    assert "[F3 — report.md](</data/report.md>)" in body
    assert sent.kwargs["filename"] == "Notes.md"
    assert "Markdown" in sent.kwargs["caption"]
    assert list((tmp_path / "exports").glob("*.md")) == []


@pytest.mark.asyncio
async def test_markdown_export_reports_empty_session_without_a_file():
    bot = _make_bot()
    bot.db.get_session_details.return_value = {"session_name": "Empty", "created_at": "today", "version": 0}
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "system", "content": "hidden"},
    ]}, "HTML", 0.1, 80, "session-1")
    update = _group_update("session:export_md:session-1")

    await bot.handle_session_callback(update, _make_context())

    update.callback_query.message.reply_document.assert_not_awaited()
    text = update.callback_query.edit_message_text.await_args.args[0]
    assert "no messages" in text.lower()
    assert update.callback_query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data == "session:back"


@pytest.mark.asyncio
async def test_markdown_export_failure_removes_temp_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = _make_bot()
    bot.db.get_session_details.return_value = {"session_name": "Notes", "created_at": "today", "version": 0}
    bot.db.get_conversation_context.return_value = ({"messages": [
        {"role": "user", "content": "hello"},
    ]}, "HTML", 0.1, 80, "session-1")
    update = _group_update("session:export_md:session-1")
    update.callback_query.message.reply_document.side_effect = RuntimeError("failed")

    await bot.handle_session_callback(update, _make_context())

    assert "export" in update.callback_query.edit_message_text.await_args.args[0].lower()
    assert list(tmp_path.glob("exports/*.md")) == []
