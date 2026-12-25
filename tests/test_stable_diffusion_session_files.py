from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot import telegram_bot
from bot.database import Database
from bot.messengers import TextEntity
from bot.media_service import MediaService
from bot.openai_helper import OpenAIHelper
from bot.plugins.stable_diffusion import StableDiffusionPlugin
from bot.session_files import session_file_path
from bot.telegram_bot import ChatGPTTelegramBot
from bot.telegram import media_controller
from bot.utils import cleanup_intermediate_files, compute_scope_key


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    Database._reset_singleton()
    db_path = tmp_path / "stage3.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("PLUGIN_STORAGE_ROOT", str(tmp_path))
    db = Database()
    try:
        yield db, tmp_path
    finally:
        Database._reset_singleton()


def _make_helper(db, tmp_path):
    return SimpleNamespace(
        db=db,
        config={
            "image_model": "llmgateway/ai-klein-generation",
            "image_size": "1024x1024",
            "plugin_storage_root": str(tmp_path),
            "vision_model": "llmgateway/vision",
            "vision_detail": "auto",
            "vision_max_tokens": 512,
        },
        raw_generate_image=AsyncMock(),
        edit_image_bytes=AsyncMock(),
        inspect_image_bytes=AsyncMock(),
        download_file_as_bytes=AsyncMock(),
        gateway_client=SimpleNamespace(image_edit=AsyncMock()),
    )


@pytest.mark.asyncio
async def test_stable_diffusion_generates_registers_and_caches_session_file(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    src_file = tmp_path / "raw_gen.png"
    src_file.write_bytes(b"\x89PNG\r\n\x1a\ngenerated-bytes")

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)
    plugin._generate_image = AsyncMock(return_value=(str(src_file), "path"))

    res = await plugin.execute(
        "stable_diffusion",
        helper,
        prompt="a futuristic glass greenhouse at sunrise",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    dr = res["direct_result"]
    assert dr["kind"] == "photo"
    assert dr["format"] == "path"
    assert dr["caption"] == "F1"
    assert dr["preserve_after_delivery"] is True
    assert dr["session_file_short_id"] == "F1"
    assert dr["history_result"] == {
        "status": "generated",
        "file_id": "F1",
        "prompt": "a futuristic glass greenhouse at sunrise",
    }
    assert Path(dr["value"]).is_file()
    assert Path(dr["value"]).read_bytes() == b"\x89PNG\r\n\x1a\ngenerated-bytes"
    assert not src_file.exists()

    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row is not None
    assert row["origin"] == "generated"
    assert row["kind"] == "image"
    assert row["local_path"] == dr["value"]
    assert row["size_bytes"] == len(b"\x89PNG\r\n\x1a\ngenerated-bytes")
    assert row["summary"] == "a futuristic glass greenhouse at sunrise"

    # cleanup_intermediate_files must never delete session_files paths even without preserve_after_delivery
    cleanup_intermediate_files({"direct_result": {"kind": "photo", "format": "path", "value": dr["value"]}})
    assert Path(dr["value"]).is_file()


@pytest.mark.asyncio
async def test_edit_image_by_short_id_uses_local_cache(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    cached_f1 = session_file_path(session_id, "F1", "photo.png", storage_root=storage_root)
    cached_f1.write_bytes(b"original-image-bytes")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="user_upload",
        telegram_file_id="tg-f1",
        local_path=str(cached_f1),
        file_name="photo.png",
        mime_type="image/png",
        size_bytes=len(b"original-image-bytes"),
    )

    edited_raw = tmp_path / "edited_out.png"
    edited_raw.write_bytes(b"edited-image-bytes")

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)
    helper.edit_image_bytes = AsyncMock(return_value=(str(edited_raw), "path"))

    res = await plugin.execute(
        "edit_image",
        helper,
        prompt="make the sky darker",
        file_id="f1",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    helper.download_file_as_bytes.assert_not_awaited()
    helper.edit_image_bytes.assert_awaited_once_with(
        "make the sky darker", b"original-image-bytes", mime_type="image/png"
    )

    dr = res["direct_result"]
    assert dr["caption"] == "F2 (из F1)"
    assert dr["session_file_short_id"] == "F2"
    assert dr["preserve_after_delivery"] is True
    assert dr["history_result"] == {
        "status": "edited",
        "file_id": "F2",
        "parent_file_id": "F1",
        "prompt": "make the sky darker",
    }

    row_f2 = await db.get_session_file_by_short_id_async(session_id, "F2")
    assert row_f2 is not None
    assert row_f2["origin"] == "edited"
    assert row_f2["parent_short_id"] == "F1"
    assert Path(row_f2["local_path"]).read_bytes() == b"edited-image-bytes"


@pytest.mark.asyncio
async def test_edit_image_by_short_id_redownloads_when_cache_missing(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="user_upload",
        telegram_file_id="tg-file-1",
        local_path=str(tmp_path / "does-not-exist.png"),
        file_name="upload.png",
        mime_type="image/png",
    )

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)
    helper.download_file_as_bytes = AsyncMock(return_value=b"redownloaded-bytes")
    helper.edit_image_bytes = AsyncMock(return_value=("https://cdn.example/edited.png", "url"))

    res = await plugin.execute(
        "edit_image",
        helper,
        prompt="add snow",
        file_id="F1",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    helper.download_file_as_bytes.assert_awaited_once_with("tg-file-1")
    helper.edit_image_bytes.assert_awaited_once_with(
        "add snow", b"redownloaded-bytes", mime_type="image/png"
    )

    # Verify F1 was re-cached on disk and updated in DB
    row_f1 = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row_f1["local_path"] is not None
    assert Path(row_f1["local_path"]).read_bytes() == b"redownloaded-bytes"

    dr = res["direct_result"]
    assert dr["format"] == "url"
    assert dr["value"] == "https://cdn.example/edited.png"
    assert dr["caption"] == "F2 (из F1)"
    assert dr["session_file_short_id"] == "F2"


@pytest.mark.asyncio
async def test_edit_image_by_image_url_backward_compatible(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)
    helper.gateway_client.image_edit = AsyncMock(
        return_value={"data": [{"url": "https://cdn.example/from-url.png"}]}
    )

    res = await plugin.execute(
        "edit_image",
        helper,
        prompt="watercolor style",
        image_url="https://example.com/in.png",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    dr = res["direct_result"]
    assert dr["caption"] == "F1"
    assert dr["session_file_short_id"] == "F1"
    assert dr["history_result"]["parent_file_id"] is None
    helper.edit_image_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_edit_image_unknown_short_id_returns_error(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)

    res = await plugin.execute(
        "edit_image",
        helper,
        prompt="make it brighter",
        file_id="F99",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    assert "direct_result" not in res
    assert "F99" in res["error"]
    assert "not found" in res["error"].lower()
    helper.edit_image_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_inspect_image_uses_stateless_inspect_image_bytes(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    cached_f1 = session_file_path(session_id, "F1", "diagram.jpg", storage_root=storage_root)
    cached_f1.write_bytes(b"\xff\xd8\xffdiagram-jpg")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="user_upload",
        local_path=str(cached_f1),
        file_name="diagram.jpg",
        mime_type="image/jpeg",
    )

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)
    helper.inspect_image_bytes = AsyncMock(return_value="A flowchart with three blue boxes.")

    res = await plugin.execute(
        "inspect_image",
        helper,
        file_id="F1",
        question="What is shown in this diagram?",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )

    assert "direct_result" not in res
    assert res == {"result": "A flowchart with three blue boxes.", "file_id": "F1"}
    helper.inspect_image_bytes.assert_awaited_once_with(
        b"\xff\xd8\xffdiagram-jpg",
        "What is shown in this diagram?",
        mime_type="image/jpeg",
    )


@pytest.mark.asyncio
async def test_openai_helper_inspect_image_bytes_is_stateless():
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "vision_model": "llmgateway/vision-test",
        "vision_detail": "high",
        "vision_max_tokens": 777,
    }
    captured = {}

    async def fake_chat_completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Two red apples."))]
        )

    helper.chat_completion = fake_chat_completion

    answer = await helper.inspect_image_bytes(
        b"raw-png-data",
        "Count the apples",
        mime_type="image/png",
    )

    assert answer == "Two red apples."
    assert captured["model"] == "llmgateway/vision-test"
    assert captured["max_tokens"] == 777
    assert captured["temperature"] == 0.2
    assert "tools" not in captured
    content = captured["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Count the apples"}
    expected_b64 = base64.b64encode(b"raw-png-data").decode("ascii")
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{expected_b64}", "detail": "high"},
    }
    # Must not allocate chat state or mutate conversations
    assert "_chat_states" not in helper.__dict__


@pytest.mark.asyncio
async def test_media_service_edit_image_bytes_and_edit_telegram_image():
    gateway = SimpleNamespace(
        image_edit_file=AsyncMock(return_value={"data": [{"url": "https://cdn.example/out.png"}]})
    )
    service = MediaService(
        get_provider=lambda: None,
        get_gateway_client=lambda: gateway,
        get_config=lambda: {"image_model": "llmgateway/img", "bot_language": "en"},
        get_bot=lambda: None,
    )

    val, fmt = await service.edit_image_bytes("add hat", b"img-bytes")
    assert (val, fmt) == ("https://cdn.example/out.png", "url")
    gateway.image_edit_file.assert_awaited_once_with("add hat", b"img-bytes", model="llmgateway/img")

    gateway.image_edit_file.reset_mock()
    download_fn = AsyncMock(return_value=b"tg-bytes")
    val2, fmt2 = await service.edit_telegram_image("add scarf", "tg-123", download_file_fn=download_fn)
    assert (val2, fmt2) == ("https://cdn.example/out.png", "url")
    download_fn.assert_awaited_once_with("tg-123")
    gateway.image_edit_file.assert_awaited_once_with("add scarf", b"tg-bytes", model="llmgateway/img")


@pytest.mark.asyncio
async def test_handle_direct_result_backfills_session_file_telegram_ids(isolated_db, monkeypatch):
    db, _storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="generated",
        file_name="generated.png",
        mime_type="image/png",
    )

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {"bot_language": "en"}
    bot.db = db
    bot.openai = SimpleNamespace(plugin_manager=SimpleNamespace(dispatch_observe=AsyncMock()))
    bot._run_post_delivery_cleanup = AsyncMock()

    sent_msg = SimpleNamespace(
        message_id=555,
        photo=[SimpleNamespace(file_id="tg-small"), SimpleNamespace(file_id="tg-large")],
        document=None,
        caption="F1",
    )
    monkeypatch.setattr(telegram_bot, "handle_direct_result", AsyncMock(return_value=[sent_msg]))

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=100),
        effective_user=SimpleNamespace(id=42),
        effective_message=SimpleNamespace(reply_text=AsyncMock()),
    )
    response = {
        "direct_result": {
            "kind": "photo",
            "format": "url",
            "value": "https://cdn.example/gen.png",
            "session_file_short_id": "F1",
        }
    }

    await bot._handle_direct_result(update, response, session_id=session_id)

    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row["telegram_file_id"] == "tg-large"
    assert row["telegram_message_id"] == 555

    saved_images = await db.get_user_images_async(42, 100, limit=5)
    assert saved_images and saved_images[0]["file_id"] == "tg-large"


@pytest.mark.asyncio
async def test_image_command_registers_session_file_and_records_history(isolated_db, tmp_path, monkeypatch):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    async def immediate_wrap(update, context, coroutine, chat_action="", is_inline=False):
        return await coroutine()

    monkeypatch.setattr(media_controller, "wrap_with_indicator", immediate_wrap)
    monkeypatch.setattr(media_controller, "record_image_request_async", AsyncMock())

    gen_file = tmp_path / "cmd_gen.png"
    gen_file.write_bytes(b"\x89PNG\r\n\x1a\ncmd-image")

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {
        "enable_image_generation": True,
        "image_receive_mode": "photo",
        "bot_language": "en",
        "enable_quoting": False,
        "max_sessions": 5,
        "plugin_storage_root": str(storage_root),
    }
    bot.db = db
    bot.usage = {}
    bot.check_allowed_and_within_budget = AsyncMock(return_value=True)

    helper = object.__new__(OpenAIHelper)
    helper.db = db
    helper.config = {"max_history_size": 20, "max_conversation_age_minutes": 180, "assistant_prompt": "sys"}
    helper.generate_image = AsyncMock(return_value=(str(gen_file), "1024x1024"))
    bot.openai = helper

    sent_msg = SimpleNamespace(
        message_id=777,
        photo=[SimpleNamespace(file_id="tg-cmd-photo")],
        document=None,
    )
    message = SimpleNamespace(
        text="/image a cozy cabin in winter",
        from_user=SimpleNamespace(id=42, name="alice"),
        chat_id=42,
        message_id=10,
        message_thread_id=None,
        parse_entities=lambda types=None: {TextEntity("bot_command", 0, 6): "/image"},
        reply_photo=AsyncMock(return_value=sent_msg),
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        message=message,
        effective_message=message,
        effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=message.from_user,
    )

    await bot.image(update, SimpleNamespace())

    message.reply_photo.assert_awaited_once()
    assert message.reply_photo.call_args.kwargs["caption"] == "F1"

    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row is not None
    assert row["origin"] == "generated"
    assert row["telegram_file_id"] == "tg-cmd-photo"
    assert row["telegram_message_id"] == 777
    assert row["summary"] == "a cozy cabin in winter"
    assert Path(row["local_path"]).read_bytes() == b"\x89PNG\r\n\x1a\ncmd-image"

    ctx, *_ = await db.get_conversation_context_async(42, session_id)
    msgs = ctx["messages"]
    assert any(m["role"] == "user" and "a cozy cabin in winter" in m["content"] for m in msgs)
    assert any(m["role"] == "assistant" and "F1" in m["content"] for m in msgs)


@pytest.mark.asyncio
async def test_non_image_short_id_rejected_by_edit_and_inspect(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    doc_path = session_file_path(session_id, "F1", "report.pdf", storage_root=storage_root)
    doc_path.write_bytes(b"%PDF-1.4 fake")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        local_path=str(doc_path),
        file_name="report.pdf",
        mime_type="application/pdf",
    )

    plugin = StableDiffusionPlugin()
    helper = _make_helper(db, storage_root)

    edit_res = await plugin.execute(
        "edit_image",
        helper,
        prompt="make it brighter",
        file_id="F1",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert "direct_result" not in edit_res
    assert "not an image" in edit_res["error"].lower()
    assert "document" in edit_res["error"].lower()
    helper.edit_image_bytes.assert_not_awaited()

    inspect_res = await plugin.execute(
        "inspect_image",
        helper,
        file_id="F1",
        question="what is shown?",
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert "not an image" in inspect_res["error"].lower()
    assert "document" in inspect_res["error"].lower()
    helper.inspect_image_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_inspect_image_bytes_falls_back_to_model_and_handles_list_content():
    helper = object.__new__(OpenAIHelper)
    helper.config = {"model": "llmgateway/default-model"}
    captured = {}

    async def fake_chat_completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=[
                            {"type": "text", "text": "Line 1"},
                            SimpleNamespace(type="text", text="Line 2"),
                        ]
                    )
                )
            ]
        )

    helper.chat_completion = fake_chat_completion

    answer = await helper.inspect_image_bytes(b"img", "Describe")
    assert captured["model"] == "llmgateway/default-model"
    assert answer == "Line 1\nLine 2"


@pytest.mark.asyncio
async def test_record_generated_image_turn_without_db_initializes_history():
    helper = object.__new__(OpenAIHelper)
    helper.db = None
    helper.config = {"max_conversation_age_minutes": 180}

    await helper.record_generated_image_turn(42, "sunset", "F1", session_id="s1")

    history = helper.history_snapshot(42)
    assert history is not None
    assert history[-2] == {"role": "user", "content": "/image sunset"}
    assert "F1" in history[-1]["content"]

@pytest.mark.asyncio
async def test_generation_usage_recorded_once_and_only_on_success(isolated_db, tmp_path):
    db, storage_root = isolated_db
    helper = _make_helper(db, storage_root)
    helper.record_media_usage = AsyncMock()
    plugin = StableDiffusionPlugin()
    plugin._generate_image = AsyncMock(return_value=("https://example.com/image.png", "url"))
    result = await plugin.execute("stable_diffusion", helper, prompt="cat", chat_id=100, user_id=42)
    assert "direct_result" in result
    helper.record_media_usage.assert_awaited_once_with(42, 1, kind="image", model="1024x1024")
    helper.record_media_usage.reset_mock()
    plugin._generate_image.side_effect = RuntimeError("failed")
    assert "error" in await plugin.execute("stable_diffusion", helper, prompt="cat", chat_id=100, user_id=42)
    helper.record_media_usage.assert_not_awaited()


async def _inspect(helper, session_id, file_id):
    return await StableDiffusionPlugin().execute(
        "inspect_image", helper, file_id=file_id, question="what is shown?",
        chat_id=100, user_id=42, session_id=session_id,
    )


@pytest.mark.asyncio
async def test_inspect_image_sent_as_document(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    path = session_file_path(session_id, "F1", "scheme.png", storage_root=storage_root)
    path.write_bytes(b"\x89PNG\r\n\x1a\nscheme")
    await db.register_session_file_async(
        session_id=session_id, chat_id=100, user_id=42, kind="document", origin="tool_output",
        local_path=str(path), file_name="scheme.png", mime_type="image/png",
    )
    helper = _make_helper(db, storage_root)
    helper.inspect_image_bytes.return_value = "схема"

    assert await _inspect(helper, session_id, "F1") == {"result": "схема", "file_id": "F1"}


@pytest.mark.asyncio
async def test_inspect_image_by_local_path(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    image = storage_root / "slide.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nslide")
    text = storage_root / "notes.png"
    text.write_text("не картинка")
    helper = _make_helper(db, storage_root)
    helper.inspect_image_bytes.return_value = "слайд"

    assert (await _inspect(helper, session_id, str(image)))["result"] == "слайд"
    assert "is not a PNG" in (await _inspect(helper, session_id, str(text)))["error"]
    assert "does not exist" in (await _inspect(helper, session_id, str(storage_root / "no.png")))["error"]
    # База данных лежит в той же папке, но читать её нельзя
    assert "not allowed" in (await _inspect(helper, session_id, str(storage_root / "stage3.db")))["error"]
    assert helper.inspect_image_bytes.await_count == 1
    helper.download_file_as_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_image_number_lists_available_images(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    await db.register_session_file_async(
        session_id=session_id, chat_id=100, user_id=42, kind="image", origin="user_upload", file_name="cat.png",
    )

    result = await _inspect(_make_helper(db, storage_root), session_id, "F9")

    assert "F9 not found" in result["error"]
    assert "F1 (cat.png)" in result["error"]


@pytest.mark.asyncio
async def test_generated_image_url_is_saved_for_later_steps(isolated_db, monkeypatch):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    plugin = StableDiffusionPlugin()
    plugin._generate_image = AsyncMock(return_value=("https://gateway.test/files/1.png", "url"))
    helper = _make_helper(db, storage_root)
    helper.gateway_client.base_url = "https://gateway.test/v1"
    data = b"\x89PNG\r\n\x1a\nremote"
    safe_get = AsyncMock(return_value=SimpleNamespace(content=data, raise_for_status=lambda: None))
    monkeypatch.setattr("bot.plugins.stable_diffusion.net_safety.safe_get", safe_get)

    result = await plugin.execute(
        "stable_diffusion", helper, prompt="a cat", chat_id=100, user_id=42, session_id=session_id,
    )

    assert result["direct_result"]["format"] == "path"
    assert Path(result["direct_result"]["value"]).read_bytes() == data
    assert safe_get.await_args.kwargs["allow_private"] is True
    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert Path(row["local_path"]).read_bytes() == data


_PNG = b"\x89PNG\r\n\x1a\npicture"


@pytest.fixture
def workdir(isolated_db, tmp_path, monkeypatch):
    """Рабочий каталог бота вне «/tmp»: tmp_path сам лежит во временной папке."""
    db, _ = isolated_db
    cwd, tmp = tmp_path / "work", tmp_path / "tmp"
    cwd.mkdir()
    tmp.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    helper = _make_helper(db, cwd / "data")
    helper.inspect_image_bytes.return_value = "ok"
    return helper, db, db.create_session(user_id=42), cwd, tmp


def _put(path: Path, data: bytes = _PNG) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


async def _register(db, session_id, **fields):
    fields = {"kind": "image", "origin": "user_upload", "file_name": "cat.png", **fields}
    await db.register_session_file_async(session_id=session_id, chat_id=100, user_id=42, **fields)


@pytest.mark.asyncio
async def test_image_path_in_workdir_and_tmp_is_read(workdir):
    helper, _db, session_id, cwd, tmp = workdir
    paths = [
        _put(cwd / "chart.png"),
        _put(cwd / "out" / "plot.png"),
        _put(tmp / "shot.png"),
    ]

    for path in [*paths, "out/plot.png"]:
        assert (await _inspect(helper, session_id, str(path))).get("result") == "ok", path


@pytest.mark.asyncio
async def test_workdir_access_does_not_open_protected_files(workdir, monkeypatch, tmp_path):
    helper, _db, session_id, cwd, tmp = workdir
    scope = compute_scope_key(100, 42)
    monkeypatch.setenv("DB_PATH", str(cwd / "bot" / "user_data.db"))
    # Внутри картинки: отказывают именно границы, а не проверка содержимого
    protected = [
        _put(cwd / ".env"),
        _put(cwd / "bot" / "user_data.db"),
        _put(cwd / "bot" / "user_data.db-wal"),
        _put(cwd / "usage_logs" / "42.png"),
        _put(session_file_path("other-session", "F1", "a.png", storage_root=cwd / "data")),
        _put(cwd / "data" / "artifacts" / "other" / "a.png"),
        _put(cwd / "data" / "skill_workdir" / "skill" / "other" / "a.png"),
        _put(tmp_path / "outside" / "a.png"),
    ]
    (tmp / "session.png").symlink_to(protected[4])
    (tmp / "etc.png").symlink_to("/etc/passwd")
    protected += [tmp / "session.png", tmp / "etc.png", f"{cwd}/../outside/a.png"]

    for path in protected:
        result = await _inspect(helper, session_id, str(path))
        assert "is not allowed" in result.get("error", ""), path

    # Секреты и базы под другими именами отсекает проверка содержимого
    for name in [".env.bak", ".env.local", "sub/.env", "log/bot.log", "backup/user_data.db.bak"]:
        data = b"SQLite format 3\x00" if ".db" in name else b"OPENAI_API_KEY=secret"
        result = await _inspect(helper, session_id, str(_put(cwd / name, data)))
        assert "is not a PNG" in result.get("error", ""), name
    helper.inspect_image_bytes.assert_not_awaited()

    own = _put(cwd / "data" / "artifacts" / scope.replace(":", "_") / "a.png")
    assert (await _inspect(helper, session_id, str(own))).get("result") == "ok"


@pytest.mark.asyncio
async def test_every_refusal_lists_available_images(workdir, tmp_path):
    helper, db, session_id, cwd, _tmp = workdir
    await _register(db, session_id)
    await _register(db, session_id, kind="document", file_name="report.pdf", mime_type="application/pdf")
    await _register(db, session_id, file_name="lost.png")
    _put(cwd / "text.png", b"text")
    with (cwd / "huge.png").open("wb") as fh:
        fh.truncate(21 * 1024 * 1024)

    cases = {
        "F9": "not found",
        "F2": "not an image",
        "F3": "not available",
        "F5_x.png": "does not exist",
        "text.png": "is not a PNG",
        "huge.png": "larger than",
        str(tmp_path / "outside.png"): "is not allowed",
    }
    for file_id, reason in cases.items():
        error = (await _inspect(helper, session_id, file_id)).get("error", "")
        assert reason in error and "F1 (cat.png)" in error, (file_id, error)


@pytest.mark.asyncio
async def test_png_document_with_octet_stream_mime(workdir):
    helper, db, session_id, cwd, _tmp = workdir
    fields = {"kind": "document", "mime_type": "application/octet-stream"}
    await _register(db, session_id, local_path=str(_put(cwd / "a.png")), **fields)
    await _register(db, session_id, local_path=str(_put(cwd / "b.png", b"text")), **fields)

    assert (await _inspect(helper, session_id, "F1")).get("result") == "ok"
    assert helper.inspect_image_bytes.await_args.kwargs["mime_type"] == "image/png"
    assert "is not a PNG" in (await _inspect(helper, session_id, "F2"))["error"]


@pytest.mark.asyncio
async def test_inspect_image_failures_name_the_reason(workdir):
    helper, db, session_id, cwd, _tmp = workdir
    await _register(db, session_id, telegram_file_id="tg-1")
    helper.download_file_as_bytes.side_effect = RuntimeError("file is too big")

    error = (await _inspect(helper, session_id, "F1"))["error"]
    assert "file is too big" in error and "F1 (cat.png)" in error

    helper.inspect_image_bytes.side_effect = RuntimeError("vision failed")
    error = (await _inspect(helper, session_id, str(_put(cwd / "a.png"))))["error"]
    assert error == "Error: could not inspect image (RuntimeError: vision failed)"


_TOKEN = "123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawQ"


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [
    FileNotFoundError(2, "No such file or directory", f"/var/lib/telegram-bot-api/{_TOKEN}/photos/1.jpg"),
    RuntimeError(f"httpx.HTTPStatusError: https://api.telegram.org/file/bot{_TOKEN}/photos/1.jpg"),
    RuntimeError(f"url 'http://localhost/file/bot{_TOKEN.replace(':', '%3A')}/1.jpg'"),
])
async def test_download_errors_do_not_leak_bot_token(workdir, caplog, exc):
    helper, db, session_id, _cwd, _tmp = workdir
    await _register(db, session_id, telegram_file_id="tg-1")
    helper.download_file_as_bytes.side_effect = exc

    for file_id in ["F1", "raw-file-id"]:
        error = (await _inspect(helper, session_id, file_id))["error"]
        assert "could not be downloaded" in error and type(exc).__name__ in error
        assert _TOKEN.split(":")[1] not in error
    assert _TOKEN.split(":")[1] not in caplog.text


@pytest.mark.asyncio
async def test_images_are_listed_behind_many_documents(workdir):
    helper, db, session_id, _cwd, _tmp = workdir
    for number in range(17):
        await _register(db, session_id, file_name=f"cat{number}.png")
    for number in range(20):
        await _register(db, session_id, kind="document", file_name=f"{number}.pdf")

    error = (await _inspect(helper, session_id, "F99"))["error"]

    # Последние 15 картинок: F3…F17
    assert "F3 (cat2.png)" in error and "F17 (cat16.png)" in error
    assert "F2 (cat1.png)" not in error and ".pdf" not in error


@pytest.mark.asyncio
async def test_unreadable_image_and_null_byte_are_refused(workdir, monkeypatch):
    helper, db, session_id, cwd, _tmp = workdir
    path = _put(cwd / "a.png")
    await _register(db, session_id, local_path=str(path))

    error = (await _inspect(helper, session_id, "a\0.png"))["error"]
    assert "null byte" in error and "F1 (cat.png)" in error

    def denied(_path):
        raise PermissionError(13, "Permission denied", "/secret/real/path")

    monkeypatch.setattr("bot.plugins.stable_diffusion._read_bytes", denied)
    for file_id in ["F1", str(path)]:
        error = (await _inspect(helper, session_id, file_id))["error"]
        assert "could not be read (PermissionError)" in error and "F1 (cat.png)" in error, error
        assert "/secret" not in error
