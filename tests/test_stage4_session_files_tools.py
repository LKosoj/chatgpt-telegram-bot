from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot import telegram_bot
from bot.agent_delivery import send_agent_response
from bot.artifact_paths import is_deliverable
from bot.database import Database
from bot.plugins.agent_tools import AgentToolsPlugin
from bot.plugins.codeinterpreter import CodeInterpreterPlugin
from bot.plugins.stable_diffusion import StableDiffusionPlugin
from bot.request_context import RequestContext
from bot.session_files import (
    finalize_direct_result_session_files,
    prepare_direct_result_session_files,
    resolve_session_file_path,
    session_file_path,
)
from bot.telegram_bot import ChatGPTTelegramBot
from bot.utils import cleanup_intermediate_files


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    Database._reset_singleton()
    db_path = tmp_path / "stage4.db"
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("PLUGIN_STORAGE_ROOT", str(storage_root))
    db = Database()
    try:
        yield db, storage_root
    finally:
        Database._reset_singleton()


def _make_helper(db, storage_root):
    return SimpleNamespace(
        db=db,
        config={"plugin_storage_root": str(storage_root)},
        download_file_as_bytes=AsyncMock(),
        ask=AsyncMock(return_value=("PDF summary result", 42)),
    )


# ---------------------------------------------------------------------------
# prepare_direct_result_session_files & finalize_direct_result_session_files
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prepare_and_finalize_standalone_temp_file_survives_cleanup(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    temp_chart = tmp_path / "diagram_abc.png"
    temp_chart.write_bytes(b"\x89PNG\r\n\x1a\ndiagram-bytes")

    response = {
        "direct_result": {
            "kind": "photo",
            "format": "path",
            "value": str(temp_chart),
            "caption": "Architecture diagram",
        }
    }

    staged = await prepare_direct_result_session_files(
        db,
        response,
        session_id=session_id,
        chat_id=100,
        user_id=42,
        storage_root=storage_root,
    )

    assert staged == [{"short_id": "F1", "kind": "photo"}]
    dr = response["direct_result"]
    assert dr["session_file_short_id"] == "F1"
    assert dr["caption"] == "F1 — Architecture diagram"

    # Simulate cleanup_intermediate_files deleting the original temp file
    cleanup_intermediate_files(response)
    assert not temp_chart.exists()

    # The cached copy in session_files must still exist and match original bytes
    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row is not None
    assert row["origin"] == "tool_output"
    assert row["kind"] == "image"
    assert row["file_name"] == "diagram_abc.png"
    assert row["size_bytes"] == len(b"\x89PNG\r\n\x1a\ndiagram-bytes")
    assert row["local_path"] is not None
    assert Path(row["local_path"]).read_bytes() == b"\x89PNG\r\n\x1a\ndiagram-bytes"

    # Finalize backfills telegram_file_id and telegram_message_id
    sent_msg = SimpleNamespace(
        message_id=777,
        photo=[SimpleNamespace(file_id="tg-small"), SimpleNamespace(file_id="tg-full")],
        document=None,
        animation=None,
        caption="F1 — Architecture diagram",
    )
    await finalize_direct_result_session_files(db, session_id, staged, [sent_msg])

    updated = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert updated["telegram_file_id"] == "tg-full"
    assert updated["telegram_message_id"] == 777


@pytest.mark.asyncio
async def test_prepare_and_finalize_final_with_multiple_artifacts_and_no_dup(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    # Pre-register F1 (like stable_diffusion already did)
    pre_row = await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="generated",
        file_name="gen.png",
        mime_type="image/png",
    )
    assert pre_row["short_id"] == "F1"

    report_html = tmp_path / "interactive_plots_1234.html"
    report_html.write_text("<html>report</html>", encoding="utf-8")
    chart_png = tmp_path / "chart.png"
    chart_png.write_bytes(b"png-data")

    response = {
        "direct_result": {
            "kind": "final",
            "text": "Here are your results",
            "artifacts": [
                {
                    "kind": "photo",
                    "format": "url",
                    "value": "https://example.com/gen.png",
                    "session_file_short_id": "F1",
                    "caption": "F1",
                },
                {
                    "kind": "file",
                    "format": "path",
                    "value": str(report_html),
                },
                {
                    "kind": "photo",
                    "format": "path",
                    "value": str(chart_png),
                    "caption": "Sales chart",
                },
            ],
        }
    }

    staged = await prepare_direct_result_session_files(
        db,
        response,
        session_id=session_id,
        chat_id=100,
        user_id=42,
        storage_root=storage_root,
    )

    assert staged == [
        {"short_id": "F1", "kind": "photo"},
        {"short_id": "F2", "kind": "file"},
        {"short_id": "F3", "kind": "photo"},
    ]

    artifacts = response["direct_result"]["artifacts"]
    assert artifacts[0]["caption"] == "F1"
    assert artifacts[1]["session_file_short_id"] == "F2"
    assert artifacts[1]["caption"] == "F2"
    assert artifacts[2]["session_file_short_id"] == "F3"
    assert artifacts[2]["caption"] == "F3 — Sales chart"

    # Only 3 rows total (F1 was NOT duplicated)
    all_rows = await db.list_session_files_async(session_id)
    assert [r["short_id"] for r in all_rows] == ["F1", "F2", "F3"]
    assert all_rows[0]["origin"] == "generated"
    assert all_rows[1]["origin"] == "tool_output"
    assert all_rows[1]["kind"] == "document"
    assert all_rows[2]["origin"] == "tool_output"
    assert all_rows[2]["kind"] == "image"

    sent_messages = [
        SimpleNamespace(message_id=101, photo=[SimpleNamespace(file_id="tg-f1")], document=None, animation=None, caption="F1"),
        SimpleNamespace(message_id=102, photo=None, document=SimpleNamespace(file_id="tg-f2"), animation=None, caption="F2"),
        SimpleNamespace(message_id=103, photo=[SimpleNamespace(file_id="tg-f3")], document=None, animation=None, caption="F3 — Sales chart"),
        # Trailing text message (no media) should be ignored by zip
        SimpleNamespace(message_id=104, photo=None, document=None, animation=None, caption=None, text="Here are your results"),
    ]
    await finalize_direct_result_session_files(db, session_id, staged, sent_messages)

    r1 = await db.get_session_file_by_short_id_async(session_id, "F1")
    r2 = await db.get_session_file_by_short_id_async(session_id, "F2")
    r3 = await db.get_session_file_by_short_id_async(session_id, "F3")
    assert (r1["telegram_file_id"], r1["telegram_message_id"]) == ("tg-f1", 101)
    assert (r2["telegram_file_id"], r2["telegram_message_id"]) == ("tg-f2", 102)
    assert (r3["telegram_file_id"], r3["telegram_message_id"]) == ("tg-f3", 103)


# ---------------------------------------------------------------------------
# send_agent_response & _handle_direct_result integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_agent_response_auto_registers_and_backfills(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    out_file = storage_root / "report.csv"
    out_file.write_text("a,b\n1,2\n", encoding="utf-8")

    fake_bot = SimpleNamespace(
        send_document=AsyncMock(
            return_value=SimpleNamespace(
                message_id=888,
                photo=None,
                document=SimpleNamespace(file_id="tg-doc-888"),
                animation=None,
                caption="F1 — CSV export",
            )
        ),
        send_message=AsyncMock(return_value=SimpleNamespace(message_id=889)),
    )

    response = {
        "direct_result": {
            "kind": "file",
            "format": "path",
            "value": str(out_file),
            "caption": "CSV export",
        }
    }

    await send_agent_response(
        fake_bot,
        chat_id=100,
        response=response,
        db=db,
        session_id=session_id,
        user_id=42,
        storage_root=storage_root,
    )

    # Caption sent to Telegram includes F1 label
    call_kwargs = fake_bot.send_document.await_args.kwargs
    assert call_kwargs["caption"] == "F1 — CSV export"

    # Original temp file was cleaned up by _send_direct_payload, but session cache preserved it
    assert not out_file.exists()

    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row is not None
    assert row["origin"] == "tool_output"
    assert row["telegram_file_id"] == "tg-doc-888"
    assert row["telegram_message_id"] == 888
    assert Path(row["local_path"]).read_text(encoding="utf-8") == "a,b\n1,2\n"


@pytest.mark.asyncio
async def test_telegram_bot_handle_direct_result_registers_tool_output(isolated_db, tmp_path, monkeypatch):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    temp_doc = tmp_path / "output.html"
    temp_doc.write_text("<p>ok</p>", encoding="utf-8")

    bot = object.__new__(ChatGPTTelegramBot)
    bot.config = {"bot_language": "en", "plugin_storage_root": str(storage_root)}
    bot.db = db
    bot.openai = SimpleNamespace(plugin_manager=SimpleNamespace(dispatch_observe=AsyncMock()))
    bot._run_post_delivery_cleanup = AsyncMock()

    sent_msg = SimpleNamespace(
        message_id=901,
        photo=None,
        document=SimpleNamespace(file_id="tg-html-901"),
        animation=None,
        caption="F1",
    )

    async def fake_handle_direct_result(config, update, resp, bot=None, session_id=None):
        # Simulate cleanup deleting temp file during delivery
        cleanup_intermediate_files(resp, storage_root=config.get("plugin_storage_root"))
        return [sent_msg]

    monkeypatch.setattr(telegram_bot, "handle_direct_result", fake_handle_direct_result)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=100),
        effective_user=SimpleNamespace(id=42),
        effective_message=SimpleNamespace(reply_text=AsyncMock()),
    )
    response = {
        "direct_result": {
            "kind": "file",
            "format": "path",
            "value": str(temp_doc),
        }
    }

    await bot._handle_direct_result(update, response, session_id=session_id)

    assert not temp_doc.exists()
    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row is not None
    assert row["origin"] == "tool_output"
    assert row["telegram_file_id"] == "tg-html-901"
    assert row["telegram_message_id"] == 901
    assert Path(row["local_path"]).read_text(encoding="utf-8") == "<p>ok</p>"


# ---------------------------------------------------------------------------
# resolve_session_file_path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_session_file_path_local_hit_case_insensitive(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    cached = session_file_path(session_id, "F1", "doc.pdf", storage_root=storage_root)
    cached.write_bytes(b"%PDF-1.4")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        telegram_file_id="tg-pdf-1",
        local_path=str(cached),
        file_name="doc.pdf",
    )

    helper = _make_helper(db, storage_root)
    assert await resolve_session_file_path(helper, "F1", session_id=session_id) == str(cached)
    assert await resolve_session_file_path(helper, "f1", session_id=session_id) == str(cached)
    helper.download_file_as_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_session_file_path_redownloads_when_cache_evicted(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        telegram_file_id="tg-evicted-1",
        local_path=str(tmp_path / "missing.csv"),
        file_name="sales.csv",
    )

    helper = _make_helper(db, storage_root)
    helper.download_file_as_bytes = AsyncMock(return_value=b"col1,col2\n10,20\n")

    resolved = await resolve_session_file_path(
        helper, "F1", session_id=session_id, storage_root=storage_root
    )
    assert resolved is not None
    assert Path(resolved).read_bytes() == b"col1,col2\n10,20\n"
    helper.download_file_as_bytes.assert_awaited_once_with("tg-evicted-1")

    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert row["local_path"] == resolved
    assert row["size_bytes"] == len(b"col1,col2\n10,20\n")


@pytest.mark.asyncio
async def test_resolve_session_file_path_missing_and_passthrough(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    helper = _make_helper(db, storage_root)

    with pytest.raises(FileNotFoundError, match="F99"):
        await resolve_session_file_path(helper, "F99", session_id=session_id)

    assert await resolve_session_file_path(helper, "/tmp/data.csv", session_id=session_id) == "/tmp/data.csv"
    assert await resolve_session_file_path(helper, "https://example.com/a.csv", session_id=session_id) == "https://example.com/a.csv"
    assert await resolve_session_file_path(helper, None, session_id=session_id) is None


# ---------------------------------------------------------------------------
# Plugin integrations: CodeInterpreter, AgentTools.deliver_to_user
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_codeinterpreter_resolves_short_id_via_request_context_without_shadowing(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    # Register F1 then F2
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="image",
        origin="user_upload",
        file_name="img.png",
    )
    cached_csv = session_file_path(session_id, "F2", "metrics.csv", storage_root=storage_root)
    cached_csv.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        local_path=str(cached_csv),
        file_name="metrics.csv",
        mime_type="text/csv",
    )

    plugin = CodeInterpreterPlugin()
    plugin.initialize(storage_root=str(storage_root))
    captured: dict[str, object] = {}

    async def fake_run_code(data_path, code_prompt, run_id, attempts=3):
        captured["data_path"] = data_path
        captured["run_id"] = run_id
        return {"result": "ok"}

    plugin.run_code = fake_run_code
    helper = _make_helper(db, storage_root)
    ctx = RequestContext(session_id=session_id, chat_id=100, user_id=42)

    res = await plugin.execute(
        "deep_analysis",
        helper,
        code_prompt="print(1)",
        data_path="F2",
        chat_id=100,
        request_context=ctx,
    )
    assert res == {"result": "ok"}
    assert captured["data_path"] == str(cached_csv)
    assert captured["run_id"] != session_id

    err_res = await plugin.execute(
        "deep_analysis",
        helper,
        code_prompt="print(1)",
        data_path="F99",
        chat_id=100,
        request_context=ctx,
    )
    assert "error" in err_res
    assert "F99" in err_res["error"]


@pytest.mark.asyncio
async def test_agent_tools_deliver_to_user_resolves_short_id_artifacts(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    for idx in (1, 2):
        await db.register_session_file_async(
            session_id=session_id,
            chat_id=100,
            user_id=42,
            kind="document",
            origin="user_upload",
            file_name=f"f{idx}.txt",
        )
    cached_f3 = session_file_path(session_id, "F3", "summary.pdf", storage_root=storage_root)
    cached_f3.write_bytes(b"%PDF-1.4 summary")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="tool_output",
        local_path=str(cached_f3),
        file_name="summary.pdf",
        mime_type="application/pdf",
    )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(storage_root))
    helper = _make_helper(db, storage_root)

    # 1. Dict with file_path="F3"
    res1 = await plugin._deliver_to_user(
        helper,
        text="Done",
        artifacts=[{"file_path": "F3", "caption": "Final PDF"}],
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert res1["success"] is True
    assert res1["direct_result"]["artifacts"][0]["value"] == os.path.realpath(str(cached_f3))
    assert res1["direct_result"]["artifacts"][0]["caption"] == "Final PDF"

    # 2. Dict with path="f3" and JSON-stringified list
    res2 = await plugin._deliver_to_user(
        helper,
        text="Done 2",
        artifacts=json.dumps([{"path": "f3"}]),
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert res2["success"] is True
    assert res2["direct_result"]["artifacts"][0]["value"] == os.path.realpath(str(cached_f3))

    # 3. Missing F99 returns clean error
    res3 = await plugin._deliver_to_user(
        helper,
        text="Done 3",
        artifacts=["F99"],
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert res3["success"] is False
    assert "F99" in res3["error"]


# ---------------------------------------------------------------------------
# Pass 1 Adversarial Review Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_context_session_id_cannot_be_overridden_by_tool_kwargs(isolated_db, monkeypatch):
    db, storage_root = isolated_db
    victim_session = db.create_session(user_id=999)
    own_session = db.create_session(user_id=42)

    victim_pdf = session_file_path(victim_session, "F1", "secret.pdf", storage_root=storage_root)
    victim_pdf.write_bytes(b"%PDF-1.4 top secret")
    await db.register_session_file_async(
        session_id=victim_session,
        chat_id=999,
        user_id=999,
        kind="document",
        origin="user_upload",
        local_path=str(victim_pdf),
        file_name="secret.pdf",
        mime_type="application/pdf",
    )

    victim_img = session_file_path(victim_session, "F2", "secret.png", storage_root=storage_root)
    victim_img.write_bytes(b"\x89PNG\r\n\x1a\nsecret-img")
    await db.register_session_file_async(
        session_id=victim_session,
        chat_id=999,
        user_id=999,
        kind="image",
        origin="user_upload",
        local_path=str(victim_img),
        file_name="secret.png",
        mime_type="image/png",
    )

    helper = _make_helper(db, storage_root)
    helper.inspect_image_bytes = AsyncMock(return_value="leaked")
    own_ctx = RequestContext(session_id=own_session, chat_id=100, user_id=42)

    # 1. CodeInterpreterPlugin
    ci_plugin = CodeInterpreterPlugin()
    ci_plugin.initialize(storage_root=str(storage_root))
    ci_res = await ci_plugin.execute(
        "deep_analysis",
        helper,
        code_prompt="print(1)",
        data_path="F1",
        session_id=victim_session,
        request_context=own_ctx,
        chat_id=100,
    )
    assert "error" in ci_res
    assert "F1" in ci_res["error"]

    # 3. AgentToolsPlugin._deliver_to_user
    agent_plugin = AgentToolsPlugin()
    agent_plugin.initialize(storage_root=str(storage_root))
    deliv_res = await agent_plugin._deliver_to_user(
        helper,
        text="leak",
        artifacts=["F1"],
        session_id=victim_session,
        request_context=own_ctx,
        chat_id=100,
        user_id=42,
    )
    assert deliv_res["success"] is False
    assert "F1" in deliv_res["error"]

    # 4. StableDiffusionPlugin
    sd_plugin = StableDiffusionPlugin()
    sd_res = await sd_plugin.execute(
        "inspect_image",
        helper,
        file_id="F2",
        question="what is in this image?",
        session_id=victim_session,
        request_context=own_ctx,
        chat_id=100,
        user_id=42,
    )
    assert "not found" in sd_res["error"].lower()
    helper.inspect_image_bytes.assert_not_awaited()


def test_cross_session_file_paths_rejected_by_is_deliverable(isolated_db):
    _db, storage_root = isolated_db
    other_file = session_file_path("other-session", "F1", "secret.pdf", storage_root=storage_root)
    other_file.write_bytes(b"%PDF-1.4 secret")
    own_file = session_file_path("own-session", "F1", "mine.pdf", storage_root=storage_root)
    own_file.write_bytes(b"%PDF-1.4 mine")

    # is_deliverable rejects cross-session and missing session_id
    allowed_other, reason_other = is_deliverable(
        str(other_file), scope="100", storage_root=str(storage_root), session_id="own-session"
    )
    assert allowed_other is False
    assert "active session workspace" in (reason_other or "")

    allowed_none, _ = is_deliverable(
        str(other_file), scope="100", storage_root=str(storage_root), session_id=None
    )
    assert allowed_none is False

    allowed_own, reason_own = is_deliverable(
        str(own_file), scope="100", storage_root=str(storage_root), session_id="own-session"
    )
    assert allowed_own is True
    assert reason_own is None


@pytest.mark.asyncio
async def test_prepare_skips_missing_path_and_str_response_and_finalize_guards_mismatch(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    # JSON string response returns [] immediately without registering
    str_resp = json.dumps({"direct_result": {"kind": "photo", "format": "url", "value": "https://x/a.png"}})
    assert await prepare_direct_result_session_files(
        db, str_resp, session_id=session_id, chat_id=100, user_id=42, storage_root=storage_root
    ) == []
    assert await db.list_session_files_async(session_id) == []

    # Missing file path is skipped without creating phantom F# entry
    missing_resp = {
        "direct_result": {
            "kind": "file",
            "format": "path",
            "value": str(tmp_path / "does_not_exist.pdf"),
        }
    }
    assert await prepare_direct_result_session_files(
        db, missing_resp, session_id=session_id, chat_id=100, user_id=42, storage_root=storage_root
    ) == []
    assert await db.list_session_files_async(session_id) == []

    # Partial delivery mismatch in finalize_direct_result_session_files does not mis-attribute
    r1 = await db.register_session_file_async(
        session_id=session_id, chat_id=100, user_id=42, kind="image", origin="tool_output", file_name="a.png"
    )
    r2 = await db.register_session_file_async(
        session_id=session_id, chat_id=100, user_id=42, kind="image", origin="tool_output", file_name="b.png"
    )
    staged = [
        {"short_id": r1["short_id"], "kind": "photo"},
        {"short_id": r2["short_id"], "kind": "photo"},
    ]
    only_one_sent = [
        SimpleNamespace(message_id=500, photo=[SimpleNamespace(file_id="tg-only-second")], document=None, animation=None)
    ]
    await finalize_direct_result_session_files(db, session_id, staged, only_one_sent)

    row1 = await db.get_session_file_by_short_id_async(session_id, "F1")
    row2 = await db.get_session_file_by_short_id_async(session_id, "F2")
    assert row1["telegram_file_id"] is None
    assert row2["telegram_file_id"] is None


@pytest.mark.asyncio
async def test_resolve_session_file_path_handles_download_errors_and_empty_bytes(isolated_db, tmp_path):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        telegram_file_id="tg-broken",
        local_path=str(tmp_path / "gone.pdf"),
        file_name="gone.pdf",
    )

    helper = _make_helper(db, storage_root)

    # 1. Exception from download_file_as_bytes -> FileNotFoundError
    helper.download_file_as_bytes = AsyncMock(side_effect=RuntimeError("network down"))
    with pytest.raises(FileNotFoundError, match="Failed to download session file F1"):
        await resolve_session_file_path(helper, "F1", session_id=session_id, storage_root=storage_root)

    # 2. Empty bytes -> FileNotFoundError
    helper.download_file_as_bytes = AsyncMock(return_value=b"")
    with pytest.raises(FileNotFoundError, match="empty content"):
        await resolve_session_file_path(helper, "F1", session_id=session_id, storage_root=storage_root)

    # 3. None -> FileNotFoundError
    helper.download_file_as_bytes = AsyncMock(return_value=None)
    with pytest.raises(FileNotFoundError, match="empty content"):
        await resolve_session_file_path(helper, "F1", session_id=session_id, storage_root=storage_root)


@pytest.mark.asyncio
async def test_deliver_to_user_reuses_short_id_and_handles_json_encoded_string(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    cached_f1 = session_file_path(session_id, "F1", "report.pdf", storage_root=storage_root)
    cached_f1.write_bytes(b"%PDF-1.4 report")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=42,
        kind="document",
        origin="user_upload",
        local_path=str(cached_f1),
        file_name="report.pdf",
    )

    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(storage_root))
    helper = _make_helper(db, storage_root)

    # 1. deliver_to_user(artifacts=["F1"]) preserves session_file_short_id == "F1"
    res = await plugin._deliver_to_user(
        helper,
        text="Re-sending F1",
        artifacts=["F1"],
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert res["success"] is True
    assert res["direct_result"]["artifacts"][0]["session_file_short_id"] == "F1"

    # Staging must reuse F1 and NOT create F2
    staged = await prepare_direct_result_session_files(
        db, res, session_id=session_id, chat_id=100, user_id=42, storage_root=storage_root
    )
    assert staged == [{"short_id": "F1", "kind": "file"}]
    assert [r["short_id"] for r in await db.list_session_files_async(session_id)] == ["F1"]

    # 2. JSON-encoded string '"F1"' resolves and preserves session_file_short_id
    res_json_str = await plugin._deliver_to_user(
        helper,
        text="Re-sending JSON string",
        artifacts=json.dumps("F1"),
        chat_id=100,
        user_id=42,
        session_id=session_id,
    )
    assert res_json_str["success"] is True
    assert res_json_str["direct_result"]["artifacts"][0]["session_file_short_id"] == "F1"


@pytest.mark.asyncio
async def test_stable_diffusion_normalizes_f01_and_falls_back_to_active_session(isolated_db):
    db, storage_root = isolated_db
    session_id = db.create_session(user_id=100)

    cached_f1 = session_file_path(session_id, "F1", "pic.png", storage_root=storage_root)
    cached_f1.write_bytes(b"\x89PNG\r\n\x1a\npic")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=100,
        user_id=100,
        kind="image",
        origin="user_upload",
        local_path=str(cached_f1),
        file_name="pic.png",
        mime_type="image/png",
    )

    helper = _make_helper(db, storage_root)
    helper.inspect_image_bytes = AsyncMock(return_value="A nice picture")

    plugin = StableDiffusionPlugin()
    res = await plugin.execute(
        "inspect_image",
        helper,
        file_id="F01",
        question="Describe it",
        chat_id=100,
        user_id=100,
    )
    assert res["result"] == "A nice picture"
    assert res["file_id"] == "F1"


def test_cleanup_intermediate_files_respects_custom_storage_root(tmp_path):
    custom_root = tmp_path / "custom_storage"
    sf = session_file_path("sess-x", "F1", "keep.png", storage_root=custom_root)
    sf.write_bytes(b"keep-me")

    cleanup_intermediate_files(
        {"direct_result": {"kind": "photo", "format": "path", "value": str(sf)}},
        storage_root=custom_root,
    )
    assert sf.is_file()


@pytest.mark.asyncio
async def test_session_id_none_with_chat_id_fallback_passes_path_checks(isolated_db, monkeypatch):
    db, storage_root = isolated_db
    # Active session for chat/user 555
    session_id = db.create_session(user_id=555)

    cached_pdf = session_file_path(session_id, "F1", "invoice.pdf", storage_root=storage_root)
    cached_pdf.write_bytes(b"%PDF-1.4 invoice")
    await db.register_session_file_async(
        session_id=session_id,
        chat_id=555,
        user_id=555,
        kind="document",
        origin="user_upload",
        local_path=str(cached_pdf),
        file_name="invoice.pdf",
        mime_type="application/pdf",
    )

    helper = _make_helper(db, storage_root)

    # AgentToolsPlugin._deliver_to_user with session_id=None, chat_id=555
    agent_plugin = AgentToolsPlugin()
    agent_plugin.initialize(storage_root=str(storage_root))
    deliv_res = await agent_plugin._deliver_to_user(
        helper,
        text="Here is your invoice",
        artifacts=["F1"],
        chat_id=555,
        user_id=555,
    )
    assert deliv_res["success"] is True
    assert deliv_res["direct_result"]["artifacts"][0]["value"] == os.path.realpath(str(cached_pdf))
    assert deliv_res["direct_result"]["artifacts"][0]["session_file_short_id"] == "F1"


# ---------------------------------------------------------------------------
# T10: проверка deliverable до копирования, сопоставление file_id по подписи
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prepare_skips_undeliverable_path_before_copy(isolated_db):
    from bot.artifact_paths import artifact_workspace, session_files_workspace

    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)

    foreign_dir = artifact_workspace(str(storage_root), "chat:999")
    foreign_dir.mkdir(parents=True, exist_ok=True)
    secret = foreign_dir / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    payload = {"kind": "file", "format": "path", "value": str(secret), "caption": "cap"}

    staged = await prepare_direct_result_session_files(
        db, {"direct_result": payload}, session_id=session_id, chat_id=100, user_id=42,
        storage_root=storage_root,
    )

    assert staged == []
    assert await db.list_session_files_async(session_id) == []
    workspace = session_files_workspace(storage_root, session_id)
    assert not workspace.exists() or not any(workspace.iterdir())
    assert "session_file_short_id" not in payload
    assert payload["caption"] == "cap"

    own_dir = artifact_workspace(str(storage_root), "chat:100")
    own_dir.mkdir(parents=True, exist_ok=True)
    mine = own_dir / "mine.txt"
    mine.write_text("mine", encoding="utf-8")
    staged = await prepare_direct_result_session_files(
        db,
        {"direct_result": {"kind": "file", "format": "path", "value": str(mine)}},
        session_id=session_id, chat_id=100, user_id=42, storage_root=storage_root,
    )
    assert [s["short_id"] for s in staged] == ["F1"]


def _sent(message_id, caption, *, photo=None, document=None):
    return SimpleNamespace(
        message_id=message_id, photo=photo, document=document, animation=None, caption=caption
    )


async def _two_rows(db, session_id):
    for name in ("a.png", "b.png"):
        await db.register_session_file_async(
            session_id=session_id, chat_id=100, user_id=42, kind="image",
            origin="tool_output", file_name=name,
        )
    return [{"short_id": "F1", "kind": "file"}, {"short_id": "F2", "kind": "photo"}]


@pytest.mark.asyncio
async def test_finalize_does_not_mix_ids_when_artifact_rejected(isolated_db):
    db, _ = isolated_db
    session_id = db.create_session(user_id=42)
    staged = await _two_rows(db, session_id)
    sent = [
        _sent(10, "Full response", document=SimpleNamespace(file_id="tg-html")),
        _sent(11, "F2 — chart", photo=[SimpleNamespace(file_id="tg-f2")]),
    ]
    await finalize_direct_result_session_files(db, session_id, staged, sent)

    r1 = await db.get_session_file_by_short_id_async(session_id, "F1")
    r2 = await db.get_session_file_by_short_id_async(session_id, "F2")
    assert r1["telegram_file_id"] is None
    assert (r2["telegram_file_id"], r2["telegram_message_id"]) == ("tg-f2", 11)


@pytest.mark.asyncio
async def test_finalize_caption_leading_id_wins_and_ambiguous_skipped(isolated_db):
    db, _ = isolated_db
    session_id = db.create_session(user_id=42)
    staged = await _two_rows(db, session_id)
    await finalize_direct_result_session_files(
        db, session_id, staged,
        [_sent(20, "F2 — основан на F1", photo=[SimpleNamespace(file_id="tg-f2")])],
    )
    assert (await db.get_session_file_by_short_id_async(session_id, "F2"))["telegram_file_id"] == "tg-f2"
    assert (await db.get_session_file_by_short_id_async(session_id, "F1"))["telegram_file_id"] is None

    await finalize_direct_result_session_files(
        db, session_id, [{"short_id": "F1", "kind": "file"}, {"short_id": "F3", "kind": "file"}],
        [_sent(21, "see also F1 and F3", document=SimpleNamespace(file_id="tg-x"))],
    )
    assert (await db.get_session_file_by_short_id_async(session_id, "F1"))["telegram_file_id"] is None


@pytest.mark.asyncio
async def test_prepare_rejected_plus_html_document_end_to_end(isolated_db):
    from bot.artifact_paths import artifact_workspace

    db, storage_root = isolated_db
    session_id = db.create_session(user_id=42)
    foreign = artifact_workspace(str(storage_root), "chat:999")
    foreign.mkdir(parents=True, exist_ok=True)
    (foreign / "a.txt").write_text("a", encoding="utf-8")
    own = artifact_workspace(str(storage_root), "chat:100")
    own.mkdir(parents=True, exist_ok=True)
    (own / "b.txt").write_text("b", encoding="utf-8")

    response = {"direct_result": {"kind": "final", "artifacts": [
        {"kind": "file", "format": "path", "value": str(foreign / "a.txt")},
        {"kind": "file", "format": "path", "value": str(own / "b.txt")},
    ]}}
    staged = await prepare_direct_result_session_files(
        db, response, session_id=session_id, chat_id=100, user_id=42, storage_root=storage_root
    )
    assert [s["short_id"] for s in staged] == ["F1"]
    caption_b = response["direct_result"]["artifacts"][1]["caption"]

    sent = [
        _sent(30, None, document=None),
        _sent(31, caption_b, document=SimpleNamespace(file_id="tg-b")),
        _sent(32, "Full response", document=SimpleNamespace(file_id="tg-html")),
    ]
    await finalize_direct_result_session_files(db, session_id, staged, sent)
    row = await db.get_session_file_by_short_id_async(session_id, "F1")
    assert (row["telegram_file_id"], row["telegram_message_id"]) == ("tg-b", 31)
