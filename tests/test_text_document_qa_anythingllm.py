import json
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from bot.database import Database
from bot.plugins.text_document_qa import TextDocumentQAPlugin


def _plugin(tmp_path, transport):
    plugin = TextDocumentQAPlugin(http_transport=transport)
    metadata_dir = tmp_path / "document_metadata"
    metadata_dir.mkdir(exist_ok=True)
    plugin.metadata_dir = str(metadata_dir)
    plugin.workspace_map_path = str(tmp_path / "anythingllm_workspaces.json")
    return plugin


def _set_anythingllm_env(monkeypatch):
    monkeypatch.setenv("ANYTHINGLLM_BASE_URL", "http://anything.test/api")
    monkeypatch.setenv("ANYTHINGLLM_API_KEY", "secret")


def _database(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    Database._instance = None
    return Database()


def _direct_value(result):
    return result["direct_result"]["value"]


def test_plugin_registers_document_and_prompt_handlers(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))

    assert plugin.get_prompt_handlers()[0]["handler"] == plugin.handle_rag_prompt
    assert plugin.get_message_handlers()[0]["handler"] == plugin.handle_document_upload


def test_rag_is_the_only_plugin_menu_command(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    commands = plugin.get_commands()

    assert "rag_on" not in {command.get("command") for command in commands}
    assert "rag_off" not in {command.get("command") for command in commands}
    assert [
        command["command"]
        for command in commands
        if command.get("add_to_menu") and command.get("command")
    ] == ["rag"]


@pytest.mark.asyncio
async def test_upload_document_creates_per_chat_workspace_and_metadata(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    requests = []

    async def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer secret"

        if request.method == "GET" and request.url.path == "/api/v1/workspaces":
            return httpx.Response(200, json={"workspaces": []})

        if request.method == "POST" and request.url.path == "/api/v1/workspace/new":
            payload = json.loads(request.content)
            assert payload["name"].startswith("telegram-chat-")
            assert payload["chatMode"] == "query"
            assert payload["vectorSearchMode"] == "rerank"
            assert payload["topN"] == 6
            assert payload["similarityThreshold"] == 0.25
            return httpx.Response(200, json={"workspace": {"slug": "telegram-chat-abc"}})

        if request.method == "POST" and request.url.path == "/api/v1/document/upload":
            body = request.content.decode("utf-8", errors="ignore")
            assert 'name="addToWorkspaces"' in body
            assert "telegram-chat-abc" in body
            assert 'filename="notes.txt"' in body
            return httpx.Response(200, json={
                "success": True,
                "documents": [{
                    "location": "custom-documents/notes.txt-hash.json",
                    "title": "notes.txt",
                    "wordCount": 12,
                    "token_count_estimate": 18,
                }],
            })

        return httpx.Response(404, json={"error": "unexpected"})

    plugin = _plugin(tmp_path, httpx.MockTransport(handler))
    await plugin._process_document(b"hello", "notes.txt", "temp", "123", update=None)

    workspace_map = json.loads((tmp_path / "anythingllm_workspaces.json").read_text())
    assert workspace_map == {"123": "telegram-chat-abc"}

    metadata_files = list((tmp_path / "document_metadata").glob("*.json"))
    assert len(metadata_files) == 1
    metadata = json.loads(metadata_files[0].read_text())
    assert metadata["backend"] == "anythingllm"
    assert metadata["owner_chat_id"] == "123"
    assert metadata["workspace_slug"] == "telegram-chat-abc"
    assert metadata["anythingllm_location"] == "custom-documents/notes.txt-hash.json"
    assert metadata["summary"] == "12 words, 18 estimated tokens"

    assert [request.url.path for request in requests] == [
        "/api/v1/workspaces",
        "/api/v1/workspace/new",
        "/api/v1/document/upload",
    ]


@pytest.mark.asyncio
async def test_ask_question_uses_anythingllm_workspace_chat(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))

    doc_id = plugin._document_id("123", "custom-documents/notes.txt-hash.json")
    metadata_path = tmp_path / "document_metadata" / f"{doc_id}.json"
    metadata_path.write_text(json.dumps({
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "workspace_slug": "telegram-chat-abc",
        "anythingllm_location": "custom-documents/notes.txt-hash.json",
        "file_name": "notes.txt",
        "created_at": 100,
        "last_accessed": 100,
    }))

    async def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/workspace/telegram-chat-abc/chat"
        payload = json.loads(request.content)
        assert payload["message"] == "What is inside?"
        assert payload["mode"] == "query"
        assert payload["sessionId"].startswith("telegram-chat-")
        return httpx.Response(200, json={"textResponse": "Answer from AnythingLLM"})

    plugin._http_transport = httpx.MockTransport(handler)
    result = await plugin.execute(
        "ask_question",
        helper=None,
        chat_id="123",
        document_id=doc_id,
        query=f"{doc_id} What is inside?",
    )

    assert _direct_value(result) == "Answer from AnythingLLM"
    updated_metadata = json.loads(metadata_path.read_text())
    assert updated_metadata["last_accessed"] > 100


@pytest.mark.asyncio
async def test_document_metadata_lookups_accept_integer_chat_id(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    location = "custom-documents/notes.txt-hash.json"
    doc_id = plugin._document_id("123", location)
    metadata_path = tmp_path / "document_metadata" / f"{doc_id}.json"
    metadata_path.write_text(json.dumps({
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "workspace_slug": "telegram-chat-abc",
        "anythingllm_location": location,
        "file_name": "notes.txt",
        "created_at": 100,
        "last_accessed": 100,
    }))

    documents = await plugin._get_user_documents(123)
    metadata = await plugin._get_document_metadata(doc_id, 123)
    await plugin._touch_documents(123)

    updated_metadata = json.loads(metadata_path.read_text())
    assert [doc["doc_id"] for doc in documents] == [doc_id]
    assert metadata["owner_chat_id"] == "123"
    assert updated_metadata["last_accessed"] > 100


def test_rag_mode_state_is_persisted_per_chat_in_database(tmp_path, monkeypatch):
    db = _database(tmp_path, monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    plugin.db = db

    assert plugin.is_rag_enabled("123") is False

    plugin.set_rag_enabled("123", True)
    plugin.set_rag_enabled("456", False)

    restored = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    restored.db = db
    assert restored.is_rag_enabled("123") is True
    assert restored.is_rag_enabled("456") is False


@pytest.mark.parametrize("enabled", [False, True])
async def test_rag_prompt_reads_settings_off_the_event_loop(tmp_path, monkeypatch, enabled):
    _set_anythingllm_env(monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    event_loop_thread = get_ident()

    def get_chat_settings(chat_id):
        assert chat_id == "123"
        assert get_ident() != event_loop_thread
        return {plugin.RAG_MODE_SETTING: enabled}

    plugin.db = SimpleNamespace(get_chat_settings=get_chat_settings)
    plugin._get_user_documents = AsyncMock(return_value=[{"doc_id": "d"}])
    plugin.execute = AsyncMock(return_value="answer")
    update = SimpleNamespace(effective_chat=SimpleNamespace(id=123))

    result = await plugin.handle_rag_prompt("question", update, context=None)

    if enabled:
        assert result == "answer"
        plugin.execute.assert_awaited_once_with(
            "ask_workspace", None, chat_id="123", query="question", update=update,
        )
    else:
        assert result is False
        plugin.execute.assert_not_awaited()


def _rag_on_plugin(tmp_path, documents, execute_result=None):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    plugin.db = SimpleNamespace(get_chat_settings=lambda chat_id: {plugin.RAG_MODE_SETTING: True})
    plugin._get_user_documents = AsyncMock(return_value=documents)
    plugin.execute = AsyncMock(return_value=execute_result)
    return plugin


_RAG_UPDATE = SimpleNamespace(effective_chat=SimpleNamespace(id=123))


@pytest.mark.asyncio
async def test_rag_prompt_falls_through_when_anythingllm_not_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("ANYTHINGLLM_BASE_URL", raising=False)
    monkeypatch.delenv("ANYTHINGLLM_API_KEY", raising=False)
    plugin = _rag_on_plugin(tmp_path, [{"doc_id": "d"}], {"direct_result": {}})

    assert await plugin.handle_rag_prompt("q", _RAG_UPDATE, context=None) is False
    plugin.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_prompt_falls_through_when_workspace_has_no_documents(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _rag_on_plugin(tmp_path, [], {"direct_result": {}})

    assert await plugin.handle_rag_prompt("q", _RAG_UPDATE, context=None) is False
    plugin.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_prompt_falls_through_on_anythingllm_error(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _rag_on_plugin(tmp_path, [{"doc_id": "d"}], {"error": "boom"})

    assert await plugin.handle_rag_prompt("q", _RAG_UPDATE, context=None) is False
    plugin.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_rag_prompt_falls_through_when_document_lookup_raises(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _rag_on_plugin(tmp_path, [], {"direct_result": {}})
    plugin._get_user_documents = AsyncMock(side_effect=KeyError("created_at"))

    assert await plugin.handle_rag_prompt("q", _RAG_UPDATE, context=None) is False
    plugin.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_prompt_returns_answer_when_ok(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    answer = {"direct_result": {"kind": "text", "value": "ответ"}}
    plugin = _rag_on_plugin(tmp_path, [{"doc_id": "d"}], answer)

    assert await plugin.handle_rag_prompt("q", _RAG_UPDATE, context=None) is answer


@pytest.mark.asyncio
async def test_set_rag_mode_enable_refused_without_configuration(tmp_path, monkeypatch):
    db = _database(tmp_path, monkeypatch)
    monkeypatch.delenv("ANYTHINGLLM_BASE_URL", raising=False)
    monkeypatch.delenv("ANYTHINGLLM_API_KEY", raising=False)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    plugin.db = db

    result = await plugin.execute("set_rag_mode", helper=None, chat_id="123", enabled=True)

    assert "error" in result
    assert plugin.is_rag_enabled("123") is False
    result = await plugin.execute("set_rag_mode", helper=None, chat_id="123", enabled=False)
    assert "disabled" in _direct_value(result)


@pytest.mark.asyncio
async def test_rag_callback_enable_blocked_without_configuration(tmp_path, monkeypatch):
    db = _database(tmp_path, monkeypatch)
    monkeypatch.delenv("ANYTHINGLLM_BASE_URL", raising=False)
    monkeypatch.delenv("ANYTHINGLLM_API_KEY", raising=False)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    plugin.db = db
    query = SimpleNamespace(
        data="textdocqa:rag:enable", answer=AsyncMock(), edit_message_text=AsyncMock(), message=None,
    )
    update = SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=123))

    await plugin.handle_rag_callback(update, context=None)

    query.answer.assert_awaited_once()
    assert query.answer.await_args.kwargs.get("show_alert") is True
    query.edit_message_text.assert_not_awaited()
    assert plugin.is_rag_enabled("123") is False

    _set_anythingllm_env(monkeypatch)
    query.answer.reset_mock()
    await plugin.handle_rag_callback(update, context=None)

    query.answer.assert_awaited_once_with()
    assert plugin.is_rag_enabled("123") is True


@pytest.mark.asyncio
async def test_set_rag_mode_accepts_string_false(tmp_path, monkeypatch):
    db = _database(tmp_path, monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))
    plugin.db = db
    plugin.set_rag_enabled("123", True)

    result = await plugin.execute("set_rag_mode", helper=None, chat_id="123", enabled="false")

    assert "disabled" in _direct_value(result)
    assert plugin.is_rag_enabled("123") is False


@pytest.mark.asyncio
async def test_ask_workspace_uses_chat_workspace_without_document_id(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    (tmp_path / "anythingllm_workspaces.json").write_text(json.dumps({"123": "telegram-chat-abc"}))
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))

    doc_id = plugin._document_id("123", "custom-documents/notes.txt-hash.json")
    metadata_path = tmp_path / "document_metadata" / f"{doc_id}.json"
    metadata_path.write_text(json.dumps({
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "workspace_slug": "telegram-chat-abc",
        "anythingllm_location": "custom-documents/notes.txt-hash.json",
        "file_name": "notes.txt",
        "created_at": 100,
        "last_accessed": 100,
    }))
    requests = []

    async def handler(request):
        requests.append(request)
        if request.method == "GET" and request.url.path == "/api/v1/workspace/telegram-chat-abc":
            return httpx.Response(200, json={"workspace": {"slug": "telegram-chat-abc"}})
        if request.method == "POST" and request.url.path == "/api/v1/workspace/telegram-chat-abc/chat":
            payload = json.loads(request.content)
            assert payload["message"] == "What does the workspace say?"
            assert payload["mode"] == "query"
            assert payload["sessionId"].startswith("telegram-chat-")
            return httpx.Response(200, json={"textResponse": "Workspace answer"})
        return httpx.Response(404, json={"error": "unexpected"})

    plugin._http_transport = httpx.MockTransport(handler)
    result = await plugin.execute(
        "ask_workspace",
        helper=None,
        chat_id="123",
        query="What does the workspace say?",
    )

    assert _direct_value(result) == "Workspace answer"
    updated_metadata = json.loads(metadata_path.read_text())
    assert updated_metadata["last_accessed"] > 100
    assert [request.url.path for request in requests] == [
        "/api/v1/workspace/telegram-chat-abc",
        "/api/v1/workspace/telegram-chat-abc/chat",
    ]


@pytest.mark.asyncio
async def test_ask_workspace_without_documents_returns_rag_guidance(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    called = False

    async def handler(request):
        nonlocal called
        called = True
        return httpx.Response(500)

    plugin = _plugin(tmp_path, httpx.MockTransport(handler))
    result = await plugin.execute("ask_workspace", helper=None, chat_id="123", query="Question?")

    assert "no documents" in _direct_value(result)
    assert called is False


@pytest.mark.asyncio
async def test_delete_document_detaches_document_from_workspace(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(404)))

    location = "custom-documents/notes.txt-hash.json"
    doc_id = plugin._document_id("123", location)
    metadata_path = tmp_path / "document_metadata" / f"{doc_id}.json"
    metadata_path.write_text(json.dumps({
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "workspace_slug": "telegram-chat-abc",
        "anythingllm_location": location,
        "file_name": "notes.txt",
        "created_at": 100,
        "last_accessed": 100,
    }))
    requests = []

    async def handler(request):
        requests.append(request)
        if request.method == "POST" and request.url.path == "/api/v1/workspace/telegram-chat-abc/update-embeddings":
            assert json.loads(request.content) == {"adds": [], "deletes": [location]}
            return httpx.Response(200, json={"workspace": {"slug": "telegram-chat-abc"}})
        if request.method == "DELETE" and request.url.path == "/api/v1/system/remove-documents":
            assert json.loads(request.content) == {"names": [location]}
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404, json={"error": "unexpected"})

    plugin._http_transport = httpx.MockTransport(handler)
    result = await plugin.execute("delete_document", helper=None, chat_id="123", document_id=doc_id)

    assert "Document deleted successfully" in _direct_value(result)
    assert not metadata_path.exists()
    assert [request.url.path for request in requests] == [
        "/api/v1/workspace/telegram-chat-abc/update-embeddings",
        "/api/v1/system/remove-documents",
    ]


@pytest.mark.asyncio
async def test_ensure_workspace_reuses_cached_slug(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    (tmp_path / "anythingllm_workspaces.json").write_text(json.dumps({"123": "cached-slug"}))
    requests = []

    async def handler(request):
        requests.append(request)
        assert request.method == "GET"
        assert request.url.path == "/api/v1/workspace/cached-slug"
        return httpx.Response(200, json={"workspace": [{"slug": "cached-slug"}]})

    plugin = _plugin(tmp_path, httpx.MockTransport(handler))
    slug = await plugin._ensure_workspace("123")

    assert slug == "cached-slug"
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_missing_anythingllm_configuration_fails_before_upload(tmp_path, monkeypatch):
    monkeypatch.delenv("ANYTHINGLLM_BASE_URL", raising=False)
    monkeypatch.delenv("ANYTHINGLLM_API_KEY", raising=False)

    plugin = _plugin(tmp_path, httpx.MockTransport(lambda request: httpx.Response(500)))
    result = await plugin.execute(
        "upload_document",
        helper=None,
        chat_id="123",
        file_name="notes.txt",
        file_content="hello",
    )

    assert result["error"] == "Missing AnythingLLM configuration: ANYTHINGLLM_BASE_URL, ANYTHINGLLM_API_KEY"


def test_text_doc_qa_declares_cleanup_background_task_and_no_init_mkdir(tmp_path, monkeypatch):
    from bot.plugins.background import BackgroundTask

    called_dirs = []
    orig_makedirs = __import__("os").makedirs

    def spy_makedirs(path, *args, **kwargs):
        called_dirs.append(str(path))
        return orig_makedirs(path, *args, **kwargs)

    monkeypatch.setattr("bot.plugins.text_document_qa.os.makedirs", spy_makedirs)
    plugin = TextDocumentQAPlugin(http_transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert called_dirs == []
    assert not hasattr(plugin, "cleanup_task")

    tasks = plugin.get_background_tasks()
    assert len(tasks) == 1
    assert isinstance(tasks[0], BackgroundTask)
    assert tasks[0].name == "cleanup"
    assert tasks[0].interval_seconds == 24 * 60 * 60


@pytest.mark.asyncio
async def test_shared_http_client_reused_recreated_and_closed_with_tasks(tmp_path, monkeypatch):
    import asyncio

    _set_anythingllm_env(monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200, json={"workspaces": []})))

    await plugin._list_workspaces()
    first_client = plugin._http_client
    assert first_client is not None and not first_client.is_closed

    await plugin._list_workspaces()
    assert plugin._http_client is first_client

    plugin._http_transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"workspaces": []}))
    await plugin._list_workspaces()
    second_client = plugin._http_client
    assert second_client is not first_client
    assert first_client.is_closed

    started = asyncio.Event()

    async def pending_job():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(pending_job())
    plugin.processing_tasks["t1"] = task
    await started.wait()

    await plugin.close_async()
    assert task.cancelled()
    assert plugin.processing_tasks == {}
    assert second_client.is_closed
    assert plugin._http_client is None


@pytest.mark.asyncio
async def test_send_deletion_warning_uses_bot_send_message_and_persists_flag(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    doc_id = plugin._document_id("123", "loc/file.txt")
    metadata = {
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "file_name": "my_file*1.txt",
        "created_at": 100,
        "last_accessed": 100,
        "warning_sent": False,
    }
    await plugin._save_document_metadata(doc_id, metadata)

    async def send_and_touch(**kwargs):
        # Simulate concurrent access updating last_accessed before warning_sent is saved
        path = tmp_path / "document_metadata" / f"{doc_id}.json"
        current = json.loads(path.read_text())
        current["last_accessed"] = 999
        path.write_text(json.dumps(current))

    fake_bot = SimpleNamespace(send_message=AsyncMock(side_effect=send_and_touch))
    await plugin._send_deletion_warning(metadata, doc_id, bot=fake_bot)

    fake_bot.send_message.assert_awaited_once()
    call_kwargs = fake_bot.send_message.call_args.kwargs
    assert call_kwargs["chat_id"] == "123"
    assert call_kwargs["parse_mode"] == "Markdown"
    assert r"my\_file\*1.txt" in call_kwargs["text"]
    saved = json.loads((tmp_path / "document_metadata" / f"{doc_id}.json").read_text())
    assert saved["warning_sent"] is True
    assert saved["last_accessed"] == 999


@pytest.mark.asyncio
async def test_list_documents_escapes_markdown_in_name_and_summary(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    doc_id = plugin._document_id("123", "loc/a")
    await plugin._save_document_metadata(doc_id, {
        "backend": "anythingllm",
        "doc_id": doc_id,
        "owner_chat_id": "123",
        "file_name": "my_doc*`[1].txt",
        "summary": "sum_with*`[chars]",
        "created_at": 100,
        "last_accessed": 100,
    })

    result = await plugin.execute("list_documents", helper=None, chat_id="123")
    text = _direct_value(result)
    assert r"my\_doc\*\`\[1].txt" in text
    assert r"sum\_with\*\`\[chars]" in text


def test_safe_env_parsing_falls_back_to_defaults(tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    monkeypatch.setenv("ANYTHINGLLM_TIMEOUT", "not-a-float")
    monkeypatch.setenv("ANYTHINGLLM_TOP_N", "-5")
    monkeypatch.setenv("ANYTHINGLLM_SIMILARITY_THRESHOLD", "9.9")

    assert plugin._timeout() == 120.0
    assert plugin._top_n() == 6
    assert plugin._similarity_threshold() == 0.25


@pytest.mark.asyncio
async def test_handle_document_upload_handles_none_file_name(tmp_path, monkeypatch):
    _set_anythingllm_env(monkeypatch)
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    plugin.db = SimpleNamespace(
        get_chat_settings_async=AsyncMock(return_value={plugin.RAG_MODE_SETTING: True}),
    )
    plugin.execute = AsyncMock(return_value={"direct_result": {"value": "ok"}})

    fake_file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"hello")))
    context = SimpleNamespace(bot=SimpleNamespace(get_file=AsyncMock(return_value=fake_file)))
    document = SimpleNamespace(file_name=None, mime_type="text/plain", file_id="fid123")
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=123),
        message=SimpleNamespace(document=document, reply_text=AsyncMock()),
    )

    res = await plugin.handle_document_upload(update, context)
    assert res == {"direct_result": {"value": "ok"}}
    plugin.execute.assert_awaited_once()
    assert plugin.execute.call_args.kwargs["file_name"].startswith("document_fid123")


@pytest.mark.asyncio
async def test_async_rag_settings_prefer_db_async_methods(tmp_path):
    plugin = _plugin(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    store = {}

    async def get_async(chat_id):
        return dict(store.get(chat_id, {}))

    async def save_async(chat_id, settings):
        store[chat_id] = dict(settings)

    plugin.db = SimpleNamespace(
        get_chat_settings_async=AsyncMock(side_effect=get_async),
        save_chat_settings_async=AsyncMock(side_effect=save_async),
    )

    assert await plugin.is_rag_enabled_async("123") is False
    await plugin.set_rag_enabled_async("123", True)
    assert await plugin.is_rag_enabled_async("123") is True
    assert plugin.db.get_chat_settings_async.await_count == 3
    assert plugin.db.save_chat_settings_async.await_count == 1

