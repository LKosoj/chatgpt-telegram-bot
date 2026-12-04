from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import filters

from .background import BackgroundTask
from .plugin import Plugin

logger = logging.getLogger(__name__)


class AnythingLLMError(RuntimeError):
    pass


class TextDocumentQAPlugin(Plugin):
    """
    Document Q&A plugin backed by per-chat AnythingLLM workspaces.
    """

    returns_untrusted_content = True
    RAG_MODE_SETTING = "text_document_qa_rag_enabled"

    def __init__(self, http_transport: httpx.AsyncBaseTransport | None = None):
        self.metadata_dir = os.path.join(os.path.dirname(__file__), "document_metadata")
        self.workspace_map_path = os.path.join(os.path.dirname(__file__), "anythingllm_workspaces.json")

        self.processing_tasks: Dict[str, asyncio.Task] = {}
        self.config = {"enable_quoting": False}
        self.max_document_age = 30 * 24 * 60 * 60
        self.warning_before_delete = 24 * 60 * 60
        self._http_transport = http_transport
        self._http_client: httpx.AsyncClient | None = None
        self._http_client_key: tuple[str, float, Any] | None = None
        self._io_lock = asyncio.Lock()
        self.db = None

    def initialize(self, openai=None, bot=None, storage_root: str | None = None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        self.db = getattr(openai, "db", None) or getattr(bot, "db", None)
        if storage_root:
            os.makedirs(storage_root, exist_ok=True)
            self.metadata_dir = os.path.join(storage_root, "document_metadata")
            self.workspace_map_path = os.path.join(storage_root, "anythingllm_workspaces.json")
        os.makedirs(self.metadata_dir, exist_ok=True)

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="cleanup",
                interval_seconds=24 * 60 * 60,
                coroutine_factory=self._cleanup_tick,
            )
        ]

    async def _cleanup_tick(self, *, application=None) -> None:
        bot = getattr(application, "bot", None) if application is not None else None
        await self._cleanup_old_documents(bot=bot)

    async def close_async(self) -> None:
        """Отменяет фоновые задачи обработки документов и закрывает HTTP-клиент при shutdown."""
        tasks = [task for task in self.processing_tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.processing_tasks.clear()

        client = self._http_client
        self._http_client = None
        self._http_client_key = None
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                logger.exception("Failed to close AnythingLLM HTTP client")

    def get_source_name(self) -> str:
        return "TextDocumentQA"

    def get_commands(self) -> List[Dict]:
        return [
            {
                "command": "rag",
                "description": self.t("text_doc_command_rag_description"),
                "handler": self.rag_menu,
                "plugin_name": "text_document_qa",
                "add_to_menu": True,
            },
            {
                "callback_query_handler": self.handle_rag_callback,
                "callback_pattern": "^textdocqa:rag:",
                "plugin_name": "text_document_qa",
            },
            {
                "command": "list_documents",
                "description": self.t("text_doc_command_list_description"),
                "handler": self.execute,
                "handler_kwargs": {"function_name": "list_documents"},
                "plugin_name": "text_document_qa",
                "add_to_menu": False,
            },
            {
                "command": "ask_question",
                "description": self.t("text_doc_command_ask_description"),
                "args": self.t("text_doc_args_ask"),
                "handler": self.execute,
                "handler_kwargs": {"function_name": "ask_question"},
                "plugin_name": "text_document_qa",
                "add_to_menu": False,
            },
            {
                "command": "delete_document",
                "description": self.t("text_doc_command_delete_description"),
                "args": self.t("text_doc_args_delete"),
                "handler": self.execute,
                "handler_kwargs": {"function_name": "delete_document"},
                "plugin_name": "text_document_qa",
                "add_to_menu": False,
            },
        ]

    def get_help_text(self) -> str | None:
        return self.t("text_doc_help_text")

    def get_prompt_handlers(self) -> List[Dict]:
        return [{
            "handler": self.handle_rag_prompt,
            "plugin_name": "text_document_qa",
            "chat_action": "typing",
        }]

    def get_message_handlers(self) -> List[Dict]:
        document_filter = (
            filters.Document.TXT |
            filters.Document.DOC |
            filters.Document.DOCX |
            filters.Document.MimeType("application/pdf") |
            filters.Document.MimeType("application/rtf") |
            filters.Document.MimeType("text/markdown")
        )
        return [{
            "filters": document_filter,
            "handler": self.handle_document_upload,
            "plugin_name": "text_document_qa",
            "group": 1,
        }]

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "upload_document",
            "description": (
                "Save a text document (already-extracted plaintext) into this Telegram chat's document "
                "workspace and index it for question answering. Call only when the model itself has the "
                "extracted text and the user wants it stored for follow-up questions; uploads from "
                "Telegram attachments are handled by the document-upload handler automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_content": {
                        "type": "string",
                        "description": "Full plain-text content of the document to store.",
                    },
                    "file_name": {
                        "type": "string",
                        "description": "Display file name including extension, for example 'contract.md'.",
                    },
                },
                "required": ["file_content", "file_name"],
            },
        }, {
            "name": "list_documents",
            "description": (
                "List documents stored in this Telegram chat's workspace with their ids, file names, "
                "creation timestamps, and summaries. Call before ask_question or delete_document to "
                "discover the document_id that those tools require."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        }, {
            "name": "ask_question",
            "description": (
                "Ask a question scoped to ONE specific document in this chat's workspace and return a "
                "grounded answer. Call when the user names or clearly points at a single file; obtain "
                "the document_id via list_documents first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Document id taken from list_documents output.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Natural-language question about that specific document.",
                    },
                },
                "required": ["document_id", "query"],
            },
        }, {
            "name": "ask_workspace",
            "description": (
                "Run a free-form retrieval-augmented question across ALL documents in this chat's "
                "workspace and return a synthesized answer with citations. Call when the user asks a "
                "cross-document question or does not reference any particular file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language question to answer using the whole workspace.",
                    },
                },
                "required": ["query"],
            },
        }, {
            "name": "set_rag_mode",
            "description": (
                "Toggle persistent RAG mode for this Telegram chat: when on, each plain user message is "
                "automatically answered against the workspace documents (equivalent to an implicit "
                "ask_workspace) without a tool call; when off, the chat returns to the normal flow. Call "
                "only when the user explicitly asks to enter or leave document/RAG mode."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "enabled": {
                        "type": "boolean",
                        "description": "Pass true to enable RAG mode for this chat, false to disable it.",
                    },
                },
                "required": ["enabled"],
            },
        }, {
            "name": "get_rag_status",
            "description": (
                "Report whether RAG mode is currently enabled for this Telegram chat and how many "
                "documents are in its workspace. Call when the user asks about the current document/RAG "
                "state or before deciding whether to call set_rag_mode."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        }, {
            "name": "delete_document",
            "description": (
                "Permanently remove one document from this Telegram chat's workspace and its vector "
                "index. Call when the user explicitly asks to delete a specific file; obtain the "
                "document_id from list_documents first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Document id to delete, taken from list_documents output.",
                    },
                },
                "required": ["document_id"],
            },
        }]

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        try:
            chat_id = kwargs.get("chat_id")

            if not chat_id:
                return {"error": self.t("text_doc_generic_error", error="chat_id is required")}
            chat_id = str(chat_id)

            if function_name == "list_documents":
                documents = await self._get_user_documents(chat_id)
                if not documents:
                    return self._direct_text(self.t("text_doc_no_documents"))

                docs_list = [self.t("text_doc_list_title")]
                for doc in documents:
                    docs_list.append(
                        self.t("text_doc_list_item_name", file_name=self._escape_markdown(doc["file_name"]))
                    )
                    docs_list.append(self.t("text_doc_list_item_id", doc_id=doc["doc_id"]))
                    docs_list.append(self.t("text_doc_list_item_created", created_at=doc["created_at"]))
                    if doc.get("summary"):
                        docs_list.append(
                            self.t("text_doc_list_item_summary", summary=self._escape_markdown(doc["summary"]))
                        )
                    docs_list.append(self.t("text_doc_list_item_commands"))
                    docs_list.append(self.t("text_doc_list_item_command_ask", doc_id=doc["doc_id"]))
                    docs_list.append(self.t("text_doc_list_item_command_delete", doc_id=doc["doc_id"]))
                docs_list.append(self.t("text_doc_list_footer"))

                return self._direct_text("\n".join(docs_list))

            if function_name == "upload_document":
                error = self._configuration_error()
                if error:
                    return {"error": error}

                file_content = kwargs.get("file_content")
                file_name = kwargs.get("file_name")
                if not file_content:
                    return {"error": self.t("text_doc_file_content_missing")}
                if not file_name:
                    return {"error": self.t("text_doc_generic_error", error="file_name is required")}

                temp_id = uuid.uuid4().hex
                processing_task = asyncio.create_task(
                    self._process_document(
                        file_content=file_content,
                        file_name=file_name,
                        temp_id=temp_id,
                        chat_id=chat_id,
                        update=kwargs.get("update"),
                    )
                )
                self.processing_tasks[temp_id] = processing_task

                return self._direct_text(
                    self.t(
                        "text_doc_processing_started",
                        file_name=self._escape_markdown(file_name),
                        temp_id=temp_id,
                    )
                )

            if function_name == "ask_question":
                error = self._configuration_error()
                if error:
                    return {"error": error}

                doc_id = kwargs.get("document_id")
                query = kwargs.get("query")
                if not doc_id or not query:
                    return {"error": self.t("text_doc_generic_error", error="document_id and query are required")}

                metadata = await self._get_document_metadata(doc_id, chat_id)
                if not metadata:
                    return {"error": self.t("text_doc_not_found")}

                await self._update_last_access(doc_id)
                workspace_slug = metadata["workspace_slug"]
                response = await self._chat(workspace_slug, chat_id, self._strip_document_id(query, doc_id))
                return self._direct_text(response)

            if function_name == "ask_workspace":
                error = self._configuration_error()
                if error:
                    return {"error": error}

                query = kwargs.get("query")
                if not query:
                    return {"error": self.t("text_doc_generic_error", error="query is required")}

                documents = await self._get_user_documents(chat_id)
                if not documents:
                    return self._direct_text(self.t("text_doc_rag_no_documents"))

                workspace_slug = await self._ensure_workspace(chat_id)
                response = await self._chat(workspace_slug, chat_id, query)
                await self._touch_documents(chat_id)
                return self._direct_text(response)

            if function_name == "set_rag_mode":
                enabled = self._coerce_rag_enabled(kwargs.get("enabled"))
                if enabled:
                    error = self._configuration_error()
                    if error:
                        return {"error": error}
                await self.set_rag_enabled_async(chat_id, enabled)
                return self._direct_text(
                    self.t("text_doc_rag_enabled" if enabled else "text_doc_rag_disabled")
                )

            if function_name == "get_rag_status":
                return self._direct_text(await self._rag_status_text(chat_id))

            if function_name == "delete_document":
                error = self._configuration_error()
                if error:
                    return {"error": error}

                doc_id = kwargs.get("document_id")
                if not doc_id:
                    return {"error": self.t("text_doc_generic_error", error="document_id is required")}

                metadata = await self._get_document_metadata(doc_id, chat_id)
                if not metadata:
                    return {"error": self.t("text_doc_not_found")}

                await self._delete_document(doc_id, metadata)
                return self._direct_text(self.t("text_doc_deleted"))

            return {"error": self.t("text_doc_generic_error", error=f"Unknown function {function_name}")}
        except Exception as e:
            logger.exception("Error in TextDocumentQAPlugin")
            return {"error": self.t("text_doc_generic_error", error=str(e))}

    async def rag_menu(self, update, context):
        chat_id = str(update.effective_chat.id)
        await update.effective_message.reply_text(
            text=await self._rag_menu_text(chat_id),
            reply_markup=await self._rag_menu_markup(chat_id),
            parse_mode="Markdown",
        )

    async def handle_rag_callback(self, update, context):
        query = update.callback_query
        if not query:
            return

        chat_id = str(update.effective_chat.id)
        action = str(query.data or "").split(":")[-1]

        if action == "enable":
            error = self._configuration_error()
            if error:
                await query.answer(self.t("text_doc_generic_error", error=error), show_alert=True)
                return
        await query.answer()

        if action == "close":
            await query.message.delete()
            return
        if action == "enable":
            await self.set_rag_enabled_async(chat_id, True)
        elif action == "disable":
            await self.set_rag_enabled_async(chat_id, False)
        elif action == "list":
            result = await self.execute("list_documents", helper=None, chat_id=chat_id)
            value = result.get("direct_result", {}).get("value", str(result))
            await query.edit_message_text(
                text=value,
                reply_markup=await self._rag_menu_markup(chat_id),
                parse_mode="Markdown",
            )
            return

        await query.edit_message_text(
            text=await self._rag_menu_text(chat_id),
            reply_markup=await self._rag_menu_markup(chat_id),
            parse_mode="Markdown",
        )

    async def handle_rag_prompt(self, prompt: str, update, context, helper=None, bot=None, **kwargs):
        chat_id = str(update.effective_chat.id)
        if not await self.is_rag_enabled_async(chat_id):
            return False
        # RAG не должен перехватывать чат, если отвечать нечем: тогда сообщение идёт в обычный поток
        if self._configuration_error():
            logger.warning("RAG mode is on for chat %s but AnythingLLM is not configured; using normal chat", chat_id)
            return False
        try:
            if not await self._get_user_documents(chat_id):
                return False
            result = await self.execute(
                "ask_workspace",
                helper,
                chat_id=chat_id,
                query=prompt,
                update=update,
            )
        except Exception:
            logger.exception("RAG answer raised for chat %s; using normal chat", chat_id)
            return False
        if isinstance(result, dict) and "error" in result:
            logger.warning("RAG answer failed for chat %s; using normal chat", chat_id)
            return False
        return result

    async def handle_document_upload(self, update, context):
        if self._configuration_error():
            return None
        chat_id = str(update.effective_chat.id)
        if not await self.is_rag_enabled_async(chat_id):
            return None

        document = update.message.document
        file_name = document.file_name or ""
        logger.info("Получен документ: %s, mime_type: %s", file_name, document.mime_type)

        supported_mimes = [
            "text/plain",
            "application/msword",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/pdf",
            "application/rtf",
            "application/vnd.oasis.opendocument.text",
            "text/markdown",
        ]
        supported_extensions = [".txt", ".doc", ".docx", ".pdf", ".rtf", ".odt", ".md"]
        file_extension = os.path.splitext(file_name)[1].lower() if file_name else ""

        if document.mime_type not in supported_mimes and file_extension not in supported_extensions:
            await update.message.reply_text(
                self.t("document_unsupported_format", formats=", ".join(supported_extensions))
            )
            logger.warning(
                "Файл отклонен: неподдерживаемый формат %s / %s",
                document.mime_type,
                file_extension,
            )
            return None

        logger.info("Начинаем скачивание файла...")
        file = await context.bot.get_file(document.file_id)
        file_content = await file.download_as_bytearray()
        logger.info("Файл успешно скачан, размер: %s байт", len(file_content))

        resolved_name = file_name or f"document_{document.file_id}{mimetypes.guess_extension(document.mime_type or '') or '.txt'}"
        return await self.execute(
            "upload_document",
            getattr(self, "openai", None),
            file_content=file_content,
            file_name=resolved_name,
            chat_id=str(update.effective_chat.id),
            update=update,
        )

    async def _process_document(self, file_content: Any, file_name: str, temp_id: str, chat_id: str, update=None):
        try:
            workspace_slug = await self._ensure_workspace(chat_id)
            document = await self._upload_document(workspace_slug, file_name, self._coerce_file_content(file_content))
            location = document.get("location")
            if not location:
                raise AnythingLLMError("AnythingLLM upload response did not include document location")

            doc_id = self._document_id(chat_id, location)
            current_time = time.time()
            metadata = {
                "backend": "anythingllm",
                "file_name": document.get("title") or file_name,
                "created_at": current_time,
                "last_accessed": current_time,
                "doc_id": doc_id,
                "owner_chat_id": chat_id,
                "summary": self._document_summary(document),
                "workspace_slug": workspace_slug,
                "anythingllm_location": location,
                "warning_sent": False,
            }
            await self._save_document_metadata(doc_id, metadata)

            response = self._direct_text(
                self.t(
                    "text_doc_processed_message",
                    file_name=self._escape_markdown(file_name),
                    summary=self._escape_markdown(metadata["summary"]),
                    doc_id=doc_id,
                )
            )
            await self._send_direct_result(update, response)
        except Exception as e:
            logger.exception("Error processing document with AnythingLLM")
            try:
                await self._send_direct_result(
                    update,
                    self._direct_text(
                        self.t(
                            "text_doc_processing_error",
                            file_name=self._escape_markdown(file_name),
                            error=self._escape_markdown(str(e)),
                        )
                    ),
                )
            except Exception:
                logger.exception("Failed to send document processing error notification")
        finally:
            self.processing_tasks.pop(temp_id, None)

    def _configuration_error(self) -> str | None:
        missing = []
        if not self._base_url():
            missing.append("ANYTHINGLLM_BASE_URL")
        if not self._api_key():
            missing.append("ANYTHINGLLM_API_KEY")
        if missing:
            return f"Missing AnythingLLM configuration: {', '.join(missing)}"
        return None

    def _base_url(self) -> str:
        return os.getenv("ANYTHINGLLM_BASE_URL", "").rstrip("/")

    def _api_key(self) -> str:
        return os.getenv("ANYTHINGLLM_API_KEY", "")

    def _timeout(self) -> float:
        raw = os.getenv("ANYTHINGLLM_TIMEOUT", "120")
        try:
            value = float(raw)
            if value > 0:
                return value
        except (ValueError, TypeError):
            pass
        logger.warning("Invalid ANYTHINGLLM_TIMEOUT=%r, falling back to 120.0", raw)
        return 120.0

    def _chat_mode(self) -> str:
        return os.getenv("ANYTHINGLLM_CHAT_MODE", "query")

    def _top_n(self) -> int:
        raw = os.getenv("ANYTHINGLLM_TOP_N", "6")
        try:
            value = int(raw)
            if value > 0:
                return value
        except (ValueError, TypeError):
            pass
        logger.warning("Invalid ANYTHINGLLM_TOP_N=%r, falling back to 6", raw)
        return 6

    def _similarity_threshold(self) -> float:
        raw = os.getenv("ANYTHINGLLM_SIMILARITY_THRESHOLD", "0.25")
        try:
            value = float(raw)
            if 0.0 <= value <= 1.0:
                return value
        except (ValueError, TypeError):
            pass
        logger.warning("Invalid ANYTHINGLLM_SIMILARITY_THRESHOLD=%r, falling back to 0.25", raw)
        return 0.25

    def _vector_search_mode(self) -> str:
        return os.getenv("ANYTHINGLLM_VECTOR_SEARCH_MODE", "rerank")

    def _workspace_prefix(self) -> str:
        return os.getenv("ANYTHINGLLM_WORKSPACE_PREFIX", "telegram-chat")

    def _workspace_name(self, chat_id: str) -> str:
        return f"{self._workspace_prefix()}-{self._chat_hash(chat_id)}"

    def _session_id(self, chat_id: str) -> str:
        return f"{self._workspace_prefix()}-{self._chat_hash(chat_id)}"

    def _chat_hash(self, chat_id: str) -> str:
        return hashlib.sha256(str(chat_id).encode()).hexdigest()[:16]

    def _document_id(self, chat_id: str, location: str) -> str:
        return hashlib.md5(f"{chat_id}:{location}".encode()).hexdigest()

    async def _get_http_client(self) -> httpx.AsyncClient:
        key = (self._base_url(), self._timeout(), self._http_transport)
        if self._http_client is not None and not self._http_client.is_closed and self._http_client_key == key:
            return self._http_client
        old_client = self._http_client
        self._http_client = httpx.AsyncClient(
            base_url=key[0],
            timeout=key[1],
            transport=key[2],
        )
        self._http_client_key = key
        if old_client is not None and not old_client.is_closed:
            try:
                await old_client.aclose()
            except Exception:
                logger.exception("Failed to close previous AnythingLLM HTTP client")
        return self._http_client

    async def _request(self, method: str, path: str, **kwargs) -> Dict:
        error = self._configuration_error()
        if error:
            raise AnythingLLMError(error)

        headers = dict(kwargs.pop("headers", {}) or {})
        headers["Authorization"] = f"Bearer {self._api_key()}"
        client = await self._get_http_client()
        response = await client.request(method, path, headers=headers, **kwargs)

        if response.status_code >= 400:
            raise AnythingLLMError(
                f"AnythingLLM {method} {path} failed with HTTP {response.status_code}: {response.text}"
            )

        if not response.content:
            return {}
        try:
            payload = response.json()
        except ValueError as exc:
            raise AnythingLLMError(f"AnythingLLM returned non-JSON response for {method} {path}") from exc
        if isinstance(payload, dict) and payload.get("error"):
            raise AnythingLLMError(str(payload["error"]))
        return payload

    async def _ensure_workspace(self, chat_id: str) -> str:
        async with self._io_lock:
            workspace_map = await asyncio.to_thread(self._load_workspace_map)
        cached_slug = workspace_map.get(str(chat_id))
        if cached_slug and await self._workspace_exists(cached_slug):
            return cached_slug

        name = self._workspace_name(chat_id)
        for workspace in await self._list_workspaces():
            if workspace.get("name") == name:
                slug = workspace["slug"]
                async with self._io_lock:
                    fresh_map = await asyncio.to_thread(self._load_workspace_map)
                    fresh_map[str(chat_id)] = slug
                    await asyncio.to_thread(self._save_workspace_map, fresh_map)
                return slug

        payload = {
            "name": name,
            "chatMode": self._chat_mode(),
            "vectorSearchMode": self._vector_search_mode(),
            "topN": self._top_n(),
            "similarityThreshold": self._similarity_threshold(),
        }
        response = await self._request("POST", "/v1/workspace/new", json=payload)
        workspace = response.get("workspace") or {}
        slug = workspace.get("slug")
        if not slug:
            raise AnythingLLMError("AnythingLLM workspace creation response did not include slug")
        async with self._io_lock:
            fresh_map = await asyncio.to_thread(self._load_workspace_map)
            fresh_map[str(chat_id)] = slug
            await asyncio.to_thread(self._save_workspace_map, fresh_map)
        return slug

    async def _workspace_exists(self, slug: str) -> bool:
        try:
            await self._request("GET", f"/v1/workspace/{slug}")
            return True
        except AnythingLLMError:
            return False

    async def _list_workspaces(self) -> List[Dict]:
        response = await self._request("GET", "/v1/workspaces")
        return response.get("workspaces") or []

    async def _upload_document(self, workspace_slug: str, file_name: str, file_content: bytes) -> Dict:
        mime_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
        files = {"file": (file_name, file_content, mime_type)}
        data = {"addToWorkspaces": workspace_slug}
        response = await self._request("POST", "/v1/document/upload", files=files, data=data)
        documents = response.get("documents") or []
        if not documents:
            raise AnythingLLMError("AnythingLLM upload response did not include documents")
        return documents[0]

    async def _chat(self, workspace_slug: str, chat_id: str, query: str) -> str:
        payload = {
            "message": query,
            "mode": self._chat_mode(),
            "sessionId": self._session_id(chat_id),
        }
        response = await self._request("POST", f"/v1/workspace/{workspace_slug}/chat", json=payload)
        if response.get("error"):
            raise AnythingLLMError(str(response["error"]))
        text_response = response.get("textResponse")
        if not text_response:
            raise AnythingLLMError("AnythingLLM chat response did not include textResponse")
        return text_response

    async def _delete_document(self, doc_id: str, metadata: Dict) -> None:
        workspace_slug = metadata.get("workspace_slug")
        location = metadata.get("anythingllm_location")
        if workspace_slug and location:
            await self._request(
                "POST",
                f"/v1/workspace/{workspace_slug}/update-embeddings",
                json={"adds": [], "deletes": [location]},
            )
            await self._request("DELETE", "/v1/system/remove-documents", json={"names": [location]})
        metadata_path = self._metadata_path(doc_id)
        async with self._io_lock:
            def _unlink_if_exists() -> None:
                if metadata_path.exists():
                    metadata_path.unlink()
            await asyncio.to_thread(_unlink_if_exists)

    async def _get_user_documents(self, chat_id: str) -> List[Dict]:
        chat_id = str(chat_id)

        def _collect() -> List[Dict]:
            documents = []
            for metadata_path in self._metadata_files():
                try:
                    metadata = self._load_json_file(metadata_path)
                except Exception as exc:
                    logger.error("Failed to read document metadata %s: %s", metadata_path, exc)
                    continue

                if metadata.get("backend") != "anythingllm":
                    continue
                if str(metadata.get("owner_chat_id")) != chat_id:
                    continue

                created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(metadata["created_at"]))
                documents.append({
                    "doc_id": metadata["doc_id"],
                    "file_name": metadata["file_name"],
                    "created_at": created_at,
                    "summary": metadata.get("summary", ""),
                })

            documents.sort(key=lambda x: x["created_at"], reverse=True)
            return documents

        async with self._io_lock:
            return await asyncio.to_thread(_collect)

    async def _touch_documents(self, chat_id: str) -> None:
        chat_id = str(chat_id)

        def _touch_all() -> None:
            now = time.time()
            for metadata_path in self._metadata_files():
                try:
                    metadata = self._load_json_file(metadata_path)
                except Exception as exc:
                    logger.error("Failed to read document metadata %s: %s", metadata_path, exc)
                    continue
                if metadata.get("backend") != "anythingllm" or str(metadata.get("owner_chat_id")) != chat_id:
                    continue
                metadata["last_accessed"] = now
                metadata["warning_sent"] = False
                self._write_json_atomic(metadata_path, metadata)

        async with self._io_lock:
            await asyncio.to_thread(_touch_all)

    async def _get_document_metadata(self, doc_id: str, chat_id: str) -> Dict | None:
        chat_id = str(chat_id)
        metadata_path = self._metadata_path(doc_id)

        def _read() -> Dict | None:
            if not metadata_path.exists():
                return None
            metadata = self._load_json_file(metadata_path)
            if metadata.get("backend") != "anythingllm":
                return None
            if str(metadata.get("owner_chat_id")) != chat_id:
                return None
            return metadata

        async with self._io_lock:
            return await asyncio.to_thread(_read)

    async def _save_document_metadata(self, doc_id: str, metadata: Dict) -> None:
        metadata_path = self._metadata_path(doc_id)
        async with self._io_lock:
            await asyncio.to_thread(self._write_json_atomic, metadata_path, metadata)

    async def _update_last_access(self, doc_id: str):
        try:
            metadata_path = self._metadata_path(doc_id)

            def _update() -> None:
                if not metadata_path.exists():
                    return
                metadata = self._load_json_file(metadata_path)
                metadata["last_accessed"] = time.time()
                metadata["warning_sent"] = False
                self._write_json_atomic(metadata_path, metadata)

            async with self._io_lock:
                await asyncio.to_thread(_update)
        except Exception as e:
            logger.error("Failed to update document access time: %s", e)

    async def _cleanup_old_documents(self, bot=None):
        current_time = time.time()
        deleted_count = 0

        def _snapshot() -> List[tuple[str, Dict]]:
            items: List[tuple[str, Dict]] = []
            for metadata_path in self._metadata_files():
                doc_id = metadata_path.stem
                if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
                    continue
                try:
                    metadata = self._load_json_file(metadata_path)
                except Exception as exc:
                    logger.error("Failed to read metadata for cleanup %s: %s", doc_id, exc)
                    continue
                if metadata.get("backend") == "anythingllm":
                    items.append((doc_id, metadata))
            return items

        async with self._io_lock:
            items = await asyncio.to_thread(_snapshot)

        for doc_id, metadata in items:
            try:
                last_accessed = metadata.get("last_accessed", metadata["created_at"])
                time_since_last_access = current_time - last_accessed

                if (
                    time_since_last_access > (self.max_document_age - self.warning_before_delete)
                    and time_since_last_access <= self.max_document_age
                    and not metadata.get("warning_sent", False)
                ):
                    await self._send_deletion_warning(metadata, doc_id, bot=bot)
                elif time_since_last_access > self.max_document_age:
                    await self._delete_document(doc_id, metadata)
                    deleted_count += 1
            except Exception as e:
                logger.error("Failed to cleanup document %s: %s", doc_id, e)

        if deleted_count > 0:
            logger.info("Deleted %s expired AnythingLLM documents", deleted_count)

    async def _send_deletion_warning(self, metadata: Dict, doc_id: str, bot=None):
        try:
            target_bot = bot or getattr(self, "bot", None)
            chat_id = metadata.get("owner_chat_id")
            if target_bot is None or chat_id is None:
                logger.warning("Cannot send deletion warning for %s: bot or chat_id missing", doc_id)
                return
            file_name = self._escape_markdown(metadata.get("file_name") or "")
            warning_text = self.t("text_doc_deletion_warning", file_name=file_name, doc_id=doc_id)
            await target_bot.send_message(
                chat_id=chat_id,
                text=warning_text,
                parse_mode="Markdown",
            )
            metadata["warning_sent"] = True
            await self._mark_warning_sent(doc_id)
        except Exception as e:
            logger.error("Failed to send document deletion warning: %s", e)

    async def _mark_warning_sent(self, doc_id: str) -> None:
        metadata_path = self._metadata_path(doc_id)

        def _update() -> None:
            if not metadata_path.exists():
                return
            current = self._load_json_file(metadata_path)
            current["warning_sent"] = True
            self._write_json_atomic(metadata_path, current)

        async with self._io_lock:
            await asyncio.to_thread(_update)

    def _metadata_path(self, doc_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
            return Path(self.metadata_dir) / "__invalid__.json"
        return Path(self.metadata_dir) / f"{doc_id}.json"

    def _metadata_files(self) -> List[Path]:
        metadata_dir = Path(self.metadata_dir)
        if not metadata_dir.exists():
            return []
        return [path for path in metadata_dir.iterdir() if path.suffix == ".json"]

    def _load_workspace_map(self) -> Dict[str, str]:
        path = Path(self.workspace_map_path)
        if not path.exists():
            return {}
        try:
            data = self._load_json_file(path)
        except Exception as exc:
            logger.error("Failed to read AnythingLLM workspace map: %s", exc)
            return {}
        return data if isinstance(data, dict) else {}

    def _save_workspace_map(self, workspace_map: Dict[str, str]) -> None:
        self._write_json_atomic(Path(self.workspace_map_path), workspace_map)

    def _write_json_atomic(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    @staticmethod
    def _escape_markdown(text: str) -> str:
        return re.sub(r"([_*`\[])", r"\\\1", str(text))

    def _get_chat_settings(self, chat_id: str) -> Dict[str, Any]:
        get_chat_settings = getattr(getattr(self, "db", None), "get_chat_settings", None)
        if not callable(get_chat_settings):
            raise RuntimeError("Chat settings storage is not available")
        settings = get_chat_settings(str(chat_id)) or {}
        return settings if isinstance(settings, dict) else {}

    def _save_chat_settings(self, chat_id: str, settings: Dict[str, Any]) -> None:
        save_chat_settings = getattr(getattr(self, "db", None), "save_chat_settings", None)
        if not callable(save_chat_settings):
            raise RuntimeError("Chat settings storage is not available")
        save_chat_settings(str(chat_id), settings)

    async def _get_chat_settings_async(self, chat_id: str) -> Dict[str, Any]:
        get_async = getattr(getattr(self, "db", None), "get_chat_settings_async", None)
        if callable(get_async):
            settings = await get_async(str(chat_id)) or {}
            return settings if isinstance(settings, dict) else {}
        return await asyncio.to_thread(self._get_chat_settings, chat_id)

    async def _save_chat_settings_async(self, chat_id: str, settings: Dict[str, Any]) -> None:
        save_async = getattr(getattr(self, "db", None), "save_chat_settings_async", None)
        if callable(save_async):
            await save_async(str(chat_id), settings)
            return
        await asyncio.to_thread(self._save_chat_settings, chat_id, settings)

    def is_rag_enabled(self, chat_id: str) -> bool:
        try:
            settings = self._get_chat_settings(chat_id)
        except RuntimeError as exc:
            logger.error("Cannot read RAG mode for chat %s: %s", chat_id, exc)
            return False
        return self._coerce_rag_enabled(settings.get(self.RAG_MODE_SETTING, False))

    def set_rag_enabled(self, chat_id: str, enabled: bool) -> None:
        normalized = self._coerce_rag_enabled(enabled)
        settings = self._get_chat_settings(chat_id)
        settings[self.RAG_MODE_SETTING] = normalized
        self._save_chat_settings(chat_id, settings)

    async def is_rag_enabled_async(self, chat_id: str) -> bool:
        try:
            settings = await self._get_chat_settings_async(chat_id)
        except RuntimeError as exc:
            logger.error("Cannot read RAG mode for chat %s: %s", chat_id, exc)
            return False
        return self._coerce_rag_enabled(settings.get(self.RAG_MODE_SETTING, False))

    async def set_rag_enabled_async(self, chat_id: str, enabled: bool) -> None:
        normalized = self._coerce_rag_enabled(enabled)
        settings = await self._get_chat_settings_async(chat_id)
        settings[self.RAG_MODE_SETTING] = normalized
        await self._save_chat_settings_async(chat_id, settings)

    async def _rag_status_text(self, chat_id: str) -> str:
        documents = await self._get_user_documents(chat_id)
        enabled = await self.is_rag_enabled_async(chat_id)
        status = self.t("text_doc_rag_status_on" if enabled else "text_doc_rag_status_off")
        return self.t("text_doc_rag_status", status=status, count=len(documents))

    async def _rag_menu_text(self, chat_id: str) -> str:
        documents = await self._get_user_documents(chat_id)
        enabled = await self.is_rag_enabled_async(chat_id)
        status = self.t("text_doc_rag_status_on" if enabled else "text_doc_rag_status_off")
        return self.t("text_doc_rag_menu", status=status, count=len(documents))

    async def _rag_menu_markup(self, chat_id: str) -> InlineKeyboardMarkup:
        enabled = await self.is_rag_enabled_async(chat_id)
        toggle_action = "disable" if enabled else "enable"
        toggle_key = "text_doc_rag_button_disable" if enabled else "text_doc_rag_button_enable"
        return InlineKeyboardMarkup([
            [InlineKeyboardButton(self.t(toggle_key), callback_data=f"textdocqa:rag:{toggle_action}")],
            [InlineKeyboardButton(self.t("text_doc_rag_button_list"), callback_data="textdocqa:rag:list")],
            [InlineKeyboardButton(self.t("text_doc_rag_button_close"), callback_data="textdocqa:rag:close")],
        ])

    def _load_json_file(self, path: Path) -> Dict:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _coerce_file_content(self, file_content: Any) -> bytes:
        if isinstance(file_content, bytes):
            return file_content
        if isinstance(file_content, bytearray):
            return bytes(file_content)
        if isinstance(file_content, str):
            return file_content.encode("utf-8")
        raise AnythingLLMError(f"Unsupported file_content type: {type(file_content).__name__}")

    def _coerce_rag_enabled(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on", "enable", "enabled"}
        return bool(value)

    def _document_summary(self, document: Dict) -> str:
        details = []
        if document.get("wordCount") is not None:
            details.append(f"{document['wordCount']} words")
        if document.get("token_count_estimate") is not None:
            details.append(f"{document['token_count_estimate']} estimated tokens")
        if document.get("description") and document["description"] != "Unknown":
            details.append(str(document["description"]))
        return ", ".join(details) or "Stored in AnythingLLM"

    def _strip_document_id(self, query: str, doc_id: str) -> str:
        query = query.strip()
        if query.startswith(doc_id):
            return query[len(doc_id):].strip()
        return query

    async def _send_direct_result(self, update, response: Dict) -> None:
        if update is None:
            logger.info("Document processing result: %s", response)
            return
        from ..utils import handle_direct_result
        await handle_direct_result(self.config, update, response)

    def _direct_text(self, value: str) -> Dict:
        return {
            "direct_result": {
                "kind": "text",
                "format": "markdown",
                "value": value,
            }
        }
