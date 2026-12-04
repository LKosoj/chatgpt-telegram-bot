import datetime
import io
import json
import logging
import sys
from typing import Any, Dict, List

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from ...i18n import localized_text
from ...utils import (
    get_reply_to_message_id,
    get_thread_id,
    message_text,
    render_markdown_message_entities,
    send_long_response_as_file,
    should_send_text_as_file,
    split_into_chunks,
)
from .client import HindsightError, LESSON_KIND, format_recall_results

logger = logging.getLogger("bot.plugins.hindsight_memory")

# Human-readable memory report (/memory report): kind display order and titles.
HINDSIGHT_MEMORY_REPORT_KIND_ORDER = ("profile", "project", "tool", "mistake", "general", LESSON_KIND)
HINDSIGHT_MEMORY_REPORT_KIND_TITLES = {
    "profile": "Profile",
    "project": "Projects",
    "tool": "Tools",
    "mistake": "Mistakes",
    "general": "General",
    LESSON_KIND: "Lessons",
}
HINDSIGHT_MEMORY_REPORT_WITHHELD_TEXT = "[withheld: looked like sensitive content]"


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default


class HindsightUIMixin:
    def _ui_language(self, explicit_lang: str | None = None) -> str:
        if explicit_lang:
            return str(explicit_lang)
        cfg = getattr(self, "config", None)
        if isinstance(cfg, dict) and cfg.get("bot_language"):
            return str(cfg["bot_language"])
        get_lang = getattr(self, "get_bot_language", None)
        if callable(get_lang):
            return str(get_lang())
        return "en"

    def _ui_text(self, key: str, lang: str | None = None, **kwargs: Any) -> str:
        text = localized_text(key, self._ui_language(lang))
        if kwargs:
            return text.format(**kwargs)
        return text

    def get_commands(self) -> List[Dict]:
        return [
            {
                "command": "memory",
                "description": self._ui_text("memory_command_description"),
                "handler": self.handle_memory_command,
                "handler_kwargs": {},
                "add_to_menu": True,
            },
            {
                "callback_query_handler": self.handle_memory_callback,
                "callback_pattern": "^memory:",
                "handler_kwargs": {},
                "add_to_menu": False,
            },
        ]

    @staticmethod
    async def _safe_edit_message_text(query, text: str, **kwargs) -> None:
        try:
            await query.edit_message_text(text, **kwargs)
        except BadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return
            raise

    async def handle_memory_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.effective_message
        user_id = update.effective_user.id if update.effective_user else None
        if not message or not user_id:
            return
        helper = getattr(self, "openai", None)
        if not self.is_active:
            await message.reply_text(self._ui_text("memory_not_configured"))
            return

        msg_text_fn = _pkg_attr("message_text", message_text)
        args_text = msg_text_fn(message).strip()
        action, _, rest = args_text.partition(" ")
        action = action.lower()
        if action == "search" and rest.strip():
            await self._send_memory_search(message, helper, user_id, rest.strip())
            return
        if action == "export":
            await self._send_memory_export(message, helper, user_id)
            return
        if action == "report":
            await self._send_memory_report(update, user_id)
            return
        if action == "candidates":
            rows = await self._candidate_documents(user_id)
            await message.reply_text(
                self._memory_candidates_text(rows),
                reply_markup=self._memory_candidates_menu(rows),
                parse_mode=None,
            )
            return
        if action == "clear":
            await message.reply_text(
                self._ui_text("memory_clear_confirm_prompt"),
                reply_markup=InlineKeyboardMarkup([
                    [InlineKeyboardButton(self._ui_text("memory_btn_clear_confirm"), callback_data="memory:clear_confirm")],
                    [InlineKeyboardButton(self._ui_text("memory_btn_cancel"), callback_data="memory:status")],
                ]),
            )
            return
        await message.reply_text(
            await self._memory_status_text(helper, user_id),
            reply_markup=self._memory_menu(),
            parse_mode="Markdown",
        )

    async def handle_memory_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        user_id = update.effective_user.id if update.effective_user else None
        helper = getattr(self, "openai", None)
        if not query or not user_id:
            return
        try:
            await query.answer()
        except TelegramError as exc:
            logger.debug("Ignoring Telegram error on memory callback answer: %s", exc)

        action = str(query.data or "memory:status").split(":", 1)[1]
        try:
            if not self.is_active:
                await self._safe_edit_message_text(query, self._ui_text("memory_not_configured"))
                return
            if action == "close":
                delete_fn = getattr(query.message, "delete", None)
                if callable(delete_fn):
                    try:
                        await delete_fn()
                    except TelegramError as exc:
                        logger.debug("Ignoring Telegram error deleting memory menu message: %s", exc)
                return
            if action == "export":
                await self._send_memory_export(query.message, helper, user_id)
                return
            if action == "report":
                await self._send_memory_report(update, user_id)
                return
            if action == "candidates":
                rows = await self._candidate_documents(user_id)
                await self._safe_edit_message_text(
                    query,
                    self._memory_candidates_text(rows),
                    reply_markup=self._memory_candidates_menu(rows),
                    parse_mode=None,
                )
                return
            if action.startswith("candidate:"):
                document_id = self._callback_id(action)
                row = await self._candidate_document(user_id, document_id)
                await self._safe_edit_message_text(
                    query,
                    self._memory_candidate_detail_text(row),
                    reply_markup=(
                        self._memory_candidate_detail_menu(document_id)
                        if row
                        else self._memory_candidates_menu([])
                    ),
                    parse_mode=None,
                )
                return
            if action.startswith("approve:"):
                document_id = self._callback_id(action)
                text = await self._approve_candidate_document(user_id, document_id)
                rows = await self._candidate_documents(user_id)
                await self._safe_edit_message_text(
                    query,
                    text,
                    reply_markup=self._memory_candidates_menu(rows),
                    parse_mode=None,
                )
                return
            if action.startswith("discard:"):
                document_id = self._callback_id(action)
                text = await self._discard_candidate_document(user_id, document_id)
                rows = await self._candidate_documents(user_id)
                await self._safe_edit_message_text(
                    query,
                    text,
                    reply_markup=self._memory_candidates_menu(rows),
                    parse_mode=None,
                )
                return
            if action == "clear":
                await self._safe_edit_message_text(
                    query,
                    self._ui_text("memory_clear_confirm_prompt"),
                    reply_markup=InlineKeyboardMarkup([
                        [InlineKeyboardButton(self._ui_text("memory_btn_clear_confirm"), callback_data="memory:clear_confirm")],
                        [InlineKeyboardButton(self._ui_text("memory_btn_cancel"), callback_data="memory:status")],
                    ]),
                )
                return
            if action == "clear_confirm":
                try:
                    await self._clear_memory(helper, user_id)
                except Exception as exc:
                    logger.warning("Hindsight memory clear failed for user_id=%s: %s", user_id, exc)
                    await self._safe_edit_message_text(
                        query,
                        self._ui_text("memory_clear_failed", error=exc),
                        reply_markup=self._memory_menu(),
                        parse_mode=None,
                    )
                    return
                await self._safe_edit_message_text(
                    query,
                    await self._memory_status_text(helper, user_id),
                    reply_markup=self._memory_menu(),
                    parse_mode="Markdown",
                )
                return
            await self._safe_edit_message_text(
                query,
                await self._memory_status_text(helper, user_id),
                reply_markup=self._memory_menu(),
                parse_mode="Markdown",
            )
        except (HindsightError, httpx.HTTPError, TelegramError) as exc:
            logger.warning(
                "Hindsight memory callback action=%s failed for user_id=%s: %s",
                action, user_id, exc,
            )
            try:
                await self._safe_edit_message_text(
                    query,
                    self._ui_text("memory_action_failed", error=exc),
                    reply_markup=self._memory_menu(),
                    parse_mode=None,
                )
            except TelegramError as edit_exc:
                logger.debug("Failed to show memory callback error message: %s", edit_exc)

    def _memory_menu(self, lang: str | None = None) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton(self._ui_text("memory_btn_refresh", lang), callback_data="memory:status"),
                InlineKeyboardButton(self._ui_text("memory_btn_export", lang), callback_data="memory:export"),
            ],
            [InlineKeyboardButton(self._ui_text("memory_btn_report", lang), callback_data="memory:report")],
            [InlineKeyboardButton(self._ui_text("memory_btn_candidates", lang), callback_data="memory:candidates")],
            [InlineKeyboardButton(self._ui_text("memory_btn_clear", lang), callback_data="memory:clear")],
            [InlineKeyboardButton(self._ui_text("memory_btn_close", lang), callback_data="memory:close")],
        ])

    async def _memory_status_text(self, helper, user_id: int, lang: str | None = None) -> str:
        bank_id = self.bank_id_for(user_id)
        count_text = await self._memory_count_text(bank_id)
        candidate_count = await self._candidate_count(user_id)
        return (
            f"{self._ui_text('memory_menu_title', lang)}\n"
            f"{self._ui_text('memory_status_bank', lang, bank_id=bank_id)}\n"
            f"{self._ui_text('memory_status_memories', lang, count=count_text)}\n"
            f"{self._ui_text('memory_status_pending_candidates', lang, count=candidate_count)}\n\n"
            f"{self._ui_text('memory_status_commands_header', lang)}\n"
            "`/memory search <query>`\n"
            "`/memory candidates`\n"
            "`/memory export`\n"
            "`/memory report`\n"
            "`/memory clear`"
        )

    @staticmethod
    def _callback_id(action: str) -> int | None:
        raw = action.split(":", 1)[1] if ":" in action else ""
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    def _memory_candidates_text(self, rows: list[dict[str, Any]], lang: str | None = None) -> str:
        if not rows:
            return self._ui_text("memory_candidates_empty", lang)
        lines = [self._ui_text("memory_candidates_header", lang)]
        for row in rows:
            preview = str(row.get("content") or "").replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:120] + "..."
            lines.append(
                f"{row['id']}. {row.get('path')} v{row.get('version')} "
                f"({row.get('kind')}): {preview}"
            )
        return "\n".join(lines)

    def _memory_candidate_detail_text(self, row: dict[str, Any] | None, lang: str | None = None) -> str:
        if not row:
            return self._ui_text("memory_candidate_not_found", lang)
        content = str(row.get("content") or "")
        if len(content) > 3000:
            content = content[:3000] + f"\n...[truncated {len(content) - 3000} chars]"
        return (
            f"Memory candidate {row['id']}\n"
            f"Path: {row.get('path')}\n"
            f"Kind: {row.get('kind')}\n"
            f"Version: {row.get('version')}\n\n"
            f"{content}"
        )

    def _memory_candidates_menu(self, rows: list[dict[str, Any]], lang: str | None = None) -> InlineKeyboardMarkup:
        buttons = [
            [InlineKeyboardButton(str(row["path"])[:48], callback_data=f"memory:candidate:{row['id']}")]
            for row in rows[:10]
        ]
        buttons.append([InlineKeyboardButton(self._ui_text("memory_btn_refresh", lang), callback_data="memory:candidates")])
        buttons.append([InlineKeyboardButton(self._ui_text("memory_btn_back", lang), callback_data="memory:status")])
        return InlineKeyboardMarkup(buttons)

    def _memory_candidate_detail_menu(self, document_id: int | None, lang: str | None = None) -> InlineKeyboardMarkup:
        if document_id is None:
            return InlineKeyboardMarkup([[InlineKeyboardButton(self._ui_text("memory_btn_back", lang), callback_data="memory:candidates")]])
        return InlineKeyboardMarkup([
            [
                InlineKeyboardButton(self._ui_text("memory_btn_approve", lang), callback_data=f"memory:approve:{document_id}"),
                InlineKeyboardButton(self._ui_text("memory_btn_discard", lang), callback_data=f"memory:discard:{document_id}"),
            ],
            [InlineKeyboardButton(self._ui_text("memory_btn_back", lang), callback_data="memory:candidates")],
        ])

    async def _approve_candidate_document(self, user_id: int, document_id: int | None) -> str:
        if self.db_handle is None or document_id is None:
            return self._ui_text("memory_candidate_not_found")

        async with self._memory_user_lock(user_id):
            row = await self._db_run_sync(
                self._load_candidate_for_approval_sync, user_id, document_id,
            )
            if not row:
                return self._ui_text("memory_candidate_not_found")
            try:
                retained = await self._retain_memory_document(user_id, row)
            except Exception as exc:
                return f"Approve failed: {exc}"
            if retained != 1:
                return "Approve failed: memory document was not retained."
            changed = await self._db_run_sync(
                self._finalize_candidate_approval_sync,
                user_id,
                int(row["id"]),
                str(row["path"]),
            )
            if not changed:
                return self._ui_text("memory_candidate_not_found")
            return self._ui_text("memory_candidate_approved", id=row["id"])

    async def _discard_candidate_document(self, user_id: int, document_id: int | None) -> str:
        if self.db_handle is None or document_id is None:
            return self._ui_text("memory_candidate_not_found")
        async with self._memory_user_lock(user_id):
            changed = await self._db_run_sync(
                self._discard_candidate_sync, user_id, document_id,
            )
        if not changed:
            return self._ui_text("memory_candidate_not_found")
        return self._ui_text("memory_candidate_discarded", id=document_id)

    async def _send_memory_search(self, message, helper, user_id: int, query: str) -> None:
        bank_id = self.bank_id_for(user_id)
        try:
            assert self.client is not None
            data = await self.client.recall(
                bank_id,
                self._truncate_query_for_recall(query),
                budget=self.config.get('hindsight_recall_budget', 'mid'),
                max_tokens=int(self.config.get('hindsight_recall_max_tokens', 4096)),
                memory_types=self.memory_types,
            )
            data = self._filter_recall_data(data)
            summary = format_recall_results(data) or self._ui_text("memory_search_empty")
        except Exception as exc:
            summary = self._ui_text("memory_search_failed", error=exc)
        await message.reply_text(summary, parse_mode=None)

    async def _send_memory_export(self, message, helper, user_id: int) -> None:
        bank_id = self.bank_id_for(user_id)
        try:
            assert self.client is not None
            data = await self.client.list_memories(bank_id, limit=1000, offset=0)
            payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            file_obj = io.BytesIO(payload)
            file_obj.name = f"hindsight_{bank_id}.json"
            await message.reply_document(
                document=file_obj,
                filename=file_obj.name,
                caption=self._ui_text("memory_export_caption", bank_id=bank_id),
            )
        except Exception as exc:
            await message.reply_text(self._ui_text("memory_export_failed", error=exc))

    def _sanitize_memory_report_text(self, text: str, *, context: str) -> str:
        """Defense-in-depth PII filter for the report: the write-time filter
        already screens saved content, but the export path must not blindly
        trust it. Redacts inline and withholds the whole item if anything
        looked sensitive."""
        redacted, redaction_count = self._redact_text(text)
        if redaction_count or self._looks_sensitive_memory(text):
            logger.warning("Hindsight memory report withheld sensitive content: %s", context)
            return HINDSIGHT_MEMORY_REPORT_WITHHELD_TEXT
        return redacted

    def _render_memory_report_document(self, doc: dict[str, Any]) -> str:
        path = doc.get("path")
        version = doc.get("version")
        date = str(doc.get("approved_at") or doc.get("created_at") or "")[:10] or "unknown date"
        content = self._sanitize_memory_report_text(
            str(doc.get("content") or ""),
            context=f"path={path} kind={doc.get('kind')}",
        )
        return f"### {path} (v{version}, {date})\n{content}"

    @staticmethod
    def _extract_memory_report_items(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            return []
        for key in ("items", "memories", "results", "data"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []

    async def _render_memory_report_items_section(self, bank_id: str) -> list[str]:
        try:
            assert self.client is not None
            data = await self.client.list_memories(bank_id, limit=1000, offset=0)
        except Exception as exc:
            logger.warning("Hindsight memory report failed to list memories bank_id=%s: %s", bank_id, exc)
            return ["Individual memories are currently unavailable."]

        items = self._extract_memory_report_items(data)
        lines = []
        for index, item in enumerate(items, start=1):
            text = str(item.get("text") or item.get("content") or "").strip()
            if not text:
                continue
            safe_text = self._sanitize_memory_report_text(text, context=f"list_memories item#{index}")
            lines.append(f"- {safe_text}")
        return lines or ["No individual memories found."]

    async def _render_memory_report_markdown(self, user_id: int) -> str:
        bank_id = self.bank_id_for(user_id)
        generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        lines = [
            "# Hindsight memory report",
            f"Bank: `{bank_id}`",
            f"Generated: `{generated_at}`",
            "",
        ]

        candidate_count = await self._candidate_count(user_id)
        if candidate_count > 0:
            lines.append(f"Pending review candidates: `{candidate_count}`")
            lines.append("")

        documents = await self._fetch_export_documents(user_id)
        if not documents:
            lines.append("No approved memory documents yet.")
            lines.append("")
        else:
            grouped: dict[str, list[dict[str, Any]]] = {}
            for doc in documents:
                grouped.setdefault(str(doc.get("kind")), []).append(doc)
            for kind in HINDSIGHT_MEMORY_REPORT_KIND_ORDER:
                docs = grouped.get(kind)
                if not docs:
                    continue
                lines.append(f"## {HINDSIGHT_MEMORY_REPORT_KIND_TITLES.get(kind, kind)}")
                lines.append("")
                for doc in docs:
                    lines.append(self._render_memory_report_document(doc))
                    lines.append("")

        lines.append("## Individual memories")
        lines.append("")
        lines.extend(await self._render_memory_report_items_section(bank_id))

        return "\n".join(lines).rstrip() + "\n"

    async def _send_memory_report(self, update: Update, user_id: int) -> None:
        text = await self._render_memory_report_markdown(user_id)
        split_fn = _pkg_attr("split_into_chunks", split_into_chunks)
        should_file_fn = _pkg_attr("should_send_text_as_file", should_send_text_as_file)
        send_file_fn = _pkg_attr("send_long_response_as_file", send_long_response_as_file)
        render_entities_fn = _pkg_attr("render_markdown_message_entities", render_markdown_message_entities)
        thread_id_fn = _pkg_attr("get_thread_id", get_thread_id)
        reply_to_fn = _pkg_attr("get_reply_to_message_id", get_reply_to_message_id)

        chunks = split_fn(text)
        # self.openai.config has no "enable_quoting" (it lives in telegram_config
        # only) — send_long_response_as_file/get_reply_to_message_id require it.
        config = dict(getattr(self.openai, "config", None) or {})
        config.setdefault("enable_quoting", True)

        if should_file_fn(text, chunks):
            await send_file_fn(config, update, text, f"hindsight-memory-{user_id}")
            return

        message = update.effective_message
        assert message is not None
        for index, (chunk_text, entities) in enumerate(render_entities_fn(text)):
            try:
                await message.reply_text(
                    message_thread_id=thread_id_fn(update),
                    reply_to_message_id=reply_to_fn(config, update) if index == 0 else None,
                    text=chunk_text,
                    parse_mode=None,
                    entities=entities,
                )
            except Exception:
                await message.reply_text(
                    message_thread_id=thread_id_fn(update),
                    reply_to_message_id=reply_to_fn(config, update) if index == 0 else None,
                    text=chunk_text,
                )

    async def _clear_memory(self, helper, user_id: int) -> None:
        bank_id = self.bank_id_for(user_id)
        assert self.client is not None
        async with self._memory_user_lock(user_id):
            await self.client.clear_bank(bank_id)
            # Drop (not flush!) any turns buffered before this clear request
            # only after the remote clear succeeds, preventing split-brain
            # where local state is wiped while remote memories remain intact.
            self._discard_user_turn_buffers_locked(user_id)
            if self.db_handle is not None:
                await self._db_run_sync(self._clear_local_memory_sync, user_id)

    async def _memory_count_text(self, bank_id: str) -> str:
        try:
            assert self.client is not None
            stats = await self.client.stats(bank_id)
            count = self._stats_memory_count(stats)
            if count is not None:
                return str(count)
        except Exception:
            pass

        try:
            assert self.client is not None
            data = await self.client.list_memories(bank_id, limit=1000, offset=0)
            count = self._stats_memory_count(data)
            if count is not None:
                return str(count)
        except Exception:
            return "unknown"
        return "unknown"

    @staticmethod
    def _stats_memory_count(stats: Dict[str, Any]) -> int | None:
        candidates = [
            stats.get("memory_count"),
            stats.get("memories_count"),
            stats.get("total_memories"),
            stats.get("count"),
        ]
        memories = stats.get("memories")
        if isinstance(memories, dict):
            candidates.extend([
                memories.get("count"),
                memories.get("total"),
            ])
        for nested_key in ("memory", "stats", "summary", "pagination", "meta"):
            nested = stats.get(nested_key)
            if isinstance(nested, dict):
                candidates.extend([
                    nested.get("memory_count"),
                    nested.get("memories_count"),
                    nested.get("total_memories"),
                    nested.get("count"),
                    nested.get("total"),
                ])
        for value in candidates:
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
        for list_key in ("items", "memories", "results", "data"):
            value = stats.get(list_key)
            if isinstance(value, list):
                return len(value)
        return None
