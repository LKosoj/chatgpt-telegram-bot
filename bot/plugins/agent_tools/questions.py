from __future__ import annotations

import inspect
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from ...messengers import Button, Context, Keyboard, Update, UploadFile
from ...utils import compute_session_scope_key


class _QuestionsMixin:
    """Interactive Telegram user clarification questions, pending DB state, and callbacks."""

    # Предоставляют класс плагина и другие его части:
    _mem_pending_questions: Any
    _preserve_plan_on_next_request_start: Any
    db: Any
    db_handle: Any
    openai: Any
    plugin_id: Any
    t: Any

    @staticmethod
    async def _clear_question_markup(bot, chat_id: int, message_id: int) -> None:
        try:
            await bot.edit_message_reply_markup(
                chat_id=chat_id,
                message_id=message_id,
                reply_markup=None,
            )
        except Exception:
            logging.debug(
                "Failed to clear ask_telegram_user inline markup for chat %s message %s",
                chat_id, message_id, exc_info=True,
            )


    def _db_prune_closed_questions(self, cutoff_timestamp: int) -> int:
        try:
            with self.db.get_connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM agent_pending_questions WHERE status IN ('answered', 'cancelled') AND updated_at < ?",
                    (int(cutoff_timestamp),),
                )
                return int(cursor.rowcount or 0)
        except Exception as e:
            logging.error(f"Error pruning closed agent pending questions: {e}", exc_info=True)
            raise


    @staticmethod
    def _deserialize_pending_row(row: Dict[str, Any]) -> Dict[str, Any]:
        try:
            options = json.loads(row.get("options_json") or "[]")
            if not isinstance(options, list):
                options = []
        except Exception:
            options = []
        try:
            selected_raw = json.loads(row.get("selected_json") or "[]")
            selected_indices = {int(i) for i in selected_raw} if isinstance(selected_raw, list) else set()
        except Exception:
            selected_indices = set()
        payload = None
        payload_json = row.get("payload_json")
        if payload_json:
            try:
                decoded = json.loads(payload_json)
                if isinstance(decoded, dict):
                    payload = decoded
            except Exception:
                payload = None
        return {
            "question_id": row["question_id"],
            "chat_id": int(row["chat_id"]),
            "user_id": int(row["user_id"]) if row.get("user_id") is not None else None,
            "session_id": row.get("session_id"),
            "kind": row.get("kind") or "question",
            "question": row.get("question") or "",
            "options": options,
            "multi_select": bool(row.get("multi_select")),
            "selected_indices": selected_indices,
            "allow_free_text": bool(row.get("allow_free_text", True)),
            "message_id": int(row["message_id"]) if row.get("message_id") is not None else None,
            "payload": payload,
            "status": row.get("status") or "waiting",
            "answer": row.get("answer"),
            "created_at": int(row.get("created_at") or 0),
            "updated_at": int(row.get("updated_at") or 0),
        }

    async def _pq_insert(self, record: Dict[str, Any]) -> None:
        now = int(record.get("created_at") or time.time())
        updated_at = int(record.get("updated_at") or now)
        options_json = json.dumps(record.get("options") or [], ensure_ascii=False)
        selected_json = json.dumps(sorted(record.get("selected_indices") or set()))
        payload = record.get("payload")
        payload_json = json.dumps(payload, ensure_ascii=False, default=str) if payload is not None else None
        if self.db_handle is not None:
            await self.db_handle.execute(
                """
                INSERT INTO agent_pending_questions (
                    question_id, chat_id, user_id, session_id, kind, question,
                    options_json, multi_select, selected_json, allow_free_text,
                    message_id, payload_json, status, answer, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["question_id"],
                    int(record["chat_id"]),
                    record.get("user_id"),
                    record.get("session_id"),
                    record.get("kind") or "question",
                    record["question"],
                    options_json,
                    1 if record.get("multi_select") else 0,
                    selected_json,
                    1 if record.get("allow_free_text", True) else 0,
                    record.get("message_id"),
                    payload_json,
                    record.get("status") or "waiting",
                    record.get("answer"),
                    now,
                    updated_at,
                ),
            )
            return
        self._mem_pending_questions[record["question_id"]] = {
            "question_id": record["question_id"],
            "chat_id": int(record["chat_id"]),
            "user_id": record.get("user_id"),
            "session_id": record.get("session_id"),
            "kind": record.get("kind") or "question",
            "question": record["question"],
            "options_json": options_json,
            "multi_select": 1 if record.get("multi_select") else 0,
            "selected_json": selected_json,
            "allow_free_text": 1 if record.get("allow_free_text", True) else 0,
            "message_id": record.get("message_id"),
            "payload_json": payload_json,
            "status": record.get("status") or "waiting",
            "answer": record.get("answer"),
            "created_at": now,
            "updated_at": updated_at,
        }

    async def _pq_get(self, question_id: str) -> Optional[Dict[str, Any]]:
        if self.db_handle is not None:
            row = await self.db_handle.fetch_one(
                "SELECT * FROM agent_pending_questions WHERE question_id = ?",
                (question_id,),
            )
            return self._deserialize_pending_row(row) if row else None
        row = self._mem_pending_questions.get(question_id)
        return self._deserialize_pending_row(row) if row else None

    async def _pq_list_waiting(
        self,
        chat_id: int,
        *,
        user_id: int | None = None,
        session_id: str | None = None,
        kind: str | None = None,
        filter_session: bool = False,
        match_null_session: bool = False,
    ) -> List[Dict[str, Any]]:
        if self.db_handle is not None:
            clauses = ["chat_id = ?", "status = 'waiting'"]
            params: List[Any] = [int(chat_id)]
            if user_id is not None:
                clauses.append("(user_id = ? OR user_id IS NULL)")
                params.append(int(user_id))
            if kind is not None:
                clauses.append("kind = ?")
                params.append(kind)
            if filter_session:
                if session_id is not None:
                    if match_null_session:
                        clauses.append("(session_id = ? OR session_id IS NULL)")
                    else:
                        clauses.append("session_id = ?")
                    params.append(session_id)
                else:
                    clauses.append("session_id IS NULL")
            sql = (
                "SELECT * FROM agent_pending_questions WHERE "
                + " AND ".join(clauses)
                + " ORDER BY created_at DESC"
            )
            rows = await self.db_handle.fetch_all(sql, tuple(params))
            return [self._deserialize_pending_row(row) for row in rows]

        matches: List[Dict[str, Any]] = []
        for row in self._mem_pending_questions.values():
            if int(row["chat_id"]) != int(chat_id) or row.get("status") != "waiting":
                continue
            if user_id is not None and row.get("user_id") is not None and int(row["user_id"]) != int(user_id):
                continue
            if kind is not None and (row.get("kind") or "question") != kind:
                continue
            if filter_session:
                row_sid = row.get("session_id")
                if session_id is not None:
                    if match_null_session:
                        if row_sid is not None and row_sid != session_id:
                            continue
                    elif row_sid != session_id:
                        continue
                elif row_sid is not None:
                    continue
            matches.append(self._deserialize_pending_row(row))
        matches.sort(key=lambda r: r["created_at"], reverse=True)
        return matches

    async def _pq_has_waiting_question(
        self,
        chat_id: int,
        *,
        user_id: int | None = None,
        session_id: str | None = None,
    ) -> bool:
        rows = await self._pq_list_waiting(
            chat_id,
            user_id=user_id,
            session_id=session_id,
            kind="question",
            filter_session=True,
            match_null_session=True,
        )
        return bool(rows)

    async def _pq_toggle_selected(self, question_id: str, index: int) -> Optional[set[int]]:
        now = int(time.time())
        if self.db_handle is not None:
            async with self.db_handle.transaction() as tx:
                row = await tx.fetch_one(
                    "SELECT status, selected_json FROM agent_pending_questions WHERE question_id = ?",
                    (question_id,),
                )
                if not row or row.get("status") != "waiting":
                    return None
                try:
                    raw = json.loads(row.get("selected_json") or "[]")
                    selected = {int(i) for i in raw} if isinstance(raw, list) else set()
                except Exception:
                    selected = set()
                if index in selected:
                    selected.discard(index)
                else:
                    selected.add(index)
                selected_json = json.dumps(sorted(selected))
                await tx.execute(
                    "UPDATE agent_pending_questions SET selected_json = ?, updated_at = ? "
                    "WHERE question_id = ? AND status = 'waiting'",
                    (selected_json, now, question_id),
                )
            return selected
        row = self._mem_pending_questions.get(question_id)
        if not row or row.get("status") != "waiting":
            return None
        try:
            raw = json.loads(row.get("selected_json") or "[]")
            selected = {int(i) for i in raw} if isinstance(raw, list) else set()
        except Exception:
            selected = set()
        if index in selected:
            selected.discard(index)
        else:
            selected.add(index)
        row["selected_json"] = json.dumps(sorted(selected))
        row["updated_at"] = now
        return selected

    async def _pq_transition_status(
        self,
        question_id: str,
        new_status: str,
        *,
        answer: str | None = None,
    ) -> Optional[Dict[str, Any]]:
        now = int(time.time())
        if self.db_handle is not None:
            async with self.db_handle.transaction() as tx:
                row = await tx.fetch_one(
                    "SELECT * FROM agent_pending_questions WHERE question_id = ?",
                    (question_id,),
                )
                if not row or row.get("status") != "waiting":
                    return None
                await tx.execute(
                    "UPDATE agent_pending_questions SET status = ?, answer = ?, updated_at = ? "
                    "WHERE question_id = ? AND status = 'waiting'",
                    (new_status, answer, now, question_id),
                )
            record = self._deserialize_pending_row(row)
            record["status"] = new_status
            record["answer"] = answer
            record["updated_at"] = now
            return record
        row = self._mem_pending_questions.get(question_id)
        if not row or row.get("status") != "waiting":
            return None
        row["status"] = new_status
        row["answer"] = answer
        row["updated_at"] = now
        return self._deserialize_pending_row(row)

    async def _resolve_waiting_questions_on_turn(
        self,
        chat_id: int,
        *,
        user_id: int | None = None,
        session_id: str | None = None,
    ) -> None:
        rows = await self._pq_list_waiting(
            chat_id,
            user_id=user_id,
            session_id=session_id,
            kind="question",
            filter_session=True,
            match_null_session=True,
        )
        if not rows:
            return
        bot = getattr(getattr(self, "openai", None), "bot", None)
        for row in rows:
            transitioned = await self._pq_transition_status(row["question_id"], "answered")
            if transitioned and bot and transitioned.get("message_id") is not None:
                await self._clear_question_markup(bot, transitioned["chat_id"], transitioned["message_id"])

    async def _cancel_waiting_questions_for_reset(
        self,
        chat_id: int,
        *,
        session_id: str | None = None,
        match_null_session: bool = True,
    ) -> None:
        rows = await self._pq_list_waiting(
            chat_id,
            session_id=session_id,
            filter_session=(session_id is not None),
            match_null_session=match_null_session,
        )
        if not rows:
            return
        bot = getattr(getattr(self, "openai", None), "bot", None)
        for row in rows:
            transitioned = await self._pq_transition_status(row["question_id"], "cancelled")
            if transitioned and bot and transitioned.get("message_id") is not None:
                await self._clear_question_markup(bot, transitioned["chat_id"], transitioned["message_id"])

    async def _supersede_waiting_questions(
        self,
        bot,
        chat_id: int,
        *,
        user_id: int | None = None,
        session_id: str | None = None,
    ) -> None:
        rows = await self._pq_list_waiting(
            chat_id,
            user_id=user_id,
            session_id=session_id,
            kind="question",
            filter_session=True,
            match_null_session=False,
        )
        for row in rows:
            transitioned = await self._pq_transition_status(row["question_id"], "cancelled")
            if transitioned and bot and transitioned.get("message_id") is not None:
                await self._clear_question_markup(bot, transitioned["chat_id"], transitioned["message_id"])

    async def _ask_telegram_user(self, helper, **kwargs) -> Dict:
        question = str(kwargs.get("question") or "").strip()
        if not question:
            return {"success": False, "error": self.t("agent_tools_question_required")}

        chat_id = kwargs.get("chat_id")
        if chat_id is None:
            return {"success": False, "error": self.t("agent_tools_chat_id_required_for_telegram")}
        chat_id = int(chat_id)

        bot = getattr(helper, "bot", None) or getattr(getattr(self, "openai", None), "bot", None)
        if not bot:
            return {"success": False, "error": self.t("agent_tools_bot_not_configured")}

        options = self._normalize_options(kwargs.get("options") or [])
        multi_select = bool(kwargs.get("multi_select", False)) if options else False
        allow_free_text = False if multi_select else bool(kwargs.get("allow_free_text", True))
        user_id = self._normalize_optional_int(kwargs.get("user_id"))
        raw_session_id = kwargs.get("session_id")
        session_id = str(raw_session_id) if raw_session_id is not None else None
        kind = str(kwargs.get("kind") or "question").strip() or "question"
        payload = kwargs.get("payload")
        if payload is not None and not isinstance(payload, dict):
            payload = None

        if kind == "question":
            await self._supersede_waiting_questions(
                bot, chat_id, user_id=user_id, session_id=session_id,
            )

        question_id = f"q{uuid.uuid4().hex[:12]}"
        markup = self._question_markup(question_id, options, allow_free_text, multi_select=multi_select)
        document = kwargs.get("document")
        if document is not None:
            sent_message = await bot.send_document(
                chat_id=chat_id,
                document=UploadFile(document, filename="skill-operation.txt"),
                caption=question,
                reply_markup=markup,
            )
        else:
            sent_message = await bot.send_message(chat_id=chat_id, text=question, reply_markup=markup)

        message_id = getattr(sent_message, "message_id", None)
        now = int(time.time())
        await self._pq_insert({
            "question_id": question_id,
            "chat_id": chat_id,
            "user_id": user_id,
            "session_id": session_id,
            "kind": kind,
            "question": question,
            "options": options,
            "multi_select": multi_select,
            "selected_indices": set(),
            "allow_free_text": allow_free_text,
            "message_id": int(message_id) if message_id is not None else None,
            "payload": payload,
            "status": "waiting",
            "answer": None,
            "created_at": now,
            "updated_at": now,
        })

        return {
            "success": True,
            "pending": True,
            "question_id": question_id,
            "direct_result": {
                "kind": "already_delivered",
                "question_id": question_id,
                "question": question,
                "history_result": {
                    "status": "waiting_for_user_confirmation" if kind == "skill_confirm" else "waiting_for_user_answer",
                    "question_id": question_id,
                    "question": question,
                    "options": options,
                },
            },
        }

    def _normalize_options(self, options: Any) -> List[str]:
        normalized: List[str] = []
        for option in options if isinstance(options, list) else []:
            text = str(option or "").strip()
            if text and text not in normalized:
                normalized.append(text)
            if len(normalized) >= 6:
                break
        return normalized

    @staticmethod
    def _normalize_optional_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _question_markup(
        self,
        question_id: str,
        options: List[str],
        allow_free_text: bool,
        *,
        multi_select: bool = False,
        selected_indices: set | None = None,
    ) -> Keyboard | None:
        selected = selected_indices or set()
        rows = []
        for index, option in enumerate(options):
            label = option
            if multi_select:
                label = f"✅ {option}" if index in selected else f"☐ {option}"
            rows.append(
                [Button(label, callback_data=f"agentask:{question_id}:{index}")]
            )
        if multi_select and options:
            rows.append([Button("Confirm", callback_data=f"agentask:{question_id}:confirm")])
        elif allow_free_text and options:
            rows.append([Button("Reply with text", callback_data=f"agentask:{question_id}:text")])
        return Keyboard(rows) if rows else None

    async def _dispatch_callback_turn(
        self,
        update: Update,
        context: Context,
        text: str,
        *,
        chat_id: int | None = None,
        user_id: int | None = None,
        session_id: str | None = None,
    ) -> bool:
        dispatcher = getattr(getattr(self, "openai", None), "dispatch_callback_turn", None)
        if not callable(dispatcher):
            return False

        def _mark_preserve() -> None:
            if chat_id is not None:
                scope = compute_session_scope_key(chat_id, user_id, session_id)
                self._preserve_plan_on_next_request_start.add(scope)

        supports_on_turn_start = False
        try:
            supports_on_turn_start = "on_turn_start" in inspect.signature(dispatcher).parameters
        except (TypeError, ValueError):
            supports_on_turn_start = False

        if supports_on_turn_start:
            call_kwargs: Dict[str, Any] = {
                "session_id": session_id,
                "on_turn_start": _mark_preserve,
            }
        else:
            _mark_preserve()
            call_kwargs = {"session_id": session_id}

        app = getattr(context, "application", None)
        if app is not None and callable(getattr(app, "create_task", None)):
            coro = dispatcher(update, context, text, **call_kwargs)
            try:
                app.create_task(coro, update=update)
            except TypeError:
                app.create_task(coro)
        else:
            await dispatcher(update, context, text, **call_kwargs)
        return True

    async def _send_callback_notice(self, query, chat_id: int, text: str) -> None:
        message = getattr(query, "message", None)
        reply_text = getattr(message, "reply_text", None) if message is not None else None
        if callable(reply_text):
            try:
                await reply_text(text)
                return
            except Exception:
                logging.debug("Failed to reply with callback notice", exc_info=True)
        bot = getattr(getattr(self, "openai", None), "bot", None)
        if bot is not None and callable(getattr(bot, "send_message", None)):
            try:
                await bot.send_message(chat_id=chat_id, text=text)
            except Exception:
                logging.debug("Failed to send callback notice via bot", exc_info=True)

    async def handle_ask_callback(self, update: Update, context: Context) -> None:
        query = update.callback_query
        if not query:
            return
        data = str(query.data or "")
        parts = data.split(":", 2)
        if len(parts) != 3:
            await query.answer()
            return
        _, question_id, answer_key = parts
        record = await self._pq_get(question_id)
        if not record or record.get("status") != "waiting":
            await query.answer(self.t("agent_tools_question_expired"), show_alert=True)
            return
        user = getattr(query, "from_user", None)
        if not self._answerer_allowed(record, getattr(user, "id", None)):
            await query.answer(self.t("agent_tools_wrong_user"), show_alert=True)
            return
        if answer_key == "text":
            await query.answer(self.t("agent_tools_send_answer_as_message"))
            return

        options = record.get("options") or []
        multi_select = bool(record.get("multi_select"))
        kind = record.get("kind") or "question"

        if multi_select and answer_key == "confirm":
            selected: set[int] | None = set(record.get("selected_indices") or set())
            if not selected:
                await query.answer(self.t("agent_tools_select_at_least_one"), show_alert=True)
                return
            chosen = [str(options[i]) for i in sorted(selected) if 0 <= i < len(options)]
            answer = ", ".join(chosen)
            transitioned = await self._pq_transition_status(question_id, "answered", answer=answer)
            if transitioned is None:
                await query.answer(self.t("agent_tools_question_expired"), show_alert=True)
                return
            await self._clear_ask_user_markup(query)
            await self._dispatch_callback_turn(
                update,
                context,
                answer,
                chat_id=transitioned["chat_id"],
                user_id=transitioned.get("user_id") if transitioned.get("user_id") is not None else self._normalize_optional_int(getattr(user, "id", None)),
                session_id=transitioned.get("session_id"),
            )
            return

        try:
            index = int(answer_key)
            if not 0 <= index < len(options):
                raise IndexError
        except (ValueError, IndexError):
            await query.answer(self.t("agent_tools_invalid_answer"), show_alert=True)
            return

        if multi_select:
            selected = await self._pq_toggle_selected(question_id, index)
            if selected is None:
                await query.answer(self.t("agent_tools_question_expired"), show_alert=True)
                return
            await query.answer()
            try:
                await query.edit_message_reply_markup(
                    reply_markup=self._question_markup(
                        question_id,
                        options,
                        bool(record.get("allow_free_text")),
                        multi_select=True,
                        selected_indices=selected,
                    )
                )
            except Exception:
                logging.debug("Failed to update multi-select ask_user markup", exc_info=True)
            return

        answer = str(options[index])
        if kind == "skill_confirm":
            approved = index == 0
            new_status = "answered" if approved else "cancelled"
            transitioned = await self._pq_transition_status(question_id, new_status, answer=answer)
            if transitioned is None:
                await query.answer(self.t("agent_tools_question_expired"), show_alert=True)
                return
            await self._clear_ask_user_markup(query)
            payload = transitioned.get("payload") or {}
            fn_name = str(payload.get("function_name") or "operation")
            if not approved:
                await self._send_callback_notice(
                    query,
                    transitioned["chat_id"],
                    f"Операция {fn_name} отменена пользователем.",
                )
                return
            manager = getattr(getattr(self, "openai", None), "plugin_manager", None)
            plugin_id = payload.get("plugin")
            if plugin_id in getattr(self, "legacy_plugin_ids", frozenset()):
                plugin_id = self.plugin_id  # старые pending-вопросы из SQLite хранят `skills`
            plugin = (manager.get_plugin(plugin_id) if (manager and plugin_id) else None) or (
                self if plugin_id == self.plugin_id else None
            )
            exec_fn = getattr(plugin, "execute_confirmed_operation", None) if plugin is not None else None
            if not callable(exec_fn):
                await self._send_callback_notice(
                    query,
                    transitioned["chat_id"],
                    f"Ошибка {fn_name}: плагин {plugin_id!r} недоступен.",
                )
                return
            try:
                op_result = await exec_fn(
                    fn_name,
                    payload.get("kwargs") or {},
                    helper=self.openai,
                )
            except Exception as exc:
                logging.exception("Confirmed operation %s.%s failed", plugin_id, fn_name)
                op_result = {"success": False, "error": str(exc)}
            result_json = json.dumps(op_result, ensure_ascii=False, default=str)
            turn_text = f"Пользователь подтвердил {fn_name}. Результат операции: {result_json}"
            dispatched = await self._dispatch_callback_turn(
                update,
                context,
                turn_text,
                chat_id=transitioned["chat_id"],
                user_id=transitioned.get("user_id") if transitioned.get("user_id") is not None else self._normalize_optional_int(getattr(user, "id", None)),
                session_id=transitioned.get("session_id"),
            )
            if not dispatched:
                summary = (
                    f"Операция {fn_name} выполнена."
                    if isinstance(op_result, dict) and op_result.get("success")
                    else f"Ошибка {fn_name}: {(op_result.get('error') if isinstance(op_result, dict) else op_result) or 'unknown error'}"
                )
                await self._send_callback_notice(query, transitioned["chat_id"], summary)
            return

        transitioned = await self._pq_transition_status(question_id, "answered", answer=answer)
        if transitioned is None:
            await query.answer(self.t("agent_tools_question_expired"), show_alert=True)
            return
        await self._clear_ask_user_markup(query)
        await self._dispatch_callback_turn(
            update,
            context,
            answer,
            chat_id=transitioned["chat_id"],
            user_id=transitioned.get("user_id") if transitioned.get("user_id") is not None else self._normalize_optional_int(getattr(user, "id", None)),
            session_id=transitioned.get("session_id"),
        )

    async def _clear_ask_user_markup(self, query) -> None:
        await query.answer(self.t("agent_tools_answer_received"))
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except Exception:
            logging.debug("Failed to clear ask_user markup", exc_info=True)

    async def _cancel_pending_question(self, helper, **kwargs) -> Dict:
        chat_id = kwargs.get("chat_id")
        if chat_id is None:
            return {"success": False, "error": self.t("agent_tools_chat_id_required")}
        try:
            chat_id_int = int(chat_id)
        except (TypeError, ValueError):
            return {"success": False, "error": self.t("agent_tools_invalid_chat_id")}

        user_id = self._normalize_optional_int(kwargs.get("user_id"))
        raw_session_id = kwargs.get("session_id")
        session_id = str(raw_session_id) if raw_session_id is not None else None
        rows = await self._pq_list_waiting(
            chat_id_int,
            user_id=user_id,
            session_id=session_id,
            filter_session=(session_id is not None),
            match_null_session=True,
        )
        if not rows:
            rows = await self._pq_list_waiting(chat_id_int)
        if not rows:
            return {"success": False, "error": self.t("agent_tools_no_pending_question")}

        target = rows[0]
        transitioned = await self._pq_transition_status(target["question_id"], "cancelled")
        if transitioned is None:
            return {"success": False, "error": self.t("agent_tools_no_pending_question")}

        bot = getattr(helper, "bot", None) or getattr(getattr(self, "openai", None), "bot", None)
        message_id = transitioned.get("message_id")
        reason = str(kwargs.get("reason") or "").strip()
        if bot and message_id is not None:
            await self._clear_question_markup(bot, chat_id_int, message_id)
            if reason:
                try:
                    await bot.send_message(
                        chat_id=chat_id_int,
                        text=self.t("agent_tools_question_cancelled", reason=reason),
                        reply_to_message_id=message_id,
                    )
                except Exception:
                    logging.debug("Failed to send cancel notice", exc_info=True)
        return {"success": True, "cancelled": True}

    def _answerer_allowed(self, pending: Dict[str, Any], user_id: Any) -> bool:
        expected_user_id = pending.get("user_id")
        if expected_user_id is None:
            return True
        actual_user_id = self._normalize_optional_int(user_id)
        return actual_user_id == expected_user_id
