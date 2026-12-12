"""Repository mixin for ``conversation_context`` sessions, pruning, and YAML export."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional

import yaml

from ..session_files import cleanup_session_files_dir
from ..session_activity import SessionInUseError, protected_session_ids, session_activity_lock
from .connection import _first_openai_model_from_env

logger = logging.getLogger("bot.database")
_UNSET_ACTIVE_SESSION = object()


class SessionCandidateChanged(RuntimeError):
    """The sessions selected for replacement are no longer current."""


class ConversationContextResult(NamedTuple):
    """Структурированный результат ``Database.get_conversation_context``.

    Оставлен как tuple (не dataclass), чтобы позиционная распаковка на местах
    вызова (``context, parse_mode, temperature, max_tokens_percent, session_id
    = ...``) продолжала работать без изменений.
    """

    context: Optional[Dict[str, Any]]
    parse_mode: str
    temperature: float
    max_tokens_percent: int
    session_id: Optional[str]


class ConversationContextError(RuntimeError):
    """Не удалось загрузить контекст разговора из-за отказа хранилища
    (заблокированная БД, неожиданная ошибка драйвера, либо сама сессия не
    смогла создаться). Не путать с легитимным «загружать ещё нечего» —
    это по-прежнему обычный ConversationContextResult с context=None.
    Вызывающий код не должен в ответ на это исключение создавать новую сессию.
    """


class ConversationContextCorruptError(ConversationContextError):
    """conversation_context.context не парсится как JSON. В отличие от
    заблокированной БД это проблема данных, а не временная — повтор не
    поможет. Отдельный подкласс — чтобы находить именно эти случаи по типу
    исключения для ручного разбора одной строки.
    """


class SessionsRepositoryMixin:
    """Session & conversation_context lifecycle, pruning, and YAML export."""

    def get_active_session_id(self, user_id: int) -> Optional[str]:
        """Получение ID активной сессии"""
        with self.get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT session_id
                FROM conversation_context
                WHERE user_id = ? AND is_active = 1
                ORDER BY updated_at DESC, created_at DESC
                """,
                (user_id,),
            )
            result = cursor.fetchone()
            return result[0] if result else None

    @staticmethod
    def _session_name_source_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
            return " ".join(part.strip() for part in text_parts if part and part.strip())
        if content is None:
            return ""
        return str(content)

    def _resolve_default_model(
        self,
        default_model: Optional[str] = None,
        openai_helper: Any = None,
    ) -> str:
        """Выбирает модель по умолчанию для новой сессии.

        Приоритет: явный ``default_model`` → устаревший ``openai_helper.config['model']``
        (только для обратной совместимости) → ``Database._configured['default_model']``
        → первая модель из env.
        """
        if default_model:
            return default_model
        if openai_helper is not None:
            cfg = getattr(openai_helper, "config", None)
            if isinstance(cfg, dict) and cfg.get("model"):
                return cfg["model"]
        return self._get_configured("default_model") or _first_openai_model_from_env()  # type: ignore[attr-defined]

    def save_conversation_context(
        self,
        user_id: int,
        context: Dict[str, Any],
        parse_mode: str,
        temperature: float,
        max_tokens_percent: int = 100,
        session_id: Optional[str] = None,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
    ) -> str:
        """Сохранение контекста разговора с поддержкой сессий"""
        try:
            context_json = json.dumps(context, ensure_ascii=False)
            resolved_model = self._resolve_default_model(default_model, openai_helper)

            if not session_id:
                session_id = self.get_active_session_id(user_id)
            if not session_id:
                logger.info(f"Создаем новую сессию для пользователя {user_id}")
                session_id = self.create_session(user_id, default_model=resolved_model)
                if not session_id:
                    raise ValueError(f"Не удалось создать сессию для пользователя {user_id}")

            # Считаем количество пользовательских сообщений в сессии
            message_count = len([msg for msg in context.get("messages", []) if msg.get("role") == "user"])

            # Атомарная транзакция: UPDATE → (если rowcount=0) deactivate+INSERT →
            # SELECT session_name. На partial index idx_conversation_context_one_active
            # без BEGIN IMMEDIATE возможна гонка с параллельным save из соседней
            # корутины — IntegrityError. transaction() поднимает write-lock сразу.
            with self.transaction() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                self._ensure_user(cursor, user_id)  # type: ignore[attr-defined]

                # transaction() уже держит write-lock (BEGIN IMMEDIATE), поэтому
                # SELECT существования и UPDATE атомарны относительно других
                # писателей — отдельный CAS-retry не нужен. version поднимаем
                # монотонно как счётчик ревизий записи.
                cursor.execute(
                    "SELECT 1 FROM conversation_context WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
                )
                row = cursor.fetchone()

                if row is not None:
                    cursor.execute(
                        """
                        UPDATE conversation_context
                        SET context = ?,
                            parse_mode = ?,
                            temperature = ?,
                            max_tokens_percent = ?,
                            message_count = ?,
                            version = version + 1,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE user_id = ? AND session_id = ?
                        """,
                        (
                            context_json,
                            parse_mode,
                            temperature,
                            max_tokens_percent,
                            message_count,
                            user_id,
                            session_id,
                        ),
                    )
                else:
                    # Строки нет — обычная вставка с version=0.
                    logger.info(f"Создаем новую запись для сессии {session_id}")
                    model = resolved_model
                    cursor.execute(
                        """
                        UPDATE conversation_context
                        SET is_active = 0
                        WHERE user_id = ?
                        """,
                        (user_id,),
                    )
                    cursor.execute(
                        """
                        INSERT INTO conversation_context
                        (user_id, session_id, context, model, parse_mode, temperature,
                         max_tokens_percent, is_active, message_count, version)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, 0)
                        """,
                        (
                            user_id,
                            session_id,
                            context_json,
                            model,
                            parse_mode,
                            temperature,
                            max_tokens_percent,
                            message_count,
                        ),
                    )

                cursor.execute(
                    """
                    SELECT session_name FROM conversation_context WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )
                result = cursor.fetchone()
                session_name_current = result[0] if result else None

            if session_name_current == "...":
                session_name = self._short_session_name_from_context(context)
                if session_name:
                    self.set_session_name(user_id, session_id, session_name)

            return session_id

        except Exception as e:
            logger.error(f"Ошибка сохранения контекста сессии: {e}", exc_info=True)
            raise

    def _short_session_name_from_context(self, context: Dict[str, Any]) -> str | None:
        user_message = next(
            (msg["content"] for msg in context.get("messages", []) if msg.get("role") == "user"),
            None,
        )
        user_message = self._session_name_source_text(user_message)
        if user_message and len(user_message) <= 20:
            return user_message.strip()[:20]
        return None

    def set_session_name(self, user_id: int, session_id: str, session_name: str) -> None:
        with self.get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE conversation_context
                SET session_name = ?, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ? AND session_id = ?
                """,
                (session_name.strip()[:50], user_id, session_id),
            )

    async def save_conversation_context_async(
        self,
        user_id: int,
        context: Dict[str, Any],
        parse_mode: str,
        temperature: float,
        max_tokens_percent: int = 100,
        session_id: Optional[str] = None,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
    ) -> str:
        saved_session_id = await self._run_in_db_thread(  # type: ignore[attr-defined]
            self.save_conversation_context,
            user_id,
            context,
            parse_mode,
            temperature,
            max_tokens_percent,
            session_id,
            openai_helper,
            default_model,
        )
        await self.ensure_session_name_async(
            user_id,
            saved_session_id,
            context,
        )
        return saved_session_id

    async def ensure_session_name_async(
        self,
        user_id: int,
        session_id: str,
        context: Dict[str, Any],
        openai_helper: Any = None,
    ) -> None:
        """Если имя сессии всё ещё «...», ставит короткий fallback из первого
        сообщения. LLM-генерация имени теперь выполняется в OpenAIHelper
        (бывшая семантическая цикличная зависимость Database→OpenAIHelper).
        Параметр openai_helper оставлен для обратной совместимости — игнорируется.
        """
        if not session_id:
            return
        session = await self._run_in_db_thread(self.get_session_details, user_id, session_id)  # type: ignore[attr-defined]
        if not session or session.get("session_name") != "...":
            return
        user_message = next(
            (msg["content"] for msg in context.get("messages", []) if msg.get("role") == "user"),
            None,
        )
        user_message = self._session_name_source_text(user_message)
        if not user_message:
            return
        if len(user_message) <= 20:
            await self._run_in_db_thread(  # type: ignore[attr-defined]
                self.set_session_name, user_id, session_id, user_message[:20]
            )
            return
        # Для длинных сообщений имя осталось "..." — OpenAIHelper.
        # ensure_session_name_with_llm в фоне сгенерирует осмысленное имя
        # и сам вызовет db.set_session_name. БД больше не вызывает LLM.

    def get_conversation_context(
        self,
        user_id: int,
        session_id: Optional[str] = None,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
    ) -> ConversationContextResult:
        """Получение контекста разговора с поддержкой сессий.

        Бросает ConversationContextError (или её подкласс
        ConversationContextCorruptError для битого JSON) вместо того, чтобы
        подменять отказ чтения тем же результатом, что и «контекста ещё нет».
        Вызывающий код не должен создавать новую сессию в ответ на это
        исключение. Легитимное «загружать нечего» (свежий пользователь,
        либо session_id без единой строки) по-прежнему возвращается как
        обычный ConversationContextResult с context=None — это не ошибка.
        """
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()

                # Проверяем наличие активной сессии
                cursor.execute(
                    """
                    SELECT session_id FROM conversation_context
                    WHERE user_id = ? AND is_active = 1
                    """,
                    (user_id,),
                )
                result = cursor.fetchone()

                # Если нет активной сессии и не указан session_id, создаем новую
                if not result and not session_id:
                    logger.info(f"Создаем новую сессию для пользователя {user_id}")
                    resolved_model = self._resolve_default_model(default_model, openai_helper)
                    session_id = self.create_session(user_id, default_model=resolved_model)
                    if not session_id:
                        # create_session сама ловит все свои исключения и в этом
                        # случае уже залогировала причину — здесь это не «данных
                        # нет», а замаскированный отказ записи.
                        raise ConversationContextError(
                            f"Не удалось создать сессию для пользователя {user_id}"
                        )
                elif not session_id and result:
                    session_id = result[0]

                # Защитная ветка: практически недостижима — к этой точке
                # session_id уже гарантированно взят из create_session, из
                # активной строки, либо это исходный аргумент вызывающего кода.
                if not session_id:
                    logger.warning(f"Не удалось определить сессию для пользователя {user_id}")
                    return ConversationContextResult(None, "HTML", 0.8, 100, None)

                cursor.execute(
                    """
                    SELECT context, parse_mode, temperature, max_tokens_percent
                    FROM conversation_context
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )

                result = cursor.fetchone()
                if result:
                    try:
                        context = json.loads(result[0]) if result[0] is not None else {"messages": []}
                    except (TypeError, json.JSONDecodeError) as e:
                        # Ошибка данных, не временная — отдельный подкласс, чтобы
                        # её можно было найти по типу исключения и поправить
                        # строку вручную, а не тихо подменять контекст пустым.
                        raise ConversationContextCorruptError(
                            f"Повреждён JSON контекста user_id={user_id}, session_id={session_id}: {e}"
                        ) from e
                    parse_mode = result[1] if result[1] is not None else "HTML"
                    temperature = round(result[2], 2) if result[2] is not None else 0.8
                    max_tokens_percent = result[3] if result[3] is not None else 100

                    return ConversationContextResult(
                        context, parse_mode, temperature, max_tokens_percent, session_id
                    )

                logger.info(f"Контекст не найден для сессии {session_id}, возвращаем значения по умолчанию")
                return ConversationContextResult(None, "HTML", 0.8, 100, None)

        except ConversationContextError:
            raise
        except Exception as e:
            logger.error(
                f"Ошибка получения контекста сессии user_id={user_id} session_id={session_id}: {e}",
                exc_info=True,
            )
            raise

    def save_user_model(self, user_id: int, model_name: str) -> None:
        """Сохранение выбранной модели пользователя"""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                # Обновляем модель в активной сессии
                cursor.execute(
                    """
                    UPDATE conversation_context SET model = ? WHERE user_id = ? AND is_active = 1
                    """,
                    (model_name, user_id),
                )
        except Exception as e:
            logger.error(f"Error saving user model: {e}", exc_info=True)
            raise

    def count_user_sessions(self, user_id: int) -> int:
        """Подсчет количества сессий пользователя."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM conversation_context
                    WHERE user_id = ?
                    """,
                    (user_id,),
                )
                return cursor.fetchone()[0]
        except sqlite3.Error as e:
            logger.error(f"Ошибка при подсчете сессий пользователя: {e}")
            return 0

    def get_oldest_session_ids_for_limit(
        self,
        user_id: int,
        max_sessions: Optional[int] = None,
        exclude_session_ids: Optional[List[str]] = None,
    ) -> List[str]:
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                return self._oldest_session_ids_for_limit(
                    cursor,
                    user_id,
                    max_sessions=max_sessions,
                    exclude_session_ids=exclude_session_ids,
                )
        except sqlite3.Error as e:
            logger.error(f"Ошибка при получении старых сессий: {e}")
            return []

    def _oldest_session_ids_for_limit(
        self,
        cursor: sqlite3.Cursor,
        user_id: int,
        max_sessions: Optional[int] = None,
        exclude_session_ids: Optional[List[str]] = None,
    ) -> List[str]:
        max_sessions = self._coerce_max_sessions_limit(max_sessions)

        cursor.execute("SELECT COUNT(*) FROM conversation_context WHERE user_id = ?", (user_id,))
        total = cursor.fetchone()[0]
        if total < max_sessions:
            return []

        to_delete = total - (max_sessions - 1)
        if to_delete <= 0:
            return []

        excluded = sorted(protected_session_ids(user_id).union(
            session_id for session_id in (exclude_session_ids or []) if session_id
        ))
        exclude_clause = ""
        params: List[Any] = [user_id]
        if excluded:
            placeholders = ",".join("?" for _ in excluded)
            exclude_clause = f" AND session_id NOT IN ({placeholders})"
            params.extend(excluded)
        params.append(to_delete)

        cursor.execute(
            f"""
            SELECT session_id
            FROM conversation_context
            WHERE user_id = ?{exclude_clause}
            ORDER BY created_at ASC
            LIMIT ?
            """,
            params,
        )
        return [row[0] for row in cursor.fetchall()]

    def _coerce_max_sessions_limit(self, max_sessions: Optional[int] = None) -> int:
        if max_sessions is None:
            max_sessions = self._get_configured("max_sessions")  # type: ignore[attr-defined]
        raw_value = os.getenv("MAX_SESSIONS", 5) if max_sessions is None else max_sessions
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            logger.warning("Invalid MAX_SESSIONS=%r; falling back to 5", raw_value)
            value = 5
        return max(1, value)

    @staticmethod
    def _cleanup_session_files_dirs(session_ids: List[str]) -> None:
        for sid in session_ids:
            if not sid:
                continue
            try:
                cleanup_session_files_dir(sid)
            except Exception as exc:
                logger.warning("Failed to cleanup session files dir for session_id=%s: %s", sid, exc)

    def delete_sessions_by_ids(self, user_id: int, session_ids: List[str]) -> bool:
        if not session_ids:
            return True
        try:
            owned_session_ids: List[str] = []
            with self.transaction() as conn, session_activity_lock:  # type: ignore[attr-defined]
                if protected_session_ids(user_id).intersection(session_ids):
                    raise SessionInUseError("A session selected for deletion is in use")
                cursor = conn.cursor()
                placeholders = ",".join("?" for _ in session_ids)
                cursor.execute(
                    f"SELECT session_id FROM conversation_context WHERE user_id = ? AND session_id IN ({placeholders})",
                    (user_id, *session_ids),
                )
                owned_session_ids = [row["session_id"] for row in cursor.fetchall()]
                if owned_session_ids:
                    owned_placeholders = ",".join("?" for _ in owned_session_ids)
                    cursor.execute(
                        f"DELETE FROM session_files WHERE session_id IN ({owned_placeholders})",
                        tuple(owned_session_ids),
                    )
                    cursor.execute(
                        f"DELETE FROM conversation_context WHERE user_id = ? AND session_id IN ({owned_placeholders})",
                        (user_id, *owned_session_ids),
                    )
                    deleted = cursor.rowcount == len(session_ids)
                else:
                    deleted = False
            if owned_session_ids:
                self._cleanup_session_files_dirs(owned_session_ids)
            return deleted
        except sqlite3.Error as e:
            logger.error(f"Ошибка при удалении сессий: {e}")
            return False

    def get_mode_from_context(self, context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Получает системное сообщение из контекста сессии."""
        try:
            if isinstance(context, dict) and "messages" in context:
                system_messages = [
                    msg for msg in context.get("messages", []) if msg.get("role") == "system"
                ]

                if system_messages:
                    return system_messages[0]

                return None

            logger.warning(f"Некорректный формат контекста: {type(context)}")
            return None

        except Exception as e:
            logger.error(f"Ошибка получения системного сообщения из контекста: {e}", exc_info=True)
            return None

    def create_session(
        self,
        user_id: int,
        session_name: Optional[str] = None,
        max_sessions: Optional[int] = None,
        first_message: Optional[str] = None,
        openai_helper: Any = None,
        prune_old_sessions: bool = True,
        default_model: Optional[str] = None,
        expected_pruned_session_ids: Optional[List[str]] = None,
        expected_active_session_id: Any = _UNSET_ACTIVE_SESSION,
        expected_pruned_versions: Optional[Dict[str, int]] = None,
    ) -> Optional[str]:
        """Создание новой сессии с сохранением режима из активной сессии."""
        try:
            parse_mode = "HTML"
            temperature = 0.8
            max_tokens_percent = 100
            system_message = None
            new_session_id = str(uuid.uuid4())
            model = self._resolve_default_model(default_model, openai_helper)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

            with self.transaction() as conn, session_activity_lock:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                self._ensure_user(cursor, user_id)  # type: ignore[attr-defined]
                cursor.execute(
                    """
                    SELECT context, parse_mode, temperature, max_tokens_percent, session_id
                    FROM conversation_context
                    WHERE user_id = ? AND is_active = 1
                    ORDER BY updated_at DESC, created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (user_id,),
                )
                active_row = cursor.fetchone()
                active_session_id = active_row["session_id"] if active_row else None
                if expected_active_session_id is not _UNSET_ACTIVE_SESSION and active_session_id != expected_active_session_id:
                    raise SessionCandidateChanged()
                if active_row:
                    parse_mode = active_row["parse_mode"]
                    temperature = active_row["temperature"]
                    max_tokens_percent = active_row["max_tokens_percent"]
                    try:
                        active_context = json.loads(active_row["context"])
                    except (TypeError, json.JSONDecodeError):
                        active_context = {}
                    system_message = self.get_mode_from_context(active_context)

                pruned_session_ids: List[str] = []
                if prune_old_sessions:
                    # The menu snapshots candidates before replacement and notifies
                    # plugins only after this transaction succeeds.
                    oldest = self._oldest_session_ids_for_limit(
                        cursor,
                        user_id,
                        max_sessions=max_sessions,
                    )
                    if expected_pruned_session_ids is not None and oldest != expected_pruned_session_ids:
                        raise SessionCandidateChanged()
                    if expected_pruned_versions is not None:
                        for old_session_id in oldest:
                            cursor.execute("SELECT version FROM conversation_context WHERE user_id = ? AND session_id = ?", (user_id, old_session_id))
                            row = cursor.fetchone()
                            if row is None or row[0] != expected_pruned_versions.get(old_session_id):
                                raise SessionCandidateChanged()
                    if protected_session_ids(user_id):
                        cursor.execute("SELECT COUNT(*) FROM conversation_context WHERE user_id = ?", (user_id,))
                        total = cursor.fetchone()[0]
                        if total - len(oldest) >= self._coerce_max_sessions_limit(max_sessions):
                            raise SessionInUseError("Session limit reached while requests are running")
                    for old_session_id in oldest:
                        cursor.execute(
                            "DELETE FROM session_files WHERE session_id = ?",
                            (old_session_id,),
                        )
                        cursor.execute(
                            "DELETE FROM conversation_context WHERE user_id = ? AND session_id = ?",
                            (user_id, old_session_id),
                        )
                        pruned_session_ids.append(old_session_id)

                cursor.execute(
                    """
                    UPDATE conversation_context
                    SET is_active = 0
                    WHERE user_id = ?
                    """,
                    (user_id,),
                )

                context = {
                    "messages": [system_message] if system_message else [],
                }
                cursor.execute(
                    """
                    INSERT INTO conversation_context
                    (user_id, context, parse_mode, temperature, max_tokens_percent,
                     session_id, session_name, created_at, is_active, message_count, model)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                    """,
                    (
                        user_id,
                        json.dumps(context, ensure_ascii=False),
                        parse_mode,
                        temperature,
                        max_tokens_percent,
                        new_session_id,
                        session_name or "...",
                        now,
                        model,
                    ),
                )

            if pruned_session_ids:
                self._cleanup_session_files_dirs(pruned_session_ids)

            logger.info(f"Создана сессия {new_session_id} для пользователя {user_id}")
            return new_session_id

        except (SessionInUseError, SessionCandidateChanged):
            raise
        except Exception as e:
            logger.error(f"Ошибка при создании сессии: {e}", exc_info=True)
            return None

    @staticmethod
    def _session_context_for_list(raw):
        try:
            return json.loads(raw) if raw is not None else {"messages": []}
        except (ValueError, TypeError):
            return None

    def list_user_sessions(self, user_id: int, is_active: int = 0, *, strict: bool = False) -> List[Dict[str, Any]]:
        """Получение списка сессий пользователя"""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT
                        session_id,
                        session_name,
                        is_active,
                        message_count,
                        updated_at,
                        context,
                        parse_mode,
                        temperature,
                        max_tokens_percent,
                        model
                    FROM conversation_context
                    WHERE user_id = ? AND session_id IS NOT NULL AND is_active = case when ? = 1 then 1 else is_active end
                    ORDER BY updated_at DESC
                    """,
                    (user_id, is_active),
                )
                sessions = cursor.fetchall()
                return [
                    {
                        "session_id": session[0],
                        "session_name": session[1],
                        "is_active": bool(session[2]),
                        "message_count": session[3],
                        "updated_at": session[4],
                        "context": self._session_context_for_list(session[5]),
                        "parse_mode": session[6],
                        "temperature": session[7],
                        "max_tokens_percent": session[8],
                        "model": session[9],
                    }
                    for session in sessions
                ]
        except Exception as e:
            logger.error(f"Ошибка получения списка сессий: {e}", exc_info=True)
            if strict:
                raise
            return []

    def switch_active_session(self, user_id: int, session_id: str) -> bool:
        """Переключение активной сессии"""
        try:
            with self.transaction() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT 1
                    FROM conversation_context
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )
                if cursor.fetchone() is None:
                    return False

                # Деактивируем все сессии пользователя
                cursor.execute(
                    """
                    UPDATE conversation_context
                    SET is_active = 0
                    WHERE user_id = ?
                    """,
                    (user_id,),
                )

                # Активируем выбранную сессию
                cursor.execute(
                    """
                    UPDATE conversation_context
                    SET is_active = 1
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )
                return cursor.rowcount > 0
        except Exception as e:
            logger.error(f"Ошибка переключения сессии: {e}", exc_info=True)
            raise

    def delete_session(
        self,
        user_id: int,
        session_id: str,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> None:
        """Удаление сессии"""
        try:
            resolved_model = self._resolve_default_model(default_model, openai_helper)
            # Всё удаление — одна транзакция. Внутренние create_session/
            # switch_active_session/list_user_sessions переиспользуют её через
            # reentrant get_connection(); это закрывает гонку, при которой
            # параллельная корутина видит промежуточное «активной сессии нет».
            with self.transaction() as conn, session_activity_lock:  # type: ignore[attr-defined]
                if session_id in protected_session_ids(user_id):
                    raise SessionInUseError("The session is in use")
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT version FROM conversation_context WHERE user_id = ? AND session_id = ? LIMIT 1",
                    (user_id, session_id),
                )
                row = cursor.fetchone()
                if row is None:
                    if expected_version is not None:
                        raise SessionCandidateChanged()
                    return
                if expected_version is not None and row[0] != expected_version:
                    raise SessionCandidateChanged()

                session_count = self.count_user_sessions(user_id)

                if session_count == 1:
                    new_session_id = self.create_session(
                        user_id,
                        default_model=resolved_model,
                        prune_old_sessions=False,
                    )
                    if not new_session_id:
                        raise RuntimeError(
                            f"Не удалось создать новую сессию для пользователя {user_id}"
                        )

                sessions = self.list_user_sessions(user_id, 1)
                active_session = next((s for s in sessions if s["is_active"]), None)

                if active_session and active_session.get("session_id") == session_id:
                    new_session_id = self.create_session(
                        user_id,
                        default_model=resolved_model,
                        prune_old_sessions=False,
                    )
                    if not new_session_id:
                        raise RuntimeError(
                            f"Не удалось создать новую сессию для пользователя {user_id}"
                        )
                    self.switch_active_session(user_id, new_session_id)

                cursor.execute(
                    "DELETE FROM session_files WHERE session_id = ?",
                    (session_id,),
                )
                cursor.execute(
                    """
                    DELETE FROM conversation_context
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )

            self._cleanup_session_files_dirs([session_id])

        except SessionInUseError:
            raise
        except Exception as e:
            logger.error(f"Ошибка удаления сессии: {e}", exc_info=True)
            raise

    def get_session_details(self, user_id: int, session_id: str) -> Optional[Dict[str, Any]]:
        """Получает детали конкретной сессии."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT
                        session_id,
                        session_name,
                        is_active,
                        message_count,
                        created_at,
                        context,
                        version
                    FROM conversation_context
                    WHERE user_id = ? AND session_id = ?
                    """,
                    (user_id, session_id),
                )
                result = cursor.fetchone()

                if result:
                    return {
                        "session_id": result[0],
                        "session_name": result[1],
                        "is_active": bool(result[2]),
                        "message_count": result[3],
                        "created_at": result[4],
                        "context": self._session_context_for_list(result[5]),
                        "version": result[6],
                    }
                return None
        except Exception as e:
            logger.error(f"Error getting session details: {e}", exc_info=True)
            return None

    def export_sessions_to_yaml(self, user_id: int) -> Optional[str]:
        """Экспорт всех сессий пользователя в YAML-файл."""
        try:
            sessions = self.list_user_sessions(user_id, strict=True)

            if any(session["context"] is None for session in sessions):
                raise ValueError("Invalid session context")

            export_data: Dict[str, Any] = {
                "user_id": user_id,
                "total_sessions": len(sessions),
                "sessions": [],
            }

            for session in sessions:
                session_export = {
                    "session_id": session["session_id"],
                    "session_name": session["session_name"],
                    "is_active": session["is_active"],
                    "message_count": session["message_count"],
                    "updated_at": str(session["updated_at"]),
                    "parse_mode": session["parse_mode"],
                    "temperature": session["temperature"],
                    "max_tokens_percent": session["max_tokens_percent"],
                    "context": session["context"],
                }
                export_data["sessions"].append(session_export)

            export_dir = os.path.join(os.getcwd(), "exports")
            os.makedirs(export_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"sessions_export_{user_id}_{timestamp}.yaml"
            filepath = os.path.join(export_dir, filename)

            with open(filepath, "w", encoding="utf-8") as f:
                yaml.safe_dump(export_data, f, allow_unicode=True, default_flow_style=False)

            logger.info(f"Экспортировано сессий: {len(sessions)} в файл {filepath}")
            return filepath

        except Exception as e:
            logger.error(f"Ошибка экспорта сессий в YAML: {e}", exc_info=True)
            return None

    async def list_user_sessions_async(self, user_id: int, is_active: int = 0) -> List[Dict[str, Any]]:
        """Async-обёртка над list_user_sessions для вызова из event loop."""
        return await self._run_in_db_thread(self.list_user_sessions, user_id, is_active)  # type: ignore[attr-defined]

    async def get_active_session_id_async(self, user_id: int) -> Optional[str]:
        return await self._run_db_method("get_active_session_id", user_id)  # type: ignore[attr-defined]

    async def set_session_name_async(self, user_id: int, session_id: str, session_name: str) -> None:
        return await self._run_db_method("set_session_name", user_id, session_id, session_name)  # type: ignore[attr-defined]

    async def get_conversation_context_async(
        self,
        user_id: int,
        session_id: Optional[str] = None,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
    ) -> ConversationContextResult:
        """См. ``get_conversation_context`` — исключения (включая
        ConversationContextError/ConversationContextCorruptError) пробрасываются
        через ``_run_in_db_thread``/``run_in_executor`` без изменений."""
        return await self._run_db_method(  # type: ignore[attr-defined]
            "get_conversation_context",
            user_id,
            session_id,
            openai_helper,
            default_model,
        )

    async def save_user_model_async(self, user_id: int, model_name: str) -> None:
        return await self._run_db_method("save_user_model", user_id, model_name)  # type: ignore[attr-defined]

    async def count_user_sessions_async(self, user_id: int) -> int:
        return await self._run_db_method("count_user_sessions", user_id)  # type: ignore[attr-defined]

    async def get_oldest_session_ids_for_limit_async(
        self,
        user_id: int,
        max_sessions: Optional[int] = None,
        exclude_session_ids: Optional[List[str]] = None,
    ) -> List[str]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "get_oldest_session_ids_for_limit",
            user_id,
            max_sessions,
            exclude_session_ids,
        )

    async def delete_sessions_by_ids_async(self, user_id: int, session_ids: List[str]) -> bool:
        return await self._run_db_method("delete_sessions_by_ids", user_id, session_ids)  # type: ignore[attr-defined]

    async def create_session_async(
        self,
        user_id: int,
        session_name: Optional[str] = None,
        max_sessions: Optional[int] = None,
        first_message: Optional[str] = None,
        openai_helper: Any = None,
        prune_old_sessions: bool = True,
        default_model: Optional[str] = None,
        expected_pruned_session_ids: Optional[List[str]] = None,
        expected_active_session_id: Any = _UNSET_ACTIVE_SESSION,
        expected_pruned_versions: Optional[Dict[str, int]] = None,
    ) -> Optional[str]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "create_session",
            user_id,
            session_name,
            max_sessions,
            first_message,
            openai_helper,
            prune_old_sessions,
            default_model,
            expected_pruned_session_ids,
            expected_active_session_id,
            expected_pruned_versions,
        )

    async def switch_active_session_async(self, user_id: int, session_id: str) -> bool:
        return await self._run_db_method("switch_active_session", user_id, session_id)  # type: ignore[attr-defined]

    async def delete_session_async(
        self,
        user_id: int,
        session_id: str,
        openai_helper: Any = None,
        default_model: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> None:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "delete_session",
            user_id,
            session_id,
            openai_helper,
            default_model,
            expected_version,
        )

    async def get_session_details_async(
        self,
        user_id: int,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        return await self._run_db_method("get_session_details", user_id, session_id)  # type: ignore[attr-defined]

    async def export_sessions_to_yaml_async(self, user_id: int) -> Optional[str]:
        return await self._run_db_method("export_sessions_to_yaml", user_id)  # type: ignore[attr-defined]
