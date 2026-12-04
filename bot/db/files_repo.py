"""Repository mixin for ``images`` and ``session_files`` tables."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional

from .connection import _UNSET

logger = logging.getLogger("bot.database")


class FilesRepositoryMixin:
    """Image records and session-file catalog persistence (sync + async wrappers)."""

    def save_image(
        self,
        user_id: int,
        chat_id: int,
        file_id: str,
        file_path: Optional[str] = None,
        status: str = "active",
    ) -> int:
        """Сохранение информации об изображении"""
        try:
            # Генерируем хеш для file_id
            hash_object = hashlib.md5(file_id.encode())
            file_id_hash = hash_object.hexdigest()[:8]

            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                self._ensure_user(cursor, user_id)  # type: ignore[attr-defined]
                cursor.execute(
                    """
                    INSERT INTO images (user_id, chat_id, file_id, file_id_hash, file_path, status)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, chat_id, file_id, file_id_hash, file_path, status),
                )
                assert cursor.lastrowid is not None
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Error saving image: {e}", exc_info=True)
            raise

    def get_user_images(
        self,
        user_id: int,
        chat_id: Optional[int] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Получение списка изображений пользователя"""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                if chat_id is not None:
                    cursor.execute(
                        """
                        SELECT id, file_id, file_id_hash, file_path, status, created_at, updated_at
                        FROM images
                        WHERE user_id = ? AND chat_id = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (user_id, chat_id, limit),
                    )
                else:
                    cursor.execute(
                        """
                        SELECT id, file_id, file_id_hash, file_path, status, created_at, updated_at
                        FROM images
                        WHERE user_id = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (user_id, limit),
                    )

                rows = cursor.fetchall()
                return [
                    {
                        "id": row[0],
                        "file_id": row[1],
                        "file_id_hash": row[2],
                        "file_path": row[3],
                        "status": row[4],
                        "created_at": row[5],
                        "updated_at": row[6],
                    }
                    for row in rows
                ]
        except Exception as e:
            logger.error(f"Error getting user images: {e}", exc_info=True)
            raise

    def update_image_status(self, image_id: int, status: str) -> None:
        """Обновление статуса изображения"""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE images
                    SET status = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (status, image_id),
                )
        except Exception as e:
            logger.error(f"Error updating image status: {e}", exc_info=True)
            raise

    def prune_old_images(self, days: int = 7) -> int:
        """Delete image records older than ``days`` and return rowcount."""
        try:
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute(
                    """
                    DELETE FROM images
                    WHERE created_at < datetime('now', '-' || ? || ' days')
                    """,
                    (int(days),),
                )
                return cursor.rowcount
        except Exception as e:
            logger.error(f"Error cleaning up old images: {e}", exc_info=True)
            raise

    def cleanup_old_images(self, days: int = 7) -> int:
        """Очистка устаревших данных об изображениях"""
        return self.prune_old_images(days)

    async def save_image_async(
        self,
        user_id: int,
        chat_id: int,
        file_id: str,
        file_path: Optional[str] = None,
        status: str = "active",
    ) -> int:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "save_image",
            user_id,
            chat_id,
            file_id,
            file_path,
            status,
        )

    async def get_user_images_async(
        self,
        user_id: int,
        chat_id: Optional[int] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        return await self._run_db_method("get_user_images", user_id, chat_id, limit)  # type: ignore[attr-defined]

    async def update_image_status_async(self, image_id: int, status: str) -> None:
        return await self._run_db_method("update_image_status", image_id, status)  # type: ignore[attr-defined]

    async def prune_old_images_async(self, days: int = 7) -> int:
        return await self._run_db_method("prune_old_images", days)  # type: ignore[attr-defined]

    async def cleanup_old_images_async(self, days: int = 7) -> int:
        return await self._run_db_method("cleanup_old_images", days)  # type: ignore[attr-defined]

    def register_session_file(
        self,
        session_id: str,
        chat_id: int,
        user_id: int,
        kind: str,
        origin: str,
        *,
        parent_short_id: Optional[str] = None,
        telegram_file_id: Optional[str] = None,
        telegram_message_id: Optional[int] = None,
        local_path: Optional[str] = None,
        file_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        size_bytes: Optional[int] = None,
        summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.transaction() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            if telegram_message_id is not None and telegram_file_id is not None:
                cursor.execute(
                    """
                    SELECT * FROM session_files
                    WHERE session_id = ?
                      AND chat_id = ?
                      AND telegram_message_id = ?
                      AND telegram_file_id = ?
                    LIMIT 1
                    """,
                    (session_id, chat_id, telegram_message_id, telegram_file_id),
                )
                existing = cursor.fetchone()
                if existing is not None:
                    return dict(existing)

            cursor.execute(
                """
                SELECT COALESCE(MAX(CAST(SUBSTR(short_id, 2) AS INTEGER)), 0)
                FROM session_files
                WHERE session_id = ?
                """,
                (session_id,),
            )
            max_num = int(cursor.fetchone()[0] or 0)
            short_id = f"F{max_num + 1}"
            normalized_parent = (
                parent_short_id.strip().upper()
                if isinstance(parent_short_id, str) and parent_short_id.strip()
                else None
            )
            cursor.execute(
                """
                INSERT INTO session_files (
                    short_id,
                    session_id,
                    chat_id,
                    user_id,
                    kind,
                    origin,
                    parent_short_id,
                    telegram_file_id,
                    telegram_message_id,
                    local_path,
                    file_name,
                    mime_type,
                    size_bytes,
                    summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    short_id,
                    session_id,
                    chat_id,
                    user_id,
                    kind,
                    origin,
                    normalized_parent,
                    telegram_file_id,
                    telegram_message_id,
                    local_path,
                    file_name,
                    mime_type,
                    size_bytes,
                    summary,
                ),
            )
            row_id = cursor.lastrowid
            cursor.execute("SELECT * FROM session_files WHERE id = ?", (row_id,))
            row = cursor.fetchone()
            return dict(row)

    def update_session_file_fields(
        self,
        session_id: str,
        short_id: str,
        *,
        local_path: Any = _UNSET,
        summary: Any = _UNSET,
        size_bytes: Any = _UNSET,
        telegram_message_id: Any = _UNSET,
        telegram_file_id: Any = _UNSET,
    ) -> bool:
        updates: List[str] = []
        params: List[Any] = []
        for column, value in (
            ("local_path", local_path),
            ("summary", summary),
            ("size_bytes", size_bytes),
            ("telegram_message_id", telegram_message_id),
            ("telegram_file_id", telegram_file_id),
        ):
            if value is not _UNSET:
                updates.append(f"{column} = ?")
                params.append(value)
        if not updates:
            return False

        normalized_short_id = str(short_id or "").strip().upper()
        if not normalized_short_id:
            return False

        params.extend([session_id, normalized_short_id])
        with self.transaction() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE session_files SET {', '.join(updates)} WHERE session_id = ? AND short_id = ?",
                tuple(params),
            )
            return cursor.rowcount > 0

    def get_session_file_by_short_id(
        self,
        session_id: str,
        short_id: str,
    ) -> Optional[Dict[str, Any]]:
        normalized_short_id = str(short_id or "").strip().upper()
        if not session_id or not normalized_short_id:
            return None
        with self.get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM session_files
                WHERE session_id = ? AND short_id = ?
                LIMIT 1
                """,
                (session_id, normalized_short_id),
            )
            row = cursor.fetchone()
            return dict(row) if row is not None else None

    def get_session_file_by_message(
        self,
        chat_id: int,
        telegram_message_id: int,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self.get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM session_files
                WHERE chat_id = ? AND telegram_message_id = ? AND session_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (chat_id, telegram_message_id, session_id),
            )
            row = cursor.fetchone()
            return dict(row) if row is not None else None

    def list_session_files(
        self,
        session_id: str,
        limit: int = 15,
    ) -> List[Dict[str, Any]]:
        if not session_id or limit <= 0:
            return []
        with self.get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM (
                    SELECT * FROM session_files
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (session_id, int(limit)),
            )
            return [dict(row) for row in cursor.fetchall()]

    def delete_session_files(self, session_id: str) -> int:
        if not session_id:
            return 0
        with self.transaction() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM session_files WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount

    async def register_session_file_async(
        self,
        session_id: str,
        chat_id: int,
        user_id: int,
        kind: str,
        origin: str,
        *,
        parent_short_id: Optional[str] = None,
        telegram_file_id: Optional[str] = None,
        telegram_message_id: Optional[int] = None,
        local_path: Optional[str] = None,
        file_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        size_bytes: Optional[int] = None,
        summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "register_session_file",
            session_id,
            chat_id,
            user_id,
            kind,
            origin,
            parent_short_id=parent_short_id,
            telegram_file_id=telegram_file_id,
            telegram_message_id=telegram_message_id,
            local_path=local_path,
            file_name=file_name,
            mime_type=mime_type,
            size_bytes=size_bytes,
            summary=summary,
        )

    async def update_session_file_fields_async(
        self,
        session_id: str,
        short_id: str,
        *,
        local_path: Any = _UNSET,
        summary: Any = _UNSET,
        size_bytes: Any = _UNSET,
        telegram_message_id: Any = _UNSET,
        telegram_file_id: Any = _UNSET,
    ) -> bool:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "update_session_file_fields",
            session_id,
            short_id,
            local_path=local_path,
            summary=summary,
            size_bytes=size_bytes,
            telegram_message_id=telegram_message_id,
            telegram_file_id=telegram_file_id,
        )

    async def get_session_file_by_short_id_async(
        self,
        session_id: str,
        short_id: str,
    ) -> Optional[Dict[str, Any]]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "get_session_file_by_short_id",
            session_id,
            short_id,
        )

    async def get_session_file_by_message_async(
        self,
        chat_id: int,
        telegram_message_id: int,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "get_session_file_by_message",
            chat_id,
            telegram_message_id,
            session_id,
        )

    async def list_session_files_async(
        self,
        session_id: str,
        limit: int = 15,
    ) -> List[Dict[str, Any]]:
        return await self._run_db_method(  # type: ignore[attr-defined]
            "list_session_files",
            session_id,
            limit,
        )

    async def delete_session_files_async(self, session_id: str) -> int:
        return await self._run_db_method("delete_session_files", session_id)  # type: ignore[attr-defined]
