"""Repository mixin for ``user_settings`` and ``chat_settings`` tables."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("bot.database")


class SettingsRepositoryMixin:
    """User and chat settings persistence (sync + async wrappers)."""

    def save_user_settings(self, user_id: int, settings: Dict[str, Any]) -> None:
        """Сохранение пользовательских настроек"""
        try:
            logger.info(f"Saving settings for user_id={user_id}")
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                settings_json = json.dumps(settings, ensure_ascii=False)
                cursor.execute(
                    """
                    INSERT INTO user_settings (user_id, settings)
                    VALUES (?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                    settings = excluded.settings,
                    updated_at = CURRENT_TIMESTAMP
                    """,
                    (user_id, settings_json),
                )
        except Exception as e:
            logger.error(f"Error saving user settings: {e}", exc_info=True)
            raise

    def update_user_settings(self, user_id: int, update) -> Any:
        with self.transaction() as conn:
            row = conn.execute("SELECT settings FROM user_settings WHERE user_id = ?", (user_id,)).fetchone()
            current = json.loads(row[0]) if row else {}
            settings = current.copy() if isinstance(current, dict) else {}
            result = update(settings)
            if settings == current:
                return result
            conn.execute("""INSERT INTO user_settings (user_id, settings) VALUES (?, ?)
                ON CONFLICT(user_id) DO UPDATE SET settings = excluded.settings,
                updated_at = CURRENT_TIMESTAMP""", (user_id, json.dumps(settings, ensure_ascii=False)))
            return result

    async def update_user_settings_async(self, user_id: int, update) -> Any:
        return await self._run_db_method("update_user_settings", user_id, update)

    def get_user_settings(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Получение пользовательских настроек"""
        try:
            logger.info(f"Getting settings for user_id={user_id}")
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute("SELECT settings FROM user_settings WHERE user_id = ?", (user_id,))
                result = cursor.fetchone()
                if result:
                    logger.info(f"Settings found for user_id={user_id}")
                    return json.loads(result[0])
                logger.info(f"No settings found for user_id={user_id}")
                return None
        except Exception as e:
            logger.error(f"Error getting user settings: {e}", exc_info=True)
            raise

    def save_chat_settings(self, chat_id: int | str, settings: Dict[str, Any]) -> None:
        """Сохранение настроек чата"""
        try:
            logger.info(f"Saving settings for chat_id={chat_id}")
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                settings_json = json.dumps(settings, ensure_ascii=False)
                cursor.execute(
                    """
                    INSERT INTO chat_settings (chat_id, settings)
                    VALUES (?, ?)
                    ON CONFLICT(chat_id) DO UPDATE SET
                    settings = excluded.settings,
                    updated_at = CURRENT_TIMESTAMP
                    """,
                    (str(chat_id), settings_json),
                )
        except Exception as e:
            logger.error(f"Error saving chat settings: {e}", exc_info=True)
            raise

    def get_chat_settings(self, chat_id: int | str) -> Optional[Dict[str, Any]]:
        """Получение настроек чата"""
        try:
            logger.info(f"Getting settings for chat_id={chat_id}")
            with self.get_connection() as conn:  # type: ignore[attr-defined]
                cursor = conn.cursor()
                cursor.execute("SELECT settings FROM chat_settings WHERE chat_id = ?", (str(chat_id),))
                result = cursor.fetchone()
                if result:
                    logger.info(f"Settings found for chat_id={chat_id}")
                    return json.loads(result[0])
                logger.info(f"No settings found for chat_id={chat_id}")
                return None
        except Exception as e:
            logger.error(f"Error getting chat settings: {e}", exc_info=True)
            raise

    async def save_user_settings_async(self, user_id: int, settings: Dict[str, Any]) -> None:
        return await self._run_db_method("save_user_settings", user_id, settings)  # type: ignore[attr-defined]

    async def get_user_settings_async(self, user_id: int) -> Optional[Dict[str, Any]]:
        return await self._run_db_method("get_user_settings", user_id)  # type: ignore[attr-defined]

    async def save_chat_settings_async(self, chat_id: int | str, settings: Dict[str, Any]) -> None:
        return await self._run_db_method("save_chat_settings", chat_id, settings)  # type: ignore[attr-defined]

    async def get_chat_settings_async(self, chat_id: int | str) -> Optional[Dict[str, Any]]:
        return await self._run_db_method("get_chat_settings", chat_id)  # type: ignore[attr-defined]
