from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from contextlib import AsyncExitStack
from datetime import datetime
from typing import Any

from telegram import ForceReply, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest
from telegram.ext import ContextTypes, filters

from ..chat_modes_registry import get_localized_mode_field
from ..conversation_key import get_conversation_key
from ..db.sessions_repo import SessionCandidateChanged
from ..i18n import (
    get_current_language,
    is_auto_language,
    language_name,
    localized_text,
    normalize_language,
    set_current_language,
    supported_languages,
)
from ..plugins.hooks import SettingsMenuPayload
from ..session_activity import SessionInUseError
from ..session_transcript import render_session_transcript, transcript_download_name
from ..user_settings import (
    USER_DISABLED_PLUGINS_SETTING,
    USER_DISABLED_SKILLS_SETTING,
    USER_LANGUAGE_SETTING,
    USER_TTS_MODEL_SETTING,
    USER_TTS_VOICE_SETTING,
    normalize_string_list,
    set_disabled_value,
)
from ..utils import get_thread_id, log_exception_shape, parse_model_choices
from . import (
    _read_file_bytes_for_telegram,
    _write_text_file,
    require_accessible_message,
    require_message,
    require_query,
)

logger = logging.getLogger(__name__)

LANGUAGE_MENU_PAGE_SIZE = 10
SETTINGS_MENU_PAGE_SIZE = 10
SESSION_MENU_PAGE_SIZE = 10
SETTINGS_DESCRIPTION_TEXT_MAX_CHARS = 3900


class TelegramMenusMixin:
    """/settings, /plugins, /reset session manager UI, and callback handlers for ChatGPTTelegramBot."""

    config: dict
    openai: Any
    db: Any
    plugin_menu_entries: list[dict[str, Any]]
    plugin_menu_page_size: int
    _user_language_cache: Any
    _user_plugin_menu_entries: Any

    async def settings(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self._ensure_allowed(update, context):
            return

        assert update.effective_message is not None
        bot_language = await self._get_user_language_async(update)
        set_current_language(bot_language)
        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        await update.effective_message.reply_text(
            message_thread_id=get_thread_id(update),
            text=await self._settings_text_async(bot_language, user_id),
            reply_markup=await self._build_settings_menu(bot_language, user_id),
        )

    async def handle_settings_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        if not query:
            return

        if not await self._ensure_allowed(
            update,
            context,
            deny_mode="callback_edit",
            answer_callback=True,
        ):
            return

        bot_language = await self._get_user_language_async(update)
        set_current_language(bot_language)
        user = getattr(update, "effective_user", None)
        user_id = getattr(user, "id", None)

        parts = str(query.data or "").split(":")
        action = parts[1] if len(parts) > 1 else "root"

        if action == "close":
            await query.answer()
            accessible_message = require_accessible_message(query)
            assert accessible_message is not None
            await accessible_message.delete()
            return

        if action == "root":
            await query.answer()
            await query.edit_message_text(
                text=await self._settings_text_async(bot_language, user_id),
                reply_markup=await self._build_settings_menu(bot_language, user_id),
            )
            return

        if action == "language":
            await query.answer()
            page = self._settings_page(parts)
            await query.edit_message_text(
                text=localized_text("settings_language_choose", self.config["bot_language"]),
                reply_markup=self._build_language_settings_menu(page, bot_language),
            )
            return

        if action == "lang_page":
            await query.answer()
            page = self._settings_page(parts)
            await query.edit_message_text(
                text=localized_text("settings_language_choose", self.config["bot_language"]),
                reply_markup=self._build_language_settings_menu(page, bot_language),
            )
            return

        if action == "lang_set" and len(parts) >= 3:
            if user_id is None:
                await query.answer()
                return
            new_language = normalize_language(parts[2])
            await self._db_call("update_user_settings", user_id, lambda settings: settings.update({USER_LANGUAGE_SETTING: new_language}))
            self._user_language_cache[user_id] = new_language
            set_current_language(new_language)
            await query.answer(localized_text("settings_language_saved", self.config["bot_language"]))
            await query.edit_message_text(
                text=await self._settings_text_async(new_language, user_id),
                reply_markup=await self._build_settings_menu(new_language, user_id),
            )
            return

        if action in {"tts_model", "tts_model_page"}:
            await query.answer()
            page = self._settings_page(parts)
            await self._show_tts_model_settings(query, page, user_id)
            return

        if action == "tts_model_set" and len(parts) >= 4:
            await self._set_tts_model_setting(query, parts, user_id, bot_language)
            return

        if action in {"tts_voice", "tts_voice_page"}:
            await query.answer()
            page = self._settings_page(parts)
            await self._show_tts_voice_settings(query, page, user_id)
            return

        if action == "tts_voice_set" and len(parts) >= 4:
            await self._set_tts_voice_setting(query, parts, user_id, bot_language)
            return

        if action in {"plugins", "plugin_page"}:
            await query.answer()
            page = self._settings_page(parts)
            await query.edit_message_text(
                text=localized_text("settings_plugins_choose", self.config["bot_language"]),
                reply_markup=await self._build_plugin_settings_menu(page, user_id),
            )
            return

        if action == "plugin_toggle" and len(parts) >= 4:
            await self._toggle_plugin_setting(query, parts, user_id)
            return

        if action == "plugin_info" and len(parts) >= 4:
            await self._show_plugin_description_setting(query, parts, user_id)
            return

        if action in {"skills", "skill_page"}:
            await query.answer()
            page = self._settings_page(parts)
            await query.edit_message_text(
                text=localized_text("settings_skills_choose", self.config["bot_language"]),
                reply_markup=await self._build_skill_settings_menu(page, user_id),
            )
            return

        if action == "skill_toggle" and len(parts) >= 4:
            await self._toggle_skill_setting(query, parts, user_id)
            return

        if action == "skill_info" and len(parts) >= 4:
            await self._show_skill_description_setting(query, parts, user_id)
            return

        await query.answer()

    @staticmethod
    def _settings_page(parts: list[str]) -> int:
        try:
            return max(0, int(parts[2]))
        except (IndexError, TypeError, ValueError):
            return 0

    @staticmethod
    def _settings_index(parts: list[str]) -> int | None:
        try:
            return max(0, int(parts[3]))
        except (IndexError, TypeError, ValueError):
            return None

    @staticmethod
    def _settings_label(value: str, max_chars: int = 34) -> str:
        value = str(value)
        if len(value) <= max_chars:
            return value
        return value[: max_chars - 3] + "..."

    async def _settings_for_user_async(self, user_id: int | None) -> dict:
        if user_id is None or not getattr(self, "db", None):
            return {}
        settings = await self._db_call("get_user_settings", user_id)
        return settings if isinstance(settings, dict) else {}

    async def _settings_text_async(self, bot_language: str, user_id: int | None = None) -> str:
        settings = await self._settings_for_user_async(user_id)
        return self._settings_text_from_settings(bot_language, settings)

    def _settings_text_from_settings(self, bot_language: str, settings: dict) -> str:
        tts_model = str(settings.get(USER_TTS_MODEL_SETTING) or self.openai.config.get("tts_model", ""))
        tts_voice = str(settings.get(USER_TTS_VOICE_SETTING) or self.openai.config.get("tts_voice", ""))
        disabled_plugins = normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING))
        disabled_skills = normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING))
        return (
            localized_text("settings_title", self.config["bot_language"])
            + "\n\n"
            + localized_text("settings_language_current", self.config["bot_language"]).format(
                language=language_name(bot_language)
            )
            + "\n"
            + localized_text("settings_tts_model_current", self.config["bot_language"]).format(model=tts_model)
            + "\n"
            + localized_text("settings_tts_voice_current", self.config["bot_language"]).format(voice=tts_voice)
            + "\n"
            + localized_text("settings_disabled_plugins_current", self.config["bot_language"]).format(
                count=len(disabled_plugins)
            )
            + "\n"
            + localized_text("settings_disabled_skills_current", self.config["bot_language"]).format(
                count=len(disabled_skills)
            )
        )

    async def _build_settings_menu(self, bot_language: str, user_id: int | None = None) -> InlineKeyboardMarkup:
        settings = await self._settings_for_user_async(user_id)
        tts_model = str(settings.get(USER_TTS_MODEL_SETTING) or self.openai.config.get("tts_model", ""))
        tts_voice = str(settings.get(USER_TTS_VOICE_SETTING) or self.openai.config.get("tts_voice", ""))
        keyboard = [
            [
                InlineKeyboardButton(
                    localized_text("settings_language_button", self.config["bot_language"]).format(
                        language=language_name(bot_language)
                    ),
                    callback_data="settings:language:0",
                )
            ],
            [
                InlineKeyboardButton(
                    localized_text("settings_tts_model_button", self.config["bot_language"]).format(
                        model=self._settings_label(tts_model)
                    ),
                    callback_data="settings:tts_model:0",
                )
            ],
            [
                InlineKeyboardButton(
                    localized_text("settings_tts_voice_button", self.config["bot_language"]).format(
                        voice=self._settings_label(tts_voice)
                    ),
                    callback_data="settings:tts_voice:0",
                )
            ],
            [
                InlineKeyboardButton(
                    localized_text("settings_plugins_button", self.config["bot_language"]),
                    callback_data="settings:plugins:0",
                )
            ],
            [
                InlineKeyboardButton(
                    localized_text("settings_skills_button", self.config["bot_language"]),
                    callback_data="settings:skills:0",
                )
            ],
        ]
        extra_button_groups = await self.openai.plugin_manager.collect_objects(
            "settings_menu_buttons",
            SettingsMenuPayload(user_id=user_id, bot_language=bot_language),
            user_id=user_id,
        )
        for plugin_rows in extra_button_groups:
            if isinstance(plugin_rows, list):
                for row in plugin_rows:
                    if isinstance(row, list):
                        keyboard.append(row)
        keyboard.append(
            [
                InlineKeyboardButton(
                    localized_text("settings_close", self.config["bot_language"]),
                    callback_data="settings:close",
                )
            ]
        )
        return InlineKeyboardMarkup(keyboard)

    def _build_language_settings_menu(self, page: int, current_language: str) -> InlineKeyboardMarkup:
        languages = list(supported_languages())
        page_size = LANGUAGE_MENU_PAGE_SIZE
        total_pages = max(1, (len(languages) + page_size - 1) // page_size)
        page = max(0, min(page, total_pages - 1))
        start = page * page_size
        end = start + page_size
        page_languages = languages[start:end]

        keyboard = []
        for index in range(0, len(page_languages), 2):
            row = []
            for language in page_languages[index : index + 2]:
                prefix = "✓ " if language == current_language else ""
                row.append(
                    InlineKeyboardButton(
                        f"{prefix}{language_name(language)}",
                        callback_data=f"settings:lang_set:{language}",
                    )
                )
            keyboard.append(row)

        nav_row = []
        if page > 0:
            nav_row.append(InlineKeyboardButton("⬅️", callback_data=f"settings:lang_page:{page - 1}"))
        if page < total_pages - 1:
            nav_row.append(InlineKeyboardButton("➡️", callback_data=f"settings:lang_page:{page + 1}"))
        if nav_row:
            nav_row.append(
                InlineKeyboardButton(
                    localized_text("settings_page", self.config["bot_language"]).format(
                        current=page + 1,
                        total=total_pages,
                    ),
                    callback_data=f"settings:lang_page:{page}",
                )
            )
            keyboard.append(nav_row)

        keyboard.append(
            [
                InlineKeyboardButton(
                    localized_text("settings_back", self.config["bot_language"]),
                    callback_data="settings:root",
                )
            ]
        )
        return InlineKeyboardMarkup(keyboard)

    def _build_option_settings_menu(
        self,
        items: list[str],
        *,
        page: int,
        current_value: str | None,
        page_action: str,
        set_action: str,
        voice_model: str | None = None,
    ) -> InlineKeyboardMarkup:
        page_size = SETTINGS_MENU_PAGE_SIZE
        total_pages = max(1, (len(items) + page_size - 1) // page_size)
        page = max(0, min(page, total_pages - 1))
        start = page * page_size
        page_items = items[start : start + page_size]

        keyboard = []
        for index in range(0, len(page_items), 2):
            row = []
            for offset, item in enumerate(page_items[index : index + 2]):
                global_index = start + index + offset
                prefix = "✓ " if item == current_value else ""
                callback_data = f"settings:{set_action}:{page}:{global_index}"
                if voice_model is not None or set_action == "tts_model_set":
                    value = f"{voice_model}\0{item}" if voice_model is not None else item
                    token = hashlib.sha256(value.encode()).hexdigest()[:16]
                    callback_data += f":{token}"
                row.append(
                    InlineKeyboardButton(
                        f"{prefix}{self._settings_label(item)}",
                        callback_data=callback_data,
                    )
                )
            keyboard.append(row)

        self._append_settings_nav_rows(keyboard, page, total_pages, page_action)
        return InlineKeyboardMarkup(keyboard)

    def _build_described_toggle_settings_menu(
        self,
        items: list[str],
        *,
        page: int,
        disabled_values: list[str],
        page_action: str,
        toggle_action: str,
        info_action: str,
    ) -> InlineKeyboardMarkup:
        page_size = SETTINGS_MENU_PAGE_SIZE
        total_pages = max(1, (len(items) + page_size - 1) // page_size)
        page = max(0, min(page, total_pages - 1))
        start = page * page_size
        page_items = items[start : start + page_size]
        disabled = set(disabled_values)

        keyboard = []
        for item in page_items:
            item_token = "h" + hashlib.sha256(item.encode()).hexdigest()[:16]
            status_key = "settings_toggle_disabled" if item in disabled else "settings_toggle_enabled"
            keyboard.append(
                [
                    InlineKeyboardButton(
                        localized_text(status_key, self.config["bot_language"]).format(
                            item=self._settings_label(item)
                        ),
                        callback_data=f"settings:{toggle_action}:{page}:{item_token}",
                    ),
                    InlineKeyboardButton(
                        "ℹ️",
                        callback_data=f"settings:{info_action}:{page}:{item_token}",
                    ),
                ]
            )

        self._append_settings_nav_rows(keyboard, page, total_pages, page_action)
        return InlineKeyboardMarkup(keyboard)

    def _append_settings_nav_rows(self, keyboard: list, page: int, total_pages: int, page_action: str) -> None:
        nav_row = []
        if page > 0:
            nav_row.append(InlineKeyboardButton("⬅️", callback_data=f"settings:{page_action}:{page - 1}"))
        if page < total_pages - 1:
            nav_row.append(InlineKeyboardButton("➡️", callback_data=f"settings:{page_action}:{page + 1}"))
        if nav_row:
            nav_row.append(
                InlineKeyboardButton(
                    localized_text("settings_page", self.config["bot_language"]).format(
                        current=page + 1,
                        total=total_pages,
                    ),
                    callback_data=f"settings:{page_action}:{page}",
                )
            )
            keyboard.append(nav_row)

        keyboard.append(
            [
                InlineKeyboardButton(
                    localized_text("settings_back", self.config["bot_language"]),
                    callback_data="settings:root",
                )
            ]
        )

    def _build_description_back_settings_menu(self, list_action: str, page: int) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        localized_text("settings_back", self.config["bot_language"]),
                        callback_data=f"settings:{list_action}:{page}",
                    )
                ]
            ]
        )

    async def _show_tts_model_settings(self, query, page: int, user_id: int | None) -> None:
        models = await self.openai.get_available_tts_models()
        if not models:
            await query.edit_message_text(
                text=localized_text("settings_api_list_failed", self.config["bot_language"]),
                reply_markup=self._build_back_settings_menu(),
            )
            return
        current_model = await self.openai.get_user_tts_model_async(user_id)
        await query.edit_message_text(
            text=localized_text("settings_tts_model_choose", self.config["bot_language"]),
            reply_markup=self._build_option_settings_menu(
                models,
                page=page,
                current_value=current_model,
                page_action="tts_model_page",
                set_action="tts_model_set",
            ),
        )

    async def _set_tts_model_setting(self, query, parts: list[str], user_id: int | None, bot_language: str) -> None:
        if user_id is None:
            await query.answer()
            return
        page = self._settings_page(parts)
        index = self._settings_index(parts)
        models = await self.openai.get_available_tts_models()
        token = hashlib.sha256(models[index].encode()).hexdigest()[:16] if index is not None and index < len(models) else None
        if token is None or len(parts) != 5 or parts[4] != token:
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            await self._show_tts_model_settings(query, page, user_id)
            return
        voices = await self.openai.get_available_tts_voices(models[index])
        def update(settings):
            settings[USER_TTS_MODEL_SETTING] = models[index]
            current_voice = str(settings.get(USER_TTS_VOICE_SETTING) or "").strip() or str(self.openai.config["tts_voice"]).lower()
            if voices and current_voice not in voices:
                settings[USER_TTS_VOICE_SETTING] = voices[0]
        await self._db_call("update_user_settings", user_id, update)
        await query.answer(localized_text("settings_tts_model_saved", self.config["bot_language"]))
        await query.edit_message_text(
            text=await self._settings_text_async(bot_language, user_id),
            reply_markup=await self._build_settings_menu(bot_language, user_id),
        )

    async def _show_tts_voice_settings(self, query, page: int, user_id: int | None) -> None:
        model = await self.openai.get_user_tts_model_async(user_id)
        voices = await self.openai.get_available_tts_voices(model)
        if not voices:
            await query.edit_message_text(
                text=localized_text("settings_api_list_failed", self.config["bot_language"]),
                reply_markup=self._build_back_settings_menu(),
            )
            return
        current_voice = await self.openai.get_user_tts_voice_async(user_id)
        await query.edit_message_text(
            text=localized_text("settings_tts_voice_choose", self.config["bot_language"]),
            reply_markup=self._build_option_settings_menu(
                voices, page=page, current_value=current_voice,
                page_action="tts_voice_page", set_action="tts_voice_set", voice_model=model,
            ),
        )

    async def _set_tts_voice_setting(self, query, parts: list[str], user_id: int | None, bot_language: str) -> None:
        if user_id is None:
            await query.answer()
            return
        page = self._settings_page(parts)
        index = self._settings_index(parts)
        model = await self.openai.get_user_tts_model_async(user_id)
        voices = await self.openai.get_available_tts_voices(model)
        token = hashlib.sha256(f"{model}\0{voices[index]}".encode()).hexdigest()[:16] if index is not None and index < len(voices) else None
        def update(settings):
            current_model = settings.get(USER_TTS_MODEL_SETTING) or self.openai.config["tts_model"]
            if current_model != model or token is None or len(parts) != 5 or parts[4] != token:
                return False
            settings[USER_TTS_VOICE_SETTING] = voices[index]
            return True
        if not await self._db_call("update_user_settings", user_id, update):
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            await self._show_tts_voice_settings(query, page, user_id)
            return
        await query.answer(localized_text("settings_tts_voice_saved", self.config["bot_language"]))
        await query.edit_message_text(
            text=await self._settings_text_async(bot_language, user_id),
            reply_markup=await self._build_settings_menu(bot_language, user_id),
        )

    def _available_plugin_names(self) -> list[str]:
        plugin_manager = getattr(self.openai, "plugin_manager", None)
        plugins = getattr(plugin_manager, "plugins", {}) or {}
        return sorted(str(name) for name in plugins.keys())

    def _available_skill_names(self) -> list[str]:
        skills_plugin = self._settings_skills_plugin()
        available_skills = getattr(skills_plugin, "available_skills", {}) or {}
        return sorted(str(name) for name in available_skills.keys())

    async def _build_plugin_settings_menu(self, page: int, user_id: int | None) -> InlineKeyboardMarkup:
        settings = await self._settings_for_user_async(user_id)
        plugins = self._available_plugin_names()
        if not plugins:
            return self._build_back_settings_menu()
        return self._build_described_toggle_settings_menu(
            plugins,
            page=page,
            disabled_values=normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING)),
            page_action="plugin_page",
            toggle_action="plugin_toggle",
            info_action="plugin_info",
        )

    async def _build_skill_settings_menu(self, page: int, user_id: int | None) -> InlineKeyboardMarkup:
        settings = await self._settings_for_user_async(user_id)
        skills = self._available_skill_names()
        if not skills:
            return self._build_back_settings_menu()
        return self._build_described_toggle_settings_menu(
            skills,
            page=page,
            disabled_values=normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING)),
            page_action="skill_page",
            toggle_action="skill_toggle",
            info_action="skill_info",
        )

    @staticmethod
    def _settings_item(parts: list[str], items: list[str]) -> str | None:
        token = parts[3] if len(parts) == 4 else ""
        matches = [item for item in items if token == "h" + hashlib.sha256(item.encode()).hexdigest()[:16]]
        return matches[0] if len(matches) == 1 else None

    async def _show_plugin_description_setting(self, query, parts: list[str], user_id: int | None) -> None:
        page = self._settings_page(parts)
        plugins = self._available_plugin_names()
        item = self._settings_item(parts, plugins)
        if item is None:
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            await query.edit_message_text(
                text=localized_text("settings_plugins_choose", self.config["bot_language"]),
                reply_markup=await self._build_plugin_settings_menu(page, user_id),
            )
            return
        await query.answer()
        await query.edit_message_text(
            text=self._plugin_description_text(item),
            reply_markup=self._build_description_back_settings_menu("plugins", page),
        )

    async def _show_skill_description_setting(self, query, parts: list[str], user_id: int | None) -> None:
        page = self._settings_page(parts)
        skills = self._available_skill_names()
        item = self._settings_item(parts, skills)
        if item is None:
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            await query.edit_message_text(
                text=localized_text("settings_skills_choose", self.config["bot_language"]),
                reply_markup=await self._build_skill_settings_menu(page, user_id),
            )
            return
        await query.answer()
        await query.edit_message_text(
            text=self._skill_description_text(item),
            reply_markup=self._build_description_back_settings_menu("skill_page", page),
        )

    def _plugin_description_text(self, plugin_name: str) -> str:
        title = localized_text("settings_plugin_description_title", self.config["bot_language"]).format(
            plugin=self._format_plugin_title(plugin_name)
        )
        plugin = self._get_plugin_for_description(plugin_name)
        sections = []

        source = self._call_plugin_text(plugin, "get_source_name")
        if source:
            sections.append(
                localized_text("settings_plugin_source_label", self.config["bot_language"]).format(
                    source=self._settings_inline_text(source)
                )
            )

        help_text = self._call_plugin_text(plugin, "get_help_text")
        if help_text:
            sections.append(
                localized_text("plugins_menu_description_label", self.config["bot_language"]).format(
                    description=self._settings_inline_text(help_text)
                )
            )

        command_lines = self._plugin_command_description_lines(plugin)
        if command_lines:
            sections.append(
                localized_text("settings_plugin_commands_label", self.config["bot_language"])
                + "\n"
                + "\n".join(command_lines)
            )

        spec_lines = self._plugin_spec_description_lines(plugin)
        if spec_lines:
            sections.append(
                localized_text("settings_plugin_tools_label", self.config["bot_language"])
                + "\n"
                + "\n".join(spec_lines)
            )

        if not sections:
            sections.append(localized_text("settings_description_unavailable", self.config["bot_language"]))
        return self._settings_description_message(title, sections)

    def _skill_description_text(self, skill_name: str) -> str:
        info = self._skill_info(skill_name)
        display_name = str(info.get("name") or skill_name)
        title_name = display_name if display_name == skill_name else f"{display_name} ({skill_name})"
        title = localized_text("settings_skill_description_title", self.config["bot_language"]).format(
            skill=title_name
        )
        sections = []

        description = str(info.get("description") or "").strip()
        if description:
            sections.append(
                localized_text("plugins_menu_description_label", self.config["bot_language"]).format(
                    description=self._settings_inline_text(description)
                )
            )
        else:
            sections.append(localized_text("settings_description_unavailable", self.config["bot_language"]))

        for label_key, values_key in (
            ("settings_skill_scripts_label", "scripts"),
            ("settings_skill_agents_label", "agents"),
            ("settings_skill_references_label", "references"),
        ):
            values = self._skill_description_values(info.get(values_key) or [])
            if values:
                sections.append(
                    localized_text(label_key, self.config["bot_language"])
                    + "\n"
                    + "\n".join(self._settings_bullet_lines(values, max_items=8, max_chars=120))
                )

        return self._settings_description_message(title, sections)

    def _get_plugin_for_description(self, plugin_name: str):
        plugin_manager = getattr(self.openai, "plugin_manager", None)
        get_plugin = getattr(plugin_manager, "get_plugin", None)
        if callable(get_plugin):
            plugin = get_plugin(plugin_name)
            if plugin:
                return plugin
        instances = getattr(plugin_manager, "plugin_instances", {}) or {}
        return instances.get(plugin_name)

    def _skill_info(self, skill_name: str) -> dict:
        skills_plugin = self._settings_skills_plugin()
        available_skills = getattr(skills_plugin, "available_skills", {}) or {}
        info = available_skills.get(skill_name)
        return info if isinstance(info, dict) else {}

    @staticmethod
    def _skill_description_values(values) -> list[str]:
        result = []
        for value in values:
            if isinstance(value, dict):
                value = value.get("id") or value.get("name") or ""
            text = str(value or "").strip()
            if text:
                result.append(text)
        return result

    def _call_plugin_text(self, plugin, method_name: str) -> str:
        method = getattr(plugin, method_name, None)
        if not callable(method):
            return ""
        try:
            value = method()
        except Exception as exc:
            logger.warning(
                "Failed to read plugin setting description method=%s error=%s",
                method_name,
                log_exception_shape(exc),
            )
            return ""
        return str(value or "").strip()

    def _plugin_command_description_lines(self, plugin) -> list[str]:
        get_commands = getattr(plugin, "get_commands", None)
        if not callable(get_commands):
            return []
        try:
            commands = get_commands() or []
        except Exception as exc:
            logger.warning(
                "Failed to read plugin commands for settings description error=%s",
                log_exception_shape(exc),
            )
            return []
        lines = []
        for command in commands:
            if not isinstance(command, dict):
                continue
            name = str(command.get("command") or command.get("name") or "").strip()
            description = str(command.get("description") or "").strip()
            if not name and not description:
                continue
            title = (
                f"/{name}"
                if name
                else localized_text("settings_plugin_command_unknown", self.config["bot_language"])
            )
            lines.append(f"- {title}: {self._settings_inline_text(description)}" if description else f"- {title}")
        return self._settings_limited_lines(lines)

    def _plugin_spec_description_lines(self, plugin) -> list[str]:
        get_spec = getattr(plugin, "get_spec", None)
        if not callable(get_spec):
            return []
        try:
            specs = get_spec() or []
        except Exception as exc:
            logger.warning(
                "Failed to read plugin specs for settings description error=%s",
                log_exception_shape(exc),
            )
            return []
        lines = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            function_candidate = spec.get("function")
            function_spec = function_candidate if isinstance(function_candidate, dict) else spec
            name = str(function_spec.get("name") or "").strip()
            description = str(function_spec.get("description") or "").strip()
            if not name and not description:
                continue
            title = name or localized_text("settings_plugin_tool_unknown", self.config["bot_language"])
            lines.append(f"- {title}: {self._settings_inline_text(description)}" if description else f"- {title}")
        return self._settings_limited_lines(lines)

    @staticmethod
    def _settings_inline_text(value: str) -> str:
        return " ".join(str(value or "").split())

    @staticmethod
    def _settings_compact_text(value: str, max_chars: int) -> str:
        text = TelegramMenusMixin._settings_inline_text(value)
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    def _settings_description_message(self, title: str, sections: list[str]) -> str:
        text = title + "\n\n" + "\n\n".join(sections)
        if len(text) <= SETTINGS_DESCRIPTION_TEXT_MAX_CHARS:
            return text
        return text[: SETTINGS_DESCRIPTION_TEXT_MAX_CHARS - 3].rstrip() + "..."

    def _settings_bullet_lines(self, values, *, max_items: int, max_chars: int) -> list[str]:
        lines = [
            f"- {self._settings_compact_text(str(value), max_chars)}"
            for value in values
            if str(value).strip()
        ]
        return self._settings_limited_lines(lines, max_items=max_items)

    @staticmethod
    def _settings_limited_lines(lines: list[str], max_items: int = 8) -> list[str]:
        if len(lines) <= max_items:
            return lines
        remaining = len(lines) - max_items
        return lines[:max_items] + [f"- ... +{remaining}"]

    async def _toggle_plugin_setting(self, query, parts: list[str], user_id: int | None) -> None:
        if user_id is None:
            await query.answer()
            return
        page = self._settings_page(parts)
        plugins = self._available_plugin_names()
        item = self._settings_item(parts, plugins)
        if item is None:
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            return
        plugin = (getattr(self.openai.plugin_manager, "plugins", None) or {}).get(item)
        def update(settings):
            disabled = item not in set(normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING)))
            set_disabled_value(settings, USER_DISABLED_PLUGINS_SETTING, item, disabled)
            for legacy_id in getattr(plugin, "legacy_plugin_ids", ()):
                set_disabled_value(settings, USER_DISABLED_PLUGINS_SETTING, legacy_id, False)
            return disabled
        disabled = await self._db_call("update_user_settings", user_id, update)
        await query.answer(
            localized_text(
                "settings_plugin_disabled" if disabled else "settings_plugin_enabled",
                self.config["bot_language"],
            ).format(plugin=item)
        )
        await query.edit_message_text(
            text=localized_text("settings_plugins_choose", self.config["bot_language"]),
            reply_markup=await self._build_plugin_settings_menu(page, user_id),
        )

    async def _toggle_skill_setting(self, query, parts: list[str], user_id: int | None) -> None:
        if user_id is None:
            await query.answer()
            return
        page = self._settings_page(parts)
        skills = self._available_skill_names()
        item = self._settings_item(parts, skills)
        if item is None:
            await query.answer(localized_text("settings_item_stale", self.config["bot_language"]), show_alert=True)
            return
        def update(settings):
            disabled = item not in set(normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING)))
            set_disabled_value(settings, USER_DISABLED_SKILLS_SETTING, item, disabled)
            return disabled
        disabled = await self._db_call("update_user_settings", user_id, update)
        await query.answer(
            localized_text(
                "settings_skill_disabled" if disabled else "settings_skill_enabled",
                self.config["bot_language"],
            ).format(skill=item)
        )
        await query.edit_message_text(
            text=localized_text("settings_skills_choose", self.config["bot_language"]),
            reply_markup=await self._build_skill_settings_menu(page, user_id),
        )

    def _build_back_settings_menu(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        localized_text("settings_back", self.config["bot_language"]),
                        callback_data="settings:root",
                    )
                ]
            ]
        )

    async def reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE, error: bool = False):
        """
        Сброс контекста разговора и управление сессиями
        """
        # Проверяем, что effective_chat существует (не для inline queries)
        if not update.effective_chat:
            logger.warning("reset called without effective_chat (likely inline query)")
            return

        is_callback = bool(update.callback_query)

        # Получаем информацию о пользователе из callback_query или message
        if is_callback:
            if not await self._ensure_allowed(update, context, deny_mode="callback_edit"):
                return
        elif update.message:
            # Для обычных сообщений используем стандартную проверку
            if not await self._ensure_allowed(update, context):
                return
        else:
            logger.error("Neither callback_query nor message found in update")
            return

        if error:
            # Сброс из-за ошибки
            message_text = localized_text("reset_error", self.config["bot_language"])
            if is_callback:
                assert update.callback_query is not None
                await update.callback_query.edit_message_text(text=message_text)
            else:
                assert update.effective_message is not None
                await update.effective_message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=message_text,
                )
            return

        try:
            bot_language = await self._resolve_menu_language(update)
            conversation_key = get_conversation_key(update)
            # Получаем список сессий текущего conversation key
            sessions = await self._db_call("list_user_sessions", conversation_key)
            sessions.sort(key=lambda session: not session["is_active"])
            page = 0
            if is_callback and update.callback_query.data.startswith("session:page:"):
                try:
                    page = max(0, int(update.callback_query.data.split(":")[2]))
                except (IndexError, ValueError):
                    pass
            page = min(page, max(0, (len(sessions) - 1) // SESSION_MENU_PAGE_SIZE))

            # Создаем клавиатуру с кнопками управления сессиями
            busy_sessions = self._protected_session_ids(conversation_key)
            keyboard = []
            active_session = next((s for s in sessions if s["is_active"]), None)
            if active_session:
                preview_button = InlineKeyboardButton(
                    f"{localized_text('session_preview_active', self.config['bot_language'])}: "
                    f"{active_session['session_name'][:30]}{'…' if len(active_session['session_name']) > 30 else ''}",
                    callback_data=f"session:preview:{active_session['session_id']}",
                )
                keyboard.append([preview_button])

            # Добавляем кнопку создания новой сессии
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=localized_text("session_new", self.config["bot_language"]),
                        callback_data="session:new",
                    )
                ]
            )

            # Если есть существующие сессии, добавляем их в список
            if sessions:
                for session in sessions[page * SESSION_MENU_PAGE_SIZE:(page + 1) * SESSION_MENU_PAGE_SIZE]:
                    # Добавляем маркер активной сессии и информацию о режиме
                    session_name = session["session_name"]
                    if len(session_name) > 24:
                        session_name = session_name[:23] + "…"
                    session_name += f" · {localized_text('session_requests_short', bot_language).format(message_count=session['message_count'])}"
                    session_name += f"\n{localized_text('session_last_used_label', bot_language).format(updated_at=str(session.get('updated_at') or '—')[:16])}"

                    current_mode = self._localized_session_mode_display_name(session, bot_language)

                    # Формируем имя сессии с информацией о режиме и модели
                    if session["is_active"]:
                        session_name = f"✓ {session_name}"
                    else:
                        session_name = f"{session_name}"
                    if session["session_id"] in busy_sessions:
                        session_name = f"{localized_text('session_busy', bot_language)} {session_name}"
                    if current_mode:
                        session_name = f"{session_name}\n💫 {current_mode}"

                    # Добавляем кнопку для каждой сессии
                    keyboard.append(
                        [
                            InlineKeyboardButton(
                                text=session_name,
                                callback_data=f"session:switch:{session['session_id']}",
                            ),
                            InlineKeyboardButton(
                                text="🗑️",
                                callback_data=f"session:delete:{session['session_id']}",
                            ),
                        ]
                    )

            if len(sessions) > SESSION_MENU_PAGE_SIZE:
                navigation = []
                if page > 0:
                    navigation.append(InlineKeyboardButton("←", callback_data=f"session:page:{page - 1}"))
                if (page + 1) * SESSION_MENU_PAGE_SIZE < len(sessions):
                    navigation.append(InlineKeyboardButton("→", callback_data=f"session:page:{page + 1}"))
                keyboard.append(navigation)

            # Добавляем разделитель
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=localized_text("session_change_mode", self.config["bot_language"]),
                        callback_data="session:change_mode",
                    )
                ]
            )

            if len(self._configured_openai_models()) > 1:
                keyboard.append([InlineKeyboardButton(
                    text=localized_text("session_change_model", self.config["bot_language"]),
                    callback_data="session:change_model",
                )])

            # Добавляем кнопку экспорта сессий
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=localized_text("session_export", self.config["bot_language"]),
                        callback_data="session:export",
                    )
                ]
            )

            # Добавляем кнопку закрытия меню
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=localized_text("session_close_menu", self.config["bot_language"]),
                        callback_data="session:close",
                    )
                ]
            )

            reply_markup = InlineKeyboardMarkup(keyboard)

            # Формируем текст сообщения
            message_text = localized_text("session_management_title", self.config["bot_language"]) + "\n\n"
            if sessions:
                active_session = next((s for s in sessions if s["is_active"]), None)
                if active_session:
                    message_text += (
                        "🟢 " + localized_text("session_active_label", self.config["bot_language"]).format(
                            session_name=active_session["session_name"]
                        )
                        + "\n"
                    )
                    message_text += (
                        localized_text("session_messages_label", self.config["bot_language"]).format(
                            message_count=active_session["message_count"]
                        )
                        + "\n"
                    )

                    # Добавляем информацию о модели сессии
                    current_model = await self.openai.get_current_model_async(
                        conversation_key,
                        session_id=active_session.get("session_id"),
                    )
                    message_text += (
                        localized_text("session_model_label", self.config["bot_language"]).format(model=current_model)
                        + "\n"
                    )

                    current_mode = self._localized_session_mode_display_name(active_session, bot_language)
                    message_text += (
                        localized_text("session_mode_label", self.config["bot_language"]).format(mode=current_mode or "—")
                        + "\n"
                    )

                message_text += "\n" + localized_text("stats_sessions_total", self.config["bot_language"]).format(
                    current=len(sessions),
                    maximum=self.config.get("max_sessions", 5),
                )
            else:
                message_text += localized_text("session_no_active", self.config["bot_language"])
                current_model = await self.openai.get_current_model_async(conversation_key, session_id=None)
                message_text += "\n" + localized_text("session_model_label", self.config["bot_language"]).format(model=current_model)
                message_text += "\n" + localized_text("session_mode_label", self.config["bot_language"]).format(mode="—")
                message_text += "\n\n" + localized_text("stats_sessions_total", self.config["bot_language"]).format(
                    current=0, maximum=self.config.get("max_sessions", 5),
                )

            # Отправляем или редактируем сообщение в зависимости от типа обновления
            try:
                if is_callback:
                    assert update.callback_query is not None
                    await update.callback_query.edit_message_text(
                        text=message_text,
                        reply_markup=reply_markup,
                    )
                else:
                    assert update.effective_message is not None
                    await update.effective_message.reply_text(
                        message_thread_id=get_thread_id(update),
                        text=message_text,
                        reply_markup=reply_markup,
                    )
            except BadRequest as e:
                if "Message is not modified" not in str(e):
                    raise

        except Exception as e:
            logger.error("Error in reset error=%s", log_exception_shape(e))
            error_text = localized_text("session_management_error", self.config["bot_language"])
            if is_callback:
                try:
                    assert update.callback_query is not None
                    await update.callback_query.edit_message_text(text=error_text)
                except BadRequest as e:
                    if "Message is not modified" not in str(e):
                        raise
            else:
                assert update.effective_message is not None
                await update.effective_message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=error_text,
                )

    def _resolve_sync_language(self, bot_language: str | None = None) -> str:
        if bot_language and not is_auto_language(bot_language):
            return normalize_language(bot_language)
        cfg_lang = (getattr(self, "config", None) or {}).get("bot_language", "en")
        if is_auto_language(cfg_lang):
            return get_current_language()
        return normalize_language(cfg_lang)

    async def _resolve_menu_language(self, update: Update | None = None) -> str:
        if update is not None:
            getter = getattr(self, "_get_user_language_async", None)
            if callable(getter):
                try:
                    lang = await getter(update)
                    if lang:
                        return normalize_language(lang)
                except Exception:
                    pass
        return self._resolve_sync_language()

    def _localized_mode_name(
        self,
        mode_data: dict | None,
        mode_key: str | None = None,
        bot_language: str | None = None,
    ) -> str | None:
        if not isinstance(mode_data, dict):
            return mode_key
        lang = self._resolve_sync_language(bot_language)
        localized = get_localized_mode_field(mode_data, "name", lang).strip()
        if localized:
            return localized
        return str(mode_key).strip() if mode_key else None

    def _localized_mode_welcome_message(
        self,
        mode_data: dict | None,
        bot_language: str | None = None,
    ) -> str:
        if not isinstance(mode_data, dict):
            return ""
        lang = self._resolve_sync_language(bot_language)
        return get_localized_mode_field(mode_data, "welcome_message", lang)

    def _localized_session_mode_display_name(
        self,
        session: dict | None,
        bot_language: str | None = None,
    ) -> str | None:
        sys_msg_fn = getattr(self, "_system_message_from_session", None)
        mode_data_fn = getattr(self, "_mode_data_from_system_message", None)
        if callable(sys_msg_fn) and callable(mode_data_fn):
            mode_key, mode_data = mode_data_fn(sys_msg_fn(session))
            if isinstance(mode_data, dict):
                return self._localized_mode_name(mode_data, mode_key, bot_language)
        fallback_fn = getattr(self, "_session_mode_display_name", None)
        if callable(fallback_fn):
            return fallback_fn(session)
        return None

    def _build_mode_group_keyboard(
        self,
        chat_modes: dict,
        bot_language: str | None = None,
        session_id: str | None = None,
    ) -> InlineKeyboardMarkup:
        """Клавиатура со списком групп режимов + кнопка возврата к сессиям."""
        lang = self._resolve_sync_language(bot_language)
        default_group = localized_text("session_group_other", lang)
        mode_groups: dict[str, str] = {}
        for _mode_key, mode_data in chat_modes.items():
            if not isinstance(mode_data, dict):
                continue
            raw_group = str(mode_data.get("group") or default_group)
            display_group = get_localized_mode_field(mode_data, "group", lang) or raw_group
            if raw_group not in mode_groups:
                mode_groups[raw_group] = display_group

        keyboard = []
        for raw_group in sorted(mode_groups.keys()):
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=mode_groups[raw_group],
                        callback_data=f"promptgroup:{hashlib.sha256(str(session_id).encode()).hexdigest()[:16]}:{hashlib.sha256(raw_group.encode()).hexdigest()[:16]}",
                    )
                ]
            )

        keyboard.append(
            [
                InlineKeyboardButton(
                    text=localized_text("session_back_to_sessions", lang),
                    callback_data="session:back",
                )
            ]
        )

        return InlineKeyboardMarkup(keyboard)

    async def handle_prompt_selection(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Обрабатывает выбор промпта пользователем
        """
        query = require_query(update)
        if query is None:
            return
        await query.answer()

        if not await self._ensure_allowed(update, context, deny_mode="callback_edit"):
            return

        conversation_key = get_conversation_key(update)
        # Why: запись в self.openai.conversations[conversation_key] должна идти под
        # conversation_lock, иначе сталкивается с write'ами из process_message.
        conversation_lock = await self._get_conversation_lock(conversation_key)
        try:
            async with conversation_lock:
                if query.data.startswith("prompt:"):
                    async with self.openai.session_history_lock(conversation_key):
                        await self._handle_prompt_selection_locked(update, context, query, conversation_key)
                else:
                    await self._handle_prompt_selection_locked(update, context, query, conversation_key)
        finally:
            # Why: steering, принятый пока кнопка держала лок, иначе остался бы в очереди.
            await self._flush_steering_to_buffer(update.effective_chat.id)

    async def _handle_prompt_selection_locked(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        query,
        conversation_key,
    ):
        # Безопасное разделение данных с расширенной обработкой
        data_parts = query.data.split(":")
        action = data_parts[0] if data_parts else ""
        value = data_parts[1] if len(data_parts) > 1 else ""

        # Используем кешированные промпты
        chat_modes = self.get_chat_modes()
        bot_language = await self._resolve_menu_language(update)

        try:
            session_id = await self._db_call("get_active_session_id", conversation_key)
            token = hashlib.sha256(str(session_id).encode()).hexdigest()[:16]
            if len(data_parts) != 3 or data_parts[1] != token:
                await query.edit_message_text(localized_text("session_mode_stale", bot_language))
                return
            value = data_parts[2]
            if action == "promptgroup":
                # Показываем режимы выбранной группы
                default_group = localized_text("session_group_other", bot_language)
                display_group_title = value
                keyboard = []
                for mode_key, mode_data in chat_modes.items():
                    if not isinstance(mode_data, dict):
                        continue
                    raw_group = str(mode_data.get("group") or default_group)
                    localized_group = get_localized_mode_field(mode_data, "group", bot_language) or raw_group
                    if hashlib.sha256(raw_group.encode()).hexdigest()[:16] == value:
                        display_group_title = localized_group
                        mode_display = get_localized_mode_field(mode_data, "name", bot_language) or mode_key
                        keyboard.append(
                            [
                                InlineKeyboardButton(
                                    text=mode_display,
                                    callback_data=f"prompt:{token}:{hashlib.sha256(mode_key.encode()).hexdigest()[:16]}",
                                )
                            ]
                        )

                # Добавляем кнопку "Назад"
                keyboard.append(
                    [
                        InlineKeyboardButton(
                            text=localized_text("prompt_back_to_groups", bot_language),
                            callback_data=f"promptback:{token}:main",
                        )
                    ]
                )

                reply_markup = InlineKeyboardMarkup(keyboard)
                await query.edit_message_text(
                    text=localized_text("prompt_choose_from_group", bot_language).format(group=display_group_title),
                    reply_markup=reply_markup,
                )

            elif action == "promptback":
                # Возвращаемся к списку групп
                reply_markup = self._build_mode_group_keyboard(chat_modes, bot_language=bot_language, session_id=session_id)
                await query.edit_message_text(
                    text=localized_text("prompt_choose_group", bot_language),
                    reply_markup=reply_markup,
                )

            elif action == "prompt":
                matches = [key for key in chat_modes if hashlib.sha256(key.encode()).hexdigest()[:16] == value]
                mode = matches[0] if len(matches) == 1 else None
                if mode in chat_modes:
                    if not session_id:
                        try:
                            session_id = await self._db_call(
                                "create_session", user_id=conversation_key,
                                max_sessions=self.config.get("max_sessions", 5),
                                default_model=self._default_model(),
                                expected_pruned_session_ids=[],
                                expected_active_session_id=None,
                            )
                        except SessionCandidateChanged:
                            await query.edit_message_text(localized_text("session_mode_stale", bot_language))
                            return
                        if not session_id:
                            await query.edit_message_text(localized_text("session_create_failed", bot_language))
                            return

                    mode_data = chat_modes[mode]
                    # Получаем текущий контекст сессии
                    current_context = self.openai.history_snapshot(conversation_key)
                    if current_context is None or self.openai.history_session_id(conversation_key) != session_id:
                        # Cold cache — load from DB to avoid wiping existing history
                        saved_ctx, _, _, _, _ = await self._db_call(
                            "get_conversation_context",
                            conversation_key,
                            session_id,
                        )
                        messages = saved_ctx["messages"] if saved_ctx and "messages" in saved_ctx else []
                    else:
                        messages = current_context
                    self.openai.load_session(conversation_key, session_id, messages)

                    # Добавляем/заменяем системное сообщение и сохраняем настройки режима в базу данных
                    await self.openai.replace_system_message(
                        conversation_key,
                        mode_data.get("prompt_start", ""),
                        mode_key=mode,
                        parse_mode=mode_data.get("parse_mode", "HTML"),
                        temperature=mode_data.get("temperature"),
                        max_tokens_percent=mode_data.get("max_tokens_percent", 80),
                    )

                    # Возвращаемся в главное меню сессий
                    await self.reset(update, context)
                else:
                    await query.edit_message_text(
                        text=localized_text("prompt_select_error", self.config["bot_language"])
                    )
            else:
                # Обработка неизвестных callback-данных
                logger.warning(f"Неизвестный callback: {query.data}")
                await query.edit_message_text(
                    text=localized_text("generic_error_try_again", self.config["bot_language"])
                )
        except Exception as e:
            logger.error("Error in handle_prompt_selection error=%s", log_exception_shape(e))
            await query.edit_message_text(
                text=localized_text("generic_error_try_again", self.config["bot_language"])
            )

    async def handle_plugins_menu(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Показывает меню плагинов с командами."""
        if not await self._ensure_allowed(update, context):
            return

        message = require_message(update)
        if message is None:
            return

        bot_language = self.config["bot_language"]
        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        disabled_plugins = self.openai.plugin_manager.disabled_plugins_for_user(user_id)
        plugin_commands = self.openai.plugin_manager.build_bot_commands()["plugin_commands"]
        menu_entries = [
            cmd
            for cmd in plugin_commands
            if cmd.get("add_to_menu")
            and cmd.get("command")
            and cmd.get("description")
            and cmd.get("plugin_name") not in disabled_plugins
        ]
        self.plugin_menu_entries = menu_entries
        if user_id is not None:
            self._user_plugin_menu_entries[user_id] = menu_entries
        if not self._resolve_menu_entries(user_id):
            await message.reply_text(localized_text("plugins_menu_no_plugins", bot_language))
            return

        reply_markup = self._build_plugins_menu(page=0, plugin=None, user_id=user_id)
        await message.reply_text(
            localized_text("plugins_menu_plugins_title", bot_language),
            reply_markup=reply_markup,
        )

    async def _resolve_plugin_command_or_reply(
        self,
        query,
        plugin_name: str,
        cmd_id: str,
        user_id,
        bot_language: str,
    ) -> dict | None:
        cmd = self._get_plugin_command(plugin_name, cmd_id, user_id=user_id)
        if not cmd:
            await query.edit_message_text(localized_text("plugins_menu_command_unavailable", bot_language))
            return None
        if self.openai.plugin_manager.is_plugin_disabled_for_user(plugin_name, user_id):
            await query.edit_message_text(
                localized_text("settings_plugin_disabled", bot_language).format(plugin=plugin_name)
            )
            return None
        return cmd

    async def handle_plugin_menu_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик выбора команды из меню плагинов."""
        query = require_query(update)
        if query is None:
            return
        await query.answer()
        if not await self._ensure_allowed(update, context, deny_mode="callback_edit"):
            return

        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        assert query.data is not None
        data = query.data.split(":")
        if len(data) < 2:
            return
        bot_language = self.config["bot_language"]
        action = data[1]
        if action == "close":
            assert context.user_data is not None
            accessible_message = require_accessible_message(query)
            assert accessible_message is not None
            pending_requests = context.user_data.get("plugin_menu_pending", {})
            menu_id = getattr(accessible_message, "message_id", None)
            chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
            for key, pending in list(pending_requests.items()):
                if isinstance(key, tuple) and key[:2] == (user_id, chat_id) and pending.get("menu_id") == menu_id:
                    pending_requests.pop(key, None)
            await accessible_message.delete()
            return

        if action == "page" and len(data) == 4:
            scope = data[2]
            try:
                page = int(data[3])
            except ValueError:
                return
            if scope == "root":
                reply_markup = self._build_plugins_menu(page=page, plugin=None, user_id=user_id)
                await query.edit_message_text(
                    localized_text("plugins_menu_plugins_title", bot_language),
                    reply_markup=reply_markup,
                )
            else:
                reply_markup = self._build_plugins_menu(page=page, plugin=scope, user_id=user_id)
                await query.edit_message_text(
                    localized_text("plugins_menu_plugin_title", bot_language).format(
                        plugin=self._format_plugin_title(scope)
                    ),
                    reply_markup=reply_markup,
                )
            return

        if action == "plugin" and len(data) == 3:
            plugin_name = data[2]
            reply_markup = self._build_plugins_menu(page=0, plugin=plugin_name, user_id=user_id)
            await query.edit_message_text(
                localized_text("plugins_menu_plugin_title", bot_language).format(
                    plugin=self._format_plugin_title(plugin_name)
                ),
                reply_markup=reply_markup,
            )
            return

        if action == "input" and len(data) == 4:
            plugin_name = data[2]
            cmd_id = data[3]
            cmd = await self._resolve_plugin_command_or_reply(query, plugin_name, cmd_id, user_id, bot_language)
            if cmd is None:
                return
            accessible_message = require_accessible_message(query)
            assert accessible_message is not None
            prompt_message = await accessible_message.reply_text(
                localized_text("plugins_menu_enter_params_prompt", bot_language).format(
                    command=cmd.get("command") or cmd.get("name") or "",
                    args=cmd.get("args", ""),
                ),
                reply_markup=ForceReply(selective=True),
            )
            assert context.user_data is not None
            chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
            key = (user_id, chat_id, prompt_message.message_id)
            context.user_data.setdefault("plugin_menu_pending", {})[key] = {
                "plugin": plugin_name,
                "cmd_id": cmd_id,
                "menu_id": getattr(accessible_message, "message_id", None),
            }
            return

        if action != "cmd" or len(data) != 4:
            return
        plugin_name = data[2]
        cmd_id = data[3]
        cmd = await self._resolve_plugin_command_or_reply(query, plugin_name, cmd_id, user_id, bot_language)
        if cmd is None:
            return

        if cmd.get("args"):
            back_page = self._get_page_for_command_id(cmd_id)
            keyboard = [
                [
                    InlineKeyboardButton(
                        localized_text("plugins_menu_enter_params", bot_language),
                        callback_data=f"pluginmenu:input:{plugin_name}:{cmd_id}",
                    )
                ],
                [
                    InlineKeyboardButton(
                        localized_text("plugins_menu_back", bot_language),
                        callback_data=f"pluginmenu:page:{plugin_name}:{back_page}",
                    )
                ],
                [
                    InlineKeyboardButton(
                        f"❌ {localized_text('settings_close', bot_language)}",
                        callback_data="pluginmenu:close",
                    )
                ],
            ]
            await query.edit_message_text(
                localized_text("plugins_menu_usage", bot_language).format(
                    command=cmd.get("command") or cmd.get("name") or "",
                    args=cmd.get("args", ""),
                )
                + "\n"
                + localized_text("plugins_menu_description_label", bot_language).format(
                    description=cmd.get("description", "")
                ),
                reply_markup=InlineKeyboardMarkup(keyboard),
            )
            return

        try:
            await self.handle_plugin_command(update, context, cmd)
        except Exception as e:
            logger.error("Plugin menu command failed error=%s", log_exception_shape(e))
            await query.edit_message_text(localized_text("generic_error_try_again", bot_language))

    async def handle_plugin_menu_args_reply(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик ответов на запрос параметров команд плагинов."""
        message = require_message(update)
        if message is None:
            return

        assert context.user_data is not None
        pending_requests = context.user_data.get("plugin_menu_pending", {})
        reply_user_id = getattr(getattr(update, "effective_user", None), "id", None)
        chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
        reply_id = getattr(message.reply_to_message, "message_id", None)
        key = (reply_user_id, chat_id, reply_id)
        pending = pending_requests.get(key)
        is_plugin_menu_reply = pending is not None
        if not is_plugin_menu_reply:
            if not filters.COMMAND.check_update(update):
                await self.prompt(update, context)
            return

        if not await self._ensure_allowed(update, context):
            return

        pending = pending_requests.pop(key, None)
        if pending is None:
            return
        plugin_name = pending.get("plugin")
        cmd = self._get_plugin_command(plugin_name, pending.get("cmd_id"), user_id=reply_user_id) if plugin_name else None
        if not cmd:
            await message.reply_text(
                localized_text("plugins_menu_command_unavailable", self.config["bot_language"])
            )
            return

        context.args = message.text.split() if message.text else []
        await self.handle_plugin_command(update, context, cmd)

    def _build_plugins_menu(self, page: int = 0, plugin: str | None = None, user_id=None) -> InlineKeyboardMarkup:
        # items — list[str] (имена плагинов) при plugin=None, иначе list[tuple[str, dict]]
        # (id команды, спека); форма определяется тем же условием ниже, поэтому здесь
        # достаточно широкой аннотации.
        items: list[Any]
        if plugin is None:
            items = list(self._get_plugins_list(user_id=user_id))
        else:
            items = list(self._get_plugin_commands(plugin, user_id=user_id))
        page_size = max(1, self.plugin_menu_page_size)
        total_pages = (len(items) + page_size - 1) // page_size
        page = max(0, min(page, total_pages - 1))
        start = page * page_size
        end = start + page_size

        keyboard = []
        if plugin is None:
            for plugin_name in items[start:end]:
                title = self._format_plugin_title(plugin_name)
                keyboard.append(
                    [
                        InlineKeyboardButton(
                            title,
                            callback_data=f"pluginmenu:plugin:{plugin_name}",
                        )
                    ]
                )
        else:
            for idx, cmd in items[start:end]:
                cmd_name = cmd.get("command") or cmd.get("name") or ""
                title = f"/{cmd_name} — {cmd.get('description', '')}"
                keyboard.append(
                    [
                        InlineKeyboardButton(
                            title,
                            callback_data=f"pluginmenu:cmd:{plugin}:{idx}",
                        )
                    ]
                )

        nav_row = []
        if page > 0:
            scope = "root" if plugin is None else plugin
            nav_row.append(InlineKeyboardButton("⬅️", callback_data=f"pluginmenu:page:{scope}:{page - 1}"))
        if page < total_pages - 1:
            scope = "root" if plugin is None else plugin
            nav_row.append(InlineKeyboardButton("➡️", callback_data=f"pluginmenu:page:{scope}:{page + 1}"))
        if plugin is not None:
            nav_row.append(
                InlineKeyboardButton(
                    localized_text("plugins_menu_back", self.config["bot_language"]),
                    callback_data="pluginmenu:page:root:0",
                )
            )
        if nav_row:
            keyboard.append(nav_row)
        keyboard.append(
            [
                InlineKeyboardButton(
                    f"❌ {localized_text('settings_close', self.config['bot_language'])}",
                    callback_data="pluginmenu:close",
                )
            ]
        )
        return InlineKeyboardMarkup(keyboard)

    def _get_plugins_list(self, user_id=None) -> list[str]:
        entries = self._resolve_menu_entries(user_id)
        return sorted({cmd.get("plugin_name") for cmd in entries if cmd.get("plugin_name")})

    def _get_plugin_commands(self, plugin_name: str, user_id=None) -> list[tuple[str, dict]]:
        entries = self._resolve_menu_entries(user_id)
        commands = [cmd for cmd in entries if cmd.get("plugin_name") == plugin_name]
        return [(str(i), cmd) for i, cmd in enumerate(commands)]

    def _get_plugin_command(self, plugin_name: str, cmd_id: str, user_id=None) -> dict | None:
        try:
            idx = int(cmd_id)
        except ValueError:
            return None
        entries = self._resolve_menu_entries(user_id)
        commands = [cmd for cmd in entries if cmd.get("plugin_name") == plugin_name]
        if 0 <= idx < len(commands):
            return commands[idx]
        return None

    def _format_plugin_title(self, plugin_name: str) -> str:
        return plugin_name.replace("_", " ").strip()

    def _get_page_for_command_id(self, cmd_id: str) -> int:
        try:
            idx = int(cmd_id)
        except ValueError:
            return 0
        page_size = max(1, self.plugin_menu_page_size)
        return idx // page_size

    def _resolve_menu_entries(self, user_id) -> list:
        """Return per-user menu entries when available, else fall back to global default."""
        per_user = getattr(self, "_user_plugin_menu_entries", {})
        if user_id is not None and user_id in per_user:
            return per_user[user_id]
        return self.plugin_menu_entries

    async def _export_session_markdown(self, query, conversation_key, session_id: str) -> None:
        language = self.config["bot_language"]
        filepath = None
        error_key = None
        try:
            session = await self._db_call("get_session_details", conversation_key, session_id)
            if not session:
                error_key = "session_not_found"
            else:
                context_result = await self._db_call(
                    "get_conversation_context",
                    conversation_key,
                    session_id=session_id,
                    default_model=self._default_model(),
                )
                stored, _, _, _, _ = context_result
                messages = stored.get("messages", []) if isinstance(stored, dict) else []
                files = await self._session_files_for_transcript(session_id)
                transcript = render_session_transcript(
                    session_name=session.get("session_name"),
                    created_at=str(session.get("created_at") or ""),
                    messages=messages,
                    files=files,
                    user_label=localized_text("session_transcript_user", language),
                    assistant_label=localized_text("session_transcript_assistant", language),
                    files_label=localized_text("session_transcript_files", language),
                    attachment_label=localized_text("session_preview_attachment", language),
                    created_label=localized_text("session_transcript_created", language),
                )
                if transcript is None:
                    error_key = "session_export_md_empty"
                else:
                    export_dir = os.path.join(os.getcwd(), "exports")
                    safe_id = "".join(ch for ch in str(session_id) if ch.isalnum() or ch in "-_")[:36] or "session"
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    filepath = os.path.join(export_dir, f"{safe_id}_{stamp}.md")
                    await asyncio.to_thread(_write_text_file, filepath, transcript)
                    file_bytes = await asyncio.to_thread(_read_file_bytes_for_telegram, filepath)
                    await query.message.reply_document(
                        document=file_bytes,
                        filename=transcript_download_name(session.get("session_name")),
                        caption=localized_text("session_export_md_done", language),
                    )
        except Exception as exc:
            logger.error("Session markdown export failed error=%s", log_exception_shape(exc))
            error_key = "session_export_md_failed"
        finally:
            if filepath:
                try:
                    await asyncio.to_thread(os.remove, filepath)
                except OSError as exc:
                    logger.warning("Failed to remove session markdown error=%s", log_exception_shape(exc))
        if error_key:
            await query.edit_message_text(
                localized_text(error_key, language),
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(
                    localized_text("session_back_to_sessions", language),
                    callback_data="session:back",
                )]]),
            )

    async def _session_files_for_transcript(self, session_id: str) -> list:
        try:
            listed = await self._db_call("list_session_files", session_id, 10000)
        except Exception as exc:
            logger.warning("Session file list failed for markdown export error=%s", log_exception_shape(exc))
            return []
        return listed if isinstance(listed, list) else []

    async def handle_session_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Обработчик callback-запросов для управления сессиями.
        """
        query = require_query(update)
        if query is None:
            return
        await query.answer()

        if not await self._ensure_allowed(update, context, deny_mode="callback_edit"):
            return

        conversation_key = get_conversation_key(update)
        busy_sessions = self._protected_session_ids(conversation_key)
        action, _, session_id = query.data.removeprefix("session:").partition(":")
        action = "delete_confirm" if action == "delok" else action
        session_id = session_id.split(":", 1)[0]
        if action in {"delete", "delete_confirm"} and session_id in busy_sessions:
            await query.message.reply_text(localized_text("session_delete_busy", self.config["bot_language"]))
            return
        create_while_running = False
        try:
            async with AsyncExitStack() as locks:
                if action in {"new", "new_confirm"}:
                    menu_lock = await self._get_conversation_lock(("session:new", conversation_key))
                    await locks.enter_async_context(menu_lock)
                    create_while_running = bool(self._protected_session_ids(conversation_key))
                if not create_while_running:
                    conversation_lock = await self._get_conversation_lock(conversation_key)
                    await locks.enter_async_context(conversation_lock)
                if action in {"switch", "delete_confirm"}:
                    await locks.enter_async_context(self.openai.session_history_lock(conversation_key))
                return await self._handle_session_callback_locked(
                    update,
                    context,
                    query,
                    conversation_key,
                    create_while_running=create_while_running,
                )
        finally:
            # Why: steering, принятый пока кнопка держала лок, иначе остался бы в очереди.
            if not create_while_running:
                await self._flush_steering_to_buffer(update.effective_chat.id)

    def _configured_openai_models(self) -> list[str]:
        get_model_choices = getattr(self.openai, "get_model_choices", None)
        if callable(get_model_choices):
            return get_model_choices()

        config = getattr(self.openai, "config", {}) or {}
        return parse_model_choices(config.get("model_choices"), config.get("model") or "")

    async def _show_session_model_selection(self, query, conversation_key) -> None:
        models = self._configured_openai_models()
        if not models:
            await query.edit_message_text(text="No models configured in OPENAI_MODEL.")
            return

        session_id = await self._db_call("get_active_session_id", conversation_key)
        session = await self._db_call("get_session_details", conversation_key, session_id) if session_id else None
        current_model = await self.openai.get_current_model_async(conversation_key, session_id=session_id)
        session_token = hashlib.sha256(str(session_id).encode()).hexdigest()[:16]
        keyboard = [
            [
                InlineKeyboardButton(
                    text=f"{'✓ ' if model == current_model else ''}{model}",
                    callback_data=f"session:set_model_id:{session_token}:{hashlib.sha256(model.encode()).hexdigest()[:16]}",
                )
            ]
            for model in models
        ]
        keyboard.append(
            [
                InlineKeyboardButton(
                    text=localized_text("session_back_to_sessions", self.config["bot_language"]),
                    callback_data="session:back",
                )
            ]
        )

        await query.edit_message_text(
            text=localized_text("session_model_selection", self.config["bot_language"]).format(
                session_name=(session or {}).get("session_name") or localized_text("session_model_unnamed", self.config["bot_language"]),
                model=current_model,
            ),
            reply_markup=InlineKeyboardMarkup(keyboard),
        )

    async def _handle_session_callback_locked(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        query,
        conversation_key,
        *,
        create_while_running: bool = False,
    ):
        data = query.data.split(":")
        action = "delete_confirm" if data[1] == "delok" else data[1]

        # Существующие действия...
        if action == "preview":
            session_id = data[2]

            # Получаем детали сессии
            session = await self._db_call("get_session_details", conversation_key, session_id)
            if not session:
                await query.edit_message_text(localized_text("session_not_found", self.config["bot_language"]))
                return

            # Получаем все сообщения сессии
            context_messages = await self._db_call(
                "get_conversation_context",
                conversation_key,
                session_id=session_id,
                default_model=self._default_model(),
            )

            # Получаем список сообщений из контекста
            context_messages, _, _, _, _ = context_messages
            context_messages = context_messages.get("messages", [])

            # Оставляем последние реплики, чтобы текст помещался в Telegram.
            header = localized_text("session_preview_title", self.config["bot_language"]).format(
                session_name=session["session_name"][:200]
            ) + "\n\n"
            lines = []
            for msg in context_messages:
                if msg.get("role") not in {"user", "assistant"}:
                    continue
                content = msg.get("content")
                if content is None:
                    continue
                if isinstance(content, list):
                    content = " ".join(
                        part.get("text", "") if part.get("type") == "text"
                        else localized_text("session_preview_attachment", self.config["bot_language"])
                        for part in content
                    )
                if not content and msg.get("role") == "assistant":
                    continue
                role = "🤖" if msg.get("role") == "assistant" else "👤"
                lines.append(f"{role} {content[:200]}{'...' if len(content) > 200 else ''}\n")
            footer = "\n" + localized_text("session_preview_total_messages", self.config["bot_language"]).format(count=len(lines))
            footer += "\n" + localized_text("session_preview_created_at", self.config["bot_language"]).format(
                created_at=session["created_at"]
            )
            visible = []
            for line in reversed(lines):
                hidden = len(lines) - len(visible) - 1
                hidden_text = (localized_text("session_preview_hidden_messages", self.config["bot_language"]).format(
                    count=hidden
                ) + "\n") if hidden else ""
                candidate = header + hidden_text + line + "".join(visible) + footer
                if len(candidate.encode("utf-16-le")) // 2 > 4096:
                    break
                visible.insert(0, line)
            hidden = len(lines) - len(visible)
            hidden_text = (localized_text("session_preview_hidden_messages", self.config["bot_language"]).format(
                count=hidden
            ) + "\n") if hidden else ""
            preview_text = header + hidden_text + "".join(visible) + footer

            keyboard = [
                [
                    InlineKeyboardButton(
                        localized_text("session_export_md", self.config["bot_language"]),
                        callback_data=f"session:export_md:{session_id}",
                    )
                ],
                [
                    InlineKeyboardButton(
                        localized_text("session_back_to_sessions_label", self.config["bot_language"]),
                        callback_data="session:back",
                    )
                ],
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)

            await query.edit_message_text(preview_text, reply_markup=reply_markup)
            return

        if action == "export_md":
            await self._export_session_markdown(query, conversation_key, data[2] if len(data) > 2 else "")
            return

        try:
            if action == "close":
                # Просто удаляем сообщение
                await query.message.delete()
                return

            # Остальной существующий код остается без изменений
            if action in {"new", "new_confirm"}:
                max_sessions = self.config.get("max_sessions", 5)
                session_ids = await self._db_call(
                    "get_oldest_session_ids_for_limit", conversation_key, max_sessions=max_sessions,
                    exclude_session_ids=sorted(self._protected_session_ids(conversation_key)) or None,
                )
                total = await self._db_call("count_user_sessions", conversation_key)
                if total - len(session_ids) >= max_sessions:
                    raise SessionInUseError("Session limit reached while requests are running")
                details = [await self._db_call("get_session_details", conversation_key, sid) for sid in session_ids]
                if any(detail is None for detail in details):
                    raise SessionCandidateChanged()
                versions = {sid: detail["version"] for sid, detail in zip(session_ids, details)}
                token = hashlib.sha256(repr(sorted(versions.items())).encode()).hexdigest()[:16]
                if action == "new" and session_ids:
                    sessions = await self._db_call("list_user_sessions", conversation_key)
                    names = {session["session_id"]: session["session_name"] for session in sessions}
                    await query.edit_message_text(
                        localized_text("session_replace_confirm", self.config["bot_language"]).format(
                            session_name=", ".join(names.get(sid, sid) for sid in session_ids)
                        ),
                        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(
                            localized_text("session_replace_yes", self.config["bot_language"]),
                            callback_data=f"session:new_confirm:{token}",
                        ), InlineKeyboardButton(
                            localized_text("session_replace_cancel", self.config["bot_language"]),
                            callback_data="session:back",
                        )]]),
                    )
                    return
                if action == "new_confirm" and (len(data) != 3 or data[2] != token or not session_ids):
                    raise SessionCandidateChanged()
                active_session_id = await self._db_call("get_active_session_id", conversation_key) if session_ids else None
                snapshots = [await self._snapshot_session_before_delete(
                    conversation_key, old_session_id, was_active=old_session_id == active_session_id,
                ) for old_session_id in session_ids]
                session_id = await self._db_call(
                    "create_session",
                    user_id=conversation_key,
                    max_sessions=max_sessions,
                    default_model=self._default_model(),
                    expected_pruned_session_ids=session_ids,
                    expected_pruned_versions=versions,
                    **({"expected_active_session_id": active_session_id} if session_ids else {}),
                )

                if not session_id:
                    await query.edit_message_text(
                        text=localized_text("session_create_failed", self.config["bot_language"])
                    )
                    return

                for old_session_id, snapshot in zip(session_ids, snapshots):
                    if snapshot is not None:
                        await self._dispatch_session_before_delete(conversation_key, old_session_id, snapshot=snapshot)

                # Новая запись уже содержит начальную историю. Текущий запрос
                # должен сохранить свой контекст до завершения.
                if not create_while_running:
                    await self.openai.reset_chat_history(
                        chat_id=conversation_key,
                        content="",
                        session_id=session_id,
                    )
                await self.reset(update, context)  # Обновляем список сессий

            elif action == "switch":
                # Переключаемся на выбранную сессию
                session_id = data[2]
                if not await self._db_call("switch_active_session", conversation_key, session_id):
                    await query.edit_message_text(localized_text("session_not_found", self.config["bot_language"]))
                    return
                current_context, parse_mode, temperature, max_tokens_percent, _ = await self._db_call(
                    "get_conversation_context", conversation_key, session_id,
                )
                if current_context and "messages" in current_context:
                    self.openai.load_session(conversation_key, session_id, current_context["messages"])
                await self.reset(update, context)  # Обновляем список сессий

            elif action in {"delete", "delete_confirm"}:
                session_id = data[2]
                session = await self._db_call("get_session_details", conversation_key, session_id)
                if not session:
                    await query.edit_message_text(localized_text("session_not_found", self.config["bot_language"]))
                    return
                async def show_delete_confirmation(details, stale=False):
                    language = self.config["bot_language"]
                    text = (localized_text("session_delete_stale", language) + "\n" if stale else "")
                    text += (localized_text("session_delete_confirm", language) + "\n"
                             + localized_text("stats_session_name", language).format(session_name=details.get("session_name", "")) + "\n"
                             + localized_text("stats_session_messages", language).format(message_count=details.get("message_count", 0)))
                    token = hashlib.sha256(str(details["version"]).encode()).hexdigest()[:12]
                    await query.edit_message_text(text, reply_markup=InlineKeyboardMarkup([[
                        InlineKeyboardButton(localized_text("session_delete_yes", language), callback_data=f"session:delok:{session_id}:{token}"),
                        InlineKeyboardButton(localized_text("action_cancel", language), callback_data="session:back"),
                    ]]))

                token = hashlib.sha256(str(session["version"]).encode()).hexdigest()[:12]
                if action == "delete" or len(data) != 4 or data[3] != token:
                    await show_delete_confirmation(session, stale=action == "delete_confirm")
                    return
                if session_id in self._protected_session_ids(conversation_key):
                    raise SessionInUseError("The session is in use")
                snapshot = await self._snapshot_session_before_delete(
                    conversation_key, session_id, was_active=bool(session['is_active']),
                )
                try:
                    await self._db_call("delete_session", conversation_key, session_id, default_model=self._default_model(), expected_version=session["version"])
                except SessionCandidateChanged:
                    session = await self._db_call("get_session_details", conversation_key, session_id)
                    if not session:
                        await query.edit_message_text(localized_text("session_not_found", self.config["bot_language"]))
                        return
                    await show_delete_confirmation(session, stale=True)
                    return
                if snapshot is not None:
                    await self._dispatch_session_before_delete(conversation_key, session_id, snapshot=snapshot)
                # Получаем контекст активной сессии
                session_id = await self._db_call("get_active_session_id", conversation_key)
                current_context, _, _, _, _ = await self._db_call(
                    "get_conversation_context",
                    conversation_key,
                    session_id,
                    default_model=self._default_model(),
                )
                if current_context and "messages" in current_context:
                    self.openai.load_session(conversation_key, session_id, current_context["messages"])
                await self.reset(update, context)  # Обновляем список сессий

            elif action == "change_mode":
                # Показываем меню выбора режима для текущей сессии
                # Используем кешированные режимы
                chat_modes = self.get_chat_modes()
                bot_language = await self._resolve_menu_language(update)
                session_id = await self._db_call("get_active_session_id", conversation_key)
                reply_markup = self._build_mode_group_keyboard(chat_modes, bot_language=bot_language, session_id=session_id)
                await query.edit_message_text(
                    text=localized_text("session_choose_mode_group", bot_language),
                    reply_markup=reply_markup,
                )

            elif action == "change_model":
                await self._show_session_model_selection(query, conversation_key)

            elif action == "set_model_id":
                session_id = await self._db_call("get_active_session_id", conversation_key)
                session_token = hashlib.sha256(str(session_id).encode()).hexdigest()[:16]
                models = self._configured_openai_models()
                matches = [model for model in models if len(data) == 4 and data[2] == session_token
                           and hashlib.sha256(model.encode()).hexdigest()[:16] == data[3]]
                if len(matches) != 1:
                    await self._show_session_model_selection(query, conversation_key)
                    return
                if not session_id:
                    session_id = await self._db_call(
                        "create_session", user_id=conversation_key,
                        max_sessions=self.config.get("max_sessions", 5),
                        default_model=self._default_model(),
                        expected_pruned_session_ids=[], expected_active_session_id=None,
                    )
                    if not session_id:
                        await query.edit_message_text(localized_text("session_create_failed", self.config["bot_language"]))
                        return
                await self._db_call("save_user_model", conversation_key, matches[0])
                await self.reset(update, context)

            elif action == "set_model":
                await self._show_session_model_selection(query, conversation_key)

            elif action in {"back", "page"}:
                # Возвращаемся к списку сессий
                await self.reset(update, context)

            elif action == "export":
                error_key = None
                filepath = None
                try:
                    filepath = await self._db_call("export_sessions_to_yaml", conversation_key)
                    if filepath:
                        file_bytes = await asyncio.to_thread(_read_file_bytes_for_telegram, filepath)
                        await query.message.reply_document(
                            document=file_bytes,
                            filename=os.path.basename(filepath),
                            caption=localized_text("session_export_done", self.config["bot_language"]),
                        )
                    else:
                        error_key = "session_export_failed"
                except Exception as e:
                    logger.error("Session export failed error=%s", log_exception_shape(e))
                    error_key = "session_export_error"
                finally:
                    if filepath:
                        try:
                            await asyncio.to_thread(os.remove, filepath)
                        except OSError as e:
                            logger.warning("Failed to remove exported session file error=%s", log_exception_shape(e))
                if error_key:
                    await query.edit_message_text(
                        localized_text(error_key, self.config["bot_language"]),
                        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(
                            localized_text("session_back_to_sessions", self.config["bot_language"]),
                            callback_data="session:back",
                        )]]),
                    )
                else:
                    await self.reset(update, context)
        except SessionCandidateChanged:
            await query.edit_message_text(localized_text("session_replace_stale", self.config["bot_language"]))
        except SessionInUseError:
            key = "session_delete_busy" if action in {"delete", "delete_confirm"} else "session_limit_busy"
            await query.message.reply_text(localized_text(key, self.config["bot_language"]))
        except Exception as e:
            logger.error("Error in handle_session_callback error=%s", log_exception_shape(e))
            await query.edit_message_text(
                text=localized_text("session_management_error", self.config["bot_language"])
            )
