from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.chat_modes_registry import ChatModesRegistry, get_localized_mode_field
from bot.i18n import reset_current_language, set_current_language
from bot.plugins.hindsight_memory import HindsightMemoryPlugin
from bot.plugins.hooks import SettingsMenuPayload
from bot.telegram.menus_controller import TelegramMenusMixin


REPO_ROOT = Path(__file__).resolve().parents[1]
CHAT_MODES_PATH = REPO_ROOT / "bot" / "chat_modes.yml"
TRANSLATIONS_PATH = REPO_ROOT / "translations.json"

EXPECTED_MODES = {
    "assistant",
    "skills_agent",
    "school_tutor",
    "english_tutor",
    "psychologist",
}


class _FakeHindsightClient:
    enabled = True

    async def stats(self, bank_id):
        return {"memory_count": 5, "bank_id": bank_id}

    async def list_memories(self, bank_id, **kwargs):
        return {"items": [], "bank_id": bank_id}


def _make_active_hindsight_plugin(bot_language: str = "en") -> HindsightMemoryPlugin:
    plugin = HindsightMemoryPlugin()
    plugin.initialize(
        openai=SimpleNamespace(config={"bot_language": bot_language}),
        plugin_config={
            "hindsight_base_url": "http://localhost:8888",
            "hindsight_api_token": "test-token",
        },
    )
    plugin.client = _FakeHindsightClient()
    return plugin


def test_chat_modes_have_ru_and_en_i18n_fields_and_untouched_prompts():
    registry = ChatModesRegistry(str(CHAT_MODES_PATH))
    modes = registry.all_modes()

    assert set(modes.keys()) == EXPECTED_MODES

    for mode_key, mode_data in modes.items():
        # Legacy fields remain intact for backwards compatibility
        assert mode_data.get("name"), f"{mode_key} missing legacy name"
        assert mode_data.get("welcome_message"), f"{mode_key} missing legacy welcome_message"
        assert mode_data.get("prompt_start"), f"{mode_key} missing prompt_start"

        # Localized user-visible fields exist for both ru and en
        for field in ("name", "group", "welcome_message"):
            i18n_map = mode_data.get(f"{field}_i18n")
            assert isinstance(i18n_map, dict), f"{mode_key} missing {field}_i18n"
            assert i18n_map.get("ru"), f"{mode_key} missing {field}_i18n.ru"
            assert i18n_map.get("en"), f"{mode_key} missing {field}_i18n.en"

            assert get_localized_mode_field(mode_data, field, "ru") == i18n_map["ru"]
            assert get_localized_mode_field(mode_data, field, "en") == i18n_map["en"]
            assert get_localized_mode_field(mode_data, field, "fr") == i18n_map["en"]

        # Prompt start stays untouched (still Russian system prompt)
        assert "prompt_start_i18n" not in mode_data


def test_get_localized_mode_field_fallback_chain():
    mode_with_i18n = {
        "name": "Legacy Name",
        "name_i18n": {"ru": "Русское имя", "en": "English Name"},
    }
    assert get_localized_mode_field(mode_with_i18n, "name", "ru") == "Русское имя"
    assert get_localized_mode_field(mode_with_i18n, "name", "ru-RU") == "Русское имя"
    assert get_localized_mode_field(mode_with_i18n, "name", "en") == "English Name"
    assert get_localized_mode_field(mode_with_i18n, "name", "de") == "English Name"

    mode_legacy_only = {"name": "Legacy Only"}
    assert get_localized_mode_field(mode_legacy_only, "name", "ru") == "Legacy Only"
    assert get_localized_mode_field(mode_legacy_only, "missing", "en") == ""
    assert get_localized_mode_field({}, "name", "en") == ""


def test_menus_controller_localizes_mode_groups_and_names():
    class _DummyMenus(TelegramMenusMixin):
        def __init__(self, lang: str):
            self.config = {"bot_language": lang}
            self._modes = ChatModesRegistry(str(CHAT_MODES_PATH)).all_modes()

        def get_chat_modes(self):
            return self._modes

        def _system_message_from_session(self, session):
            return (session or {}).get("system_message")

        def _mode_data_from_system_message(self, system_message):
            if not system_message:
                return None, None
            key = system_message.get("mode_key")
            return key, self._modes.get(key)

    menus_en = _DummyMenus("en")
    menus_ru = _DummyMenus("ru")
    modes = menus_en.get_chat_modes()

    kb_en = menus_en._build_mode_group_keyboard(modes, bot_language="en")
    kb_ru = menus_ru._build_mode_group_keyboard(modes, bot_language="ru")

    en_labels = [row[0].text for row in kb_en.inline_keyboard[:-1]]
    ru_labels = [row[0].text for row in kb_ru.inline_keyboard[:-1]]
    assert "1. Main" in en_labels
    assert "2. Dialogue & Learning" in en_labels
    assert "1. Основные" in ru_labels
    assert "2. Диалог и обучение" in ru_labels

    session = {"system_message": {"mode_key": "assistant"}}
    assert menus_en._localized_session_mode_display_name(session, "en") == "👩🏼‍🎓 General Assistant"
    assert menus_ru._localized_session_mode_display_name(session, "ru") == "👩🏼‍🎓 Ассистент по общим вопросам"

    welcome_en = menus_en._localized_mode_welcome_message(modes["assistant"], "en")
    welcome_ru = menus_ru._localized_mode_welcome_message(modes["assistant"], "ru")
    assert "General Assistant" in welcome_en
    assert "Ассистент по общим вопросам" in welcome_ru


def test_translations_json_valid_and_has_matching_phase5_keys():
    data = json.loads(TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    assert "en" in data and "ru" in data

    en_keys = set(data["en"].keys())
    ru_keys = set(data["ru"].keys())
    assert en_keys == ru_keys

    required_memory_keys = {
        "memory_command_description",
        "memory_settings_button",
        "memory_menu_title",
        "memory_btn_status",
        "memory_btn_search",
        "memory_btn_export",
        "memory_btn_report",
        "memory_btn_candidates",
        "memory_btn_clear",
        "memory_btn_refresh",
        "memory_btn_close",
    }
    assert required_memory_keys.issubset(en_keys)
    assert required_memory_keys.issubset(ru_keys)

    cron_en = {k for k in en_keys if k.startswith("cron_ui_")}
    cron_ru = {k for k in ru_keys if k.startswith("cron_ui_")}
    assert len(cron_en) >= 5
    assert cron_en == cron_ru

    bg_en = {k for k in en_keys if k.startswith("bg_ui_")}
    bg_ru = {k for k in ru_keys if k.startswith("bg_ui_")}
    assert len(bg_en) >= 5
    assert bg_en == bg_ru


@pytest.mark.asyncio
async def test_hindsight_memory_settings_button_and_ui_localize_en_and_ru():
    plugin_en = _make_active_hindsight_plugin("en")
    plugin_ru = _make_active_hindsight_plugin("ru")

    # Settings menu button uses payload.bot_language
    rows_en = await plugin_en.contribute_prompt_fragment(
        "settings_menu_buttons",
        SettingsMenuPayload(user_id=1, bot_language="en"),
    )
    rows_ru = await plugin_ru.contribute_prompt_fragment(
        "settings_menu_buttons",
        SettingsMenuPayload(user_id=1, bot_language="ru"),
    )
    assert rows_en[0][0].text == "Hindsight memory"
    assert rows_ru[0][0].text == "🧠 Память Hindsight"

    # /memory menu buttons & status text
    menu_en = plugin_en._memory_menu()
    menu_ru = plugin_ru._memory_menu()
    en_btn_texts = [btn.text for row in menu_en.inline_keyboard for btn in row]
    ru_btn_texts = [btn.text for row in menu_ru.inline_keyboard for btn in row]

    assert "Refresh" in en_btn_texts
    assert "Export" in en_btn_texts
    assert "Close" in en_btn_texts
    assert "Обновить" in ru_btn_texts
    assert "Экспорт" in ru_btn_texts
    assert "Закрыть" in ru_btn_texts

    status_en = await plugin_en._memory_status_text(SimpleNamespace(), 42)
    status_ru = await plugin_ru._memory_status_text(SimpleNamespace(), 42)
    assert "Hindsight memory is enabled." in status_en
    assert "Memories: `5`" in status_en
    assert "Память Hindsight включена." in status_ru
    assert "Записей: `5`" in status_ru

    # Also verify ContextVar override works (as in production auto-language mode)
    token = set_current_language("ru")
    try:
        rows_auto_ru = await plugin_en.contribute_prompt_fragment(
            "settings_menu_buttons",
            SettingsMenuPayload(user_id=1, bot_language="auto"),
        )
        assert rows_auto_ru[0][0].text == "🧠 Память Hindsight"
    finally:
        reset_current_language(token)

    # Verify /memory command handler uses localized text
    message = SimpleNamespace(
        text="/memory",
        parse_entities=lambda types=None: {},
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=42),
    )
    await plugin_ru.handle_memory_command(update, SimpleNamespace())
    message.reply_text.assert_awaited_once()
    sent_text = message.reply_text.await_args.args[0]
    assert "Память Hindsight включена." in sent_text
