import logging
import os
from pathlib import Path

from bot.chat_modes_registry import ChatModesRegistry


class DummyPluginManager:
    def __init__(self, available):
        self.available = set(available)

    def has_plugin(self, name):
        return name in self.available


def test_chat_modes_validate_tools_logs_error(tmp_path, caplog):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
assistant:
  tools:
    - missing_tool
  prompt_start: "hi"
  welcome_message: "hello"
""",
        encoding="utf-8",
    )

    registry = ChatModesRegistry(str(yaml_path))
    caplog.set_level(logging.ERROR)
    registry.validate_tools(DummyPluginManager(available={"ok"}))

    assert any("missing_tool" in rec.message for rec in caplog.records)


def test_chat_modes_keeps_previous_data_when_reload_yaml_is_invalid(tmp_path, caplog):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
assistant:
  prompt_start: "hi"
  welcome_message: "hello"
""",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_path))
    assert registry.get_mode_by_key("assistant")["prompt_start"] == "hi"

    yaml_path.write_text("assistant: [broken", encoding="utf-8")
    stat_result = yaml_path.stat()
    os.utime(yaml_path, (stat_result.st_mtime + 1, stat_result.st_mtime + 1))
    caplog.set_level(logging.ERROR)

    assert registry.get_mode_by_key("assistant")["prompt_start"] == "hi"
    assert any("Failed to load chat_modes.yml" in rec.message for rec in caplog.records)


def test_chat_modes_initial_invalid_yaml_starts_empty(tmp_path, caplog):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text("assistant: [broken", encoding="utf-8")
    registry = ChatModesRegistry(str(yaml_path))
    caplog.set_level(logging.ERROR)

    assert registry.all_modes() == {}
    assert registry.get_mode_by_key("assistant") is None
    assert any("Failed to load chat_modes.yml" in rec.message for rec in caplog.records)


def test_chat_modes_handles_none_system_prompt_and_returns_copy(tmp_path):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
assistant:
  prompt_start: "hi"
  welcome_message: "hello"
""",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_path))

    assert registry.get_mode_by_system_prompt(None) is None
    modes = registry.all_modes()
    modes["assistant"]["prompt_start"] = "mutated"

    assert registry.get_mode_by_key("assistant")["prompt_start"] == "hi"


def test_chat_modes_ignores_non_mapping_mode_entries(tmp_path, caplog):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
assistant:
  prompt_start: "hi"
  welcome_message: "hello"
broken:
  - not
  - mapping
""",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_path))

    assert registry.get_mode_by_system_prompt("hi")["welcome_message"] == "hello"
    caplog.set_level(logging.ERROR)
    registry.validate_tools(DummyPluginManager(available={"ok"}))

    assert any("mode 'broken' must be a mapping" in rec.message for rec in caplog.records)


def test_skills_agent_mode_is_registered():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    mode = registry.get_mode_by_key("skills_agent")

    assert mode is not None
    assert mode["tools"] == ["All"]
    assert mode["defer_direct_results"] is True
    assert "agent_tools.list_skills" in mode["prompt_start"]
    assert "agent_tools.run_skill_script" in mode["prompt_start"]
    assert "agent_tools.record_skill_reflection" in mode["prompt_start"]
    assert "Готовые skills добавляет только администратор вручную" in mode["prompt_start"]
    assert "install_skill" not in mode["prompt_start"]
    assert "agent_tools.create_skill" in mode["prompt_start"]
    assert "terminal.terminal" in mode["prompt_start"]
    assert "Сервер требует план независимо от числа шагов" not in mode["prompt_start"]
    assert "agent_tools.manage_plan_tasks" in mode["prompt_start"]
    assert "agent_tools.deliver_to_user" in mode["prompt_start"]
    assert "skills.publish_result" not in mode["prompt_start"]
    assert "skills.publish_artifact" not in mode["prompt_start"]
    assert "agent_tools.run_subagents" in mode["prompt_start"]
    assert "agent_tools.run_skill_agent" in mode["prompt_start"]
    assert "можно активировать несколько подходящих skills" in mode["prompt_start"].lower()
    assert "status=completed" in mode["prompt_start"]
    assert "verification_summary" in mode["prompt_start"]
    assert "не повторяйте тот же вызов" in mode["prompt_start"]
    assert "include_instructions=false" in mode["prompt_start"]
    assert "Правило для презентаций" not in mode["prompt_start"]
    assert "PPTX" not in mode["prompt_start"]
    assert "слайды" not in mode["prompt_start"]
    assert "не делайте черновую работу в parent-контексте" not in mode["prompt_start"]
    assert "ТОЛЬКО" not in mode["prompt_start"]


def test_chat_modes_contains_expected_five_modes_and_clean_assistant_prompt():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    assert set(registry.all_modes().keys()) == {
        "assistant",
        "skills_agent",
        "school_tutor",
        "english_tutor",
        "psychologist",
    }
    prompt = registry.get_mode_by_key("assistant")["prompt_start"]
    assert "Ясную просьбу выполняйте сразу, существенную неясность уточняйте." in prompt
    assert "При кратких или нечетких запросах используйте" not in prompt
    assert "Code Assistant" not in prompt


def test_skills_agent_has_force_non_stream_first_turn_flag():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    mode = registry.get_mode_by_key("skills_agent")

    assert mode is not None
    assert mode.get("force_non_stream_first_turn") is False


def test_skills_agent_mode_is_detected_by_prompt_markers():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    mode = registry.get_mode_by_system_prompt(
        "Вы - агент, который умеет использовать локальные skills через инструменты agent_tools.\n"
        "Старая версия prompt без mode_key."
    )

    assert mode is not None
    assert mode["defer_direct_results"] is True


def test_shared_blocks_are_substituted_and_hidden(tmp_path):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
shared_blocks:
  foo: |
    bar
some_mode:
  prompt_start: |
    before {{shared:foo}} after
  welcome_message: "hello"
""",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_path))

    mode = registry.get_mode_by_key("some_mode")
    assert mode is not None
    assert "bar" in mode["prompt_start"]
    assert "{{shared:foo}}" not in mode["prompt_start"]

    assert "shared_blocks" not in registry.all_modes()
    assert not any("shared_blocks" in entry for entry in registry.get_all_modes_list())


def test_web_search_rules_shared_block_appears_once_in_real_yaml():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    modes = registry.all_modes()
    occurrences = sum(
        mode_data.get("prompt_start", "").count("для точных фактов и проверки первоисточников")
        for mode_data in modes.values()
        if isinstance(mode_data, dict)
    )

    assert occurrences == 4
    assert all(
        "{{shared:web_search_rules}}" not in mode_data.get("prompt_start", "")
        for mode_data in modes.values()
        if isinstance(mode_data, dict)
    )


def test_real_chat_modes_yaml_has_no_typo():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    modes = registry.all_modes()
    for mode_data in modes.values():
        if isinstance(mode_data, dict):
            assert "исползуй" not in mode_data.get("prompt_start", "")


def test_chat_modes_yml_has_no_duplicate_tools():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    duplicates = {}
    for mode_key, mode_data in registry.all_modes().items():
        if not isinstance(mode_data, dict):
            continue
        tools = mode_data.get("tools")
        if not isinstance(tools, list):
            continue
        seen = set()
        dups = []
        for tool in tools:
            if tool in seen:
                dups.append(tool)
            seen.add(tool)
        if dups:
            duplicates[mode_key] = dups

    assert duplicates == {}


def test_get_all_modes_list_prefers_routing_hint_and_strips_html(tmp_path):
    yaml_path = tmp_path / "chat_modes.yml"
    yaml_path.write_text(
        """
assistant:
  welcome_message: "Привет, я <b>Ассистент</b>."
  routing_hint: "Универсальный помощник по умолчанию."
tutor:
  welcome_message: "Привет, я <b>Репетитор</b>.   Помогу с уроками."
""",
        encoding="utf-8",
    )
    registry = ChatModesRegistry(str(yaml_path))

    entries = registry.get_all_modes_list()
    assert entries == [
        "assistant: Универсальный помощник по умолчанию.",
        "tutor: Привет, я Репетитор. Помогу с уроками.",
    ]


def test_real_chat_modes_yaml_defines_routing_hint_for_all_modes():
    yaml_path = Path(__file__).resolve().parents[1] / "bot" / "chat_modes.yml"
    registry = ChatModesRegistry(str(yaml_path))

    modes = registry.all_modes()
    assert modes
    for mode_key, mode_data in modes.items():
        assert isinstance(mode_data, dict)
        hint = mode_data.get("routing_hint")
        assert isinstance(hint, str) and hint.strip(), f"Mode {mode_key} is missing routing_hint"
        assert "<b>" not in hint
