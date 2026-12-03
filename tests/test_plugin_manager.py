import asyncio
import importlib
import json
import logging
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugin_manager import NON_PLUGIN_MODULES, PluginManager
from bot.request_context import RequestContext


def _write_plugin(path: Path, class_name: str, func_name: str):
    code = f"""
from bot.plugins.plugin import Plugin

class {class_name}(Plugin):
    def get_source_name(self) -> str:
        return "{class_name}"

    def get_spec(self):
        return [{{"name": "{func_name}", "description": "x", "parameters": {{"type": "object", "properties": {{}}, "required": []}}}}]

    async def execute(self, function_name, helper, **kwargs):
        return {{"result": "ok"}}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_context_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class ContextPlugin(Plugin):
    def get_source_name(self) -> str:
        return "Context"

    def get_spec(self):
        return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        request_context = kwargs["request_context"]
        return {
            "chat_id": kwargs["chat_id"],
            "user_id": kwargs["user_id"],
            "message_id": kwargs["message_id"],
            "context_user_id": request_context.user_id,
            "context_message_id": request_context.message_id,
        }
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_ok_false_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class OkFalsePlugin(Plugin):
    def get_source_name(self) -> str:
        return "OkFalse"

    def get_spec(self):
        return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        return {"ok": False, "code": "REMOTE_BLOCKED", "message": "blocked"}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_guard_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class GuardPlugin(Plugin):
    def get_source_name(self) -> str:
        return "Guard"

    def get_spec(self):
        return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    def guard_tool_call(self, *, function_name, arguments, request_context=None):
        if function_name == "guard.do":
            return {"success": False, "error": "blocked"}
        return None

    async def execute(self, function_name, helper, **kwargs):
        return {"result": "should-not-run"}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_prompt_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class PromptPlugin(Plugin):
    def get_source_name(self) -> str:
        return "Prompt"

    def get_spec(self):
        return []

    async def execute(self, function_name, helper, **kwargs):
        return {"result": "ok"}

    def get_prompt_handlers(self):
        return [{"handler": self.handle_prompt, "chat_action": "typing"}]

    def get_help_text(self):
        return "Prompt plugin help"

    async def handle_prompt(self, **kwargs):
        return False
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_bad_spec_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class BadSpecPlugin(Plugin):
    def get_source_name(self) -> str:
        return "Bad"

    def get_spec(self):
        raise RuntimeError("broken spec")

    async def execute(self, function_name, helper, **kwargs):
        return {"result": "bad"}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_cancel_plugin(path: Path):
    code = """
import asyncio

from bot.plugins.plugin import Plugin

class CancelPlugin(Plugin):
    def get_source_name(self) -> str:
        return "Cancel"

    def get_spec(self):
        return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        raise asyncio.CancelledError()
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_request_context_probe_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class RequestContextProbePlugin(Plugin):
    def get_source_name(self) -> str:
        return "Probe"

    def get_spec(self):
        return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        return {
            "has_request_context": "request_context" in kwargs,
            "chat_id": kwargs.get("chat_id"),
            "user_id": kwargs.get("user_id"),
        }
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_model_name_collision_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class RawNamePlugin(Plugin):
    def get_source_name(self) -> str:
        return "Raw"

    def get_function_prefix(self) -> str:
        return ""

    def get_spec(self):
        return [{"name": "alpha_do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        return {"plugin": "raw", "function_name": function_name}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_counting_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class CountingPlugin(Plugin):
    call_count = 0

    def get_source_name(self) -> str:
        return "Counting"

    def get_spec(self):
        CountingPlugin.call_count += 1
        return [{"name": "do", "description": "x",
                  "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        return {"result": "ok"}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_dynamic_spec_plugin(path: Path):
    code = """
from bot.plugins.plugin import Plugin

class DynamicPlugin(Plugin):
    def initialize(self, openai=None, bot=None, storage_root=None, invalidate_function_index=None):
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        self.invalidate = invalidate_function_index

    def get_source_name(self) -> str:
        return "Dynamic"

    def get_spec(self):
        return [{"name": "do", "description": "x",
                  "parameters": {"type": "object", "properties": {}, "required": []}}]

    async def execute(self, function_name, helper, **kwargs):
        if self.invalidate:
            self.invalidate()
        return {"result": "ok"}
"""
    path.write_text(textwrap.dedent(code), encoding="utf-8")


def _write_imported_class_plugin(tmp_path: Path, plugin_dir: Path):
    (tmp_path / "foreign_plugin.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin

        class AImportedPlugin(Plugin):
            def get_source_name(self) -> str:
                return "Imported"

            def get_spec(self):
                return [{"name": "imported", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "imported"}
    """), encoding="utf-8")
    (plugin_dir / "local.py").write_text(textwrap.dedent("""
        from foreign_plugin import AImportedPlugin
        from bot.plugins.plugin import Plugin

        class LocalPlugin(Plugin):
            def get_source_name(self) -> str:
                return "Local"

            def get_spec(self):
                return [{"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}}]

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "local"}
    """), encoding="utf-8")


def test_config_none_uses_empty_config(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    pm = PluginManager(config=None, plugins_directory=str(plugin_dir))

    assert pm.config == {}
    assert pm.enabled_plugins == []


def test_config_none_loads_all_plugins_by_default(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")

    pm = PluginManager(config=None, plugins_directory=str(plugin_dir))

    assert "alpha" in pm.plugins
    specs = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    assert [spec["function"]["name"] for spec in specs] == ["alpha_do"]


def test_plugin_modules_do_not_combine_future_annotations_with_dataclass():
    """Загрузчик выполняет плагин через exec_module, не помещая его в sys.modules.
    Под `from __future__ import annotations` аннотации полей становятся строками, и
    dataclasses разрешает их через sys.modules[cls.__module__].__dict__ — получая
    None. Плагин молча не загружается с сообщением
    "'NoneType' object has no attribute '__dict__'"."""
    plugins_dir = Path(__file__).resolve().parent.parent / "bot" / "plugins"

    offenders = [
        path.name
        for path in sorted(plugins_dir.glob("*.py"))
        if path.name not in NON_PLUGIN_MODULES
        and "from __future__ import annotations" in (source := path.read_text(encoding="utf-8"))
        and "@dataclass" in source
    ]

    assert offenders == [], (
        f"Плагины {offenders} сочетают future-аннотации с @dataclass и не загрузятся"
    )


def test_service_modules_are_not_loaded_as_plugins(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    _write_plugin(plugin_dir / "hooks.py", "HooksPlugin", "do")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    assert "alpha" in pm.plugins
    assert "hooks" not in pm.plugins
    assert pm._get_available_plugin_files() == ["alpha"]


def test_register_plugin_ignores_imported_plugin_classes(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_imported_class_plugin(tmp_path, plugin_dir)
    monkeypatch.syspath_prepend(str(tmp_path))

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    assert pm.plugins["local"].__name__ == "LocalPlugin"


def test_namespacing_and_collision(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_plugin(plugin_dir / "deepl.py", "DeeplPlugin", "translate")
    _write_plugin(plugin_dir / "alt_translate.py", "AltTranslatePlugin", "translate")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    specs = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    names = [s["function"]["name"] for s in specs]
    assert "deepl_translate" in names
    assert "alt_translate_translate" in names
    assert pm.to_canonical_function_name("deepl_translate") == "deepl.translate"
    assert pm.to_canonical_function_name("alt_translate_translate") == "alt_translate.translate"


@pytest.mark.asyncio
async def test_model_safe_function_name_collision_round_trips_to_correct_plugin(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    _write_model_name_collision_plugin(plugin_dir / "raw.py")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    specs = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    model_names = [spec["function"]["name"] for spec in specs]

    raw_model_name = pm.to_model_function_name(".alpha_do")
    assert "alpha_do" in model_names
    assert raw_model_name in model_names
    assert raw_model_name != "alpha_do"
    assert pm.to_canonical_function_name("alpha_do") == "alpha.do"
    assert pm.to_canonical_function_name(raw_model_name) == ".alpha_do"

    result = await pm.call_function(raw_model_name, helper=None, arguments="{}")

    assert json.loads(result) == {"plugin": "raw", "function_name": "alpha_do"}


@pytest.mark.asyncio
async def test_call_function_lookup_skips_unrelated_broken_plugin(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_bad_spec_plugin(plugin_dir / "aaa_bad.py")
    _write_plugin(plugin_dir / "good.py", "GoodPlugin", "do")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    result = await pm.call_function("good.do", None, "{}")

    assert json.loads(result) == {"result": "ok"}


@pytest.mark.asyncio
async def test_call_function_accepts_model_safe_function_name(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "good.py", "GoodPlugin", "do")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    specs = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    assert specs[0]["function"]["name"] == "good_do"

    result = await pm.call_function("good_do", None, "{}")

    assert json.loads(result) == {"result": "ok"}


def test_filter_allowed_plugins(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    filtered = pm.filter_allowed_plugins(["alpha", "missing"])
    assert filtered == ["alpha"]


def test_function_allowlist_uses_plugin_ownership(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    _write_plugin(plugin_dir / "beta.py", "BetaPlugin", "run")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    assert pm.get_plugin_name_by_function_name("alpha.do") == "alpha"
    assert pm.is_function_allowed("alpha.do", ["alpha"]) is True
    assert pm.get_plugin_name_by_function_name("alpha.missing") is None
    assert pm.is_function_allowed("alpha.missing", ["alpha"]) is False
    assert pm.is_function_allowed("beta.run", ["alpha"]) is False
    assert pm.is_function_allowed("beta.run", ["All"]) is True


def test_function_index_builds_spec_once_across_repeated_lookups(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_counting_plugin(plugin_dir / "counting.py")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    assert pm._function_index is None  # ещё не построен

    assert pm.get_plugin_name_by_function_name("counting.do") == "counting"
    assert pm.get_spec_by_function_name("counting.do") is not None
    assert pm.is_function_allowed("counting.do", ["counting"]) is True

    # get_spec() вызван ровно один раз на все три обращения к резолву —
    # считаем через сам зарегистрированный класс, не через отдельный импорт.
    plugin_class = pm.plugins["counting"]
    assert plugin_class.call_count == 1


def test_invalidate_function_index_picks_up_changed_spec(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    pm.get_plugin_name_by_function_name("alpha.do")  # строит и кэширует индекс

    plugin = pm.get_plugin("alpha")
    plugin.get_spec = lambda: [{
        "name": "do", "description": "новое описание",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }]

    # Без инвалидации индекс всё ещё отдаёт старую (закэшированную) spec-запись.
    stale_spec = pm.get_spec_by_function_name("alpha.do")
    assert stale_spec["description"] == "x"  # "x" — из _write_plugin

    pm.invalidate_function_index()
    fresh_spec = pm.get_spec_by_function_name("alpha.do")
    assert fresh_spec["description"] == "новое описание"


def test_function_index_rebuilds_lazily_on_miss(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    pm.get_plugin_name_by_function_name("alpha.do")  # строит индекс без "alpha.extra"

    plugin = pm.get_plugin("alpha")
    plugin.get_spec = lambda: [
        {"name": "do", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}},
        {"name": "extra", "description": "x", "parameters": {"type": "object", "properties": {}, "required": []}},
    ]

    # Без вызова invalidate_function_index() — промах должен сам пересобрать индекс.
    assert pm.get_plugin_name_by_function_name("alpha.extra") == "alpha"


def test_reinitialize_resets_function_index(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    pm.get_plugin_name_by_function_name("alpha.do")
    assert pm._function_index is not None

    _write_plugin(plugin_dir / "beta.py", "BetaPlugin", "run")
    pm.reinitialize()

    assert pm._function_index is None
    assert pm.get_plugin_name_by_function_name("beta.run") == "beta"


def test_plugin_receives_invalidate_function_index_callback(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_dynamic_spec_plugin(plugin_dir / "dynamic.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    plugin = pm.get_plugin("dynamic")
    assert plugin.invalidate == pm.invalidate_function_index


def test_prompt_handlers_include_plugin_name(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_prompt_plugin(plugin_dir / "prompt_plugin.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    handlers = pm.get_prompt_handlers()

    assert len(handlers) == 1
    assert handlers[0]["plugin_name"] == "prompt_plugin"
    assert handlers[0]["chat_action"] == "typing"


def test_plugin_help_texts_include_plugin_name(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_prompt_plugin(plugin_dir / "prompt_plugin.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    assert pm.get_plugin_help_texts() == [{
        "plugin_name": "prompt_plugin",
        "text": "Prompt plugin help",
    }]


def test_strict_validation_raises_on_duplicate_function_names(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "shared.do")
    _write_plugin(plugin_dir / "beta.py", "BetaPlugin", "shared.do")
    monkeypatch.setenv("PLUGIN_STRICT_VALIDATION", "true")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    with pytest.raises(ValueError, match="Duplicate function name"):
        pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])


@pytest.mark.asyncio
async def test_call_function_passes_request_context_to_plugin_execute(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_context_plugin(plugin_dir / "context.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    request_context = RequestContext(
        chat_id=77,
        user_id=42,
        message_id=123,
        session_id="session-1",
    )

    result = await pm.call_function(
        "context.do",
        helper=None,
        arguments=json.dumps({
            "chat_id": 999,
            "user_id": 999,
            "message_id": 999,
            "request_context": {"user_id": 999},
        }),
        request_context=request_context,
    )

    payload = json.loads(result)
    assert payload["chat_id"] == 77
    assert payload["user_id"] == 42
    assert payload["message_id"] == 123
    assert payload["context_user_id"] == 42
    assert payload["context_message_id"] == 123


@pytest.mark.asyncio
async def test_call_function_removes_model_supplied_request_context_without_request_context(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_request_context_probe_plugin(plugin_dir / "probe.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    result = await pm.call_function(
        "probe.do",
        helper=None,
        arguments=json.dumps({
            "chat_id": 77,
            "user_id": 42,
            "request_context": {"user_id": 999},
        }),
    )

    assert json.loads(result) == {
        "has_request_context": False,
        "chat_id": 77,
        "user_id": 42,
    }


@pytest.mark.asyncio
async def test_call_function_propagates_cancelled_error_from_plugin_execute(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_cancel_plugin(plugin_dir / "cancel.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    with pytest.raises(asyncio.CancelledError):
        await pm.call_function("cancel.do", helper=None, arguments="{}")


@pytest.mark.asyncio
async def test_call_function_returns_error_when_spec_missing_and_does_not_execute(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    plugin = pm.get_plugin("alpha")
    plugin.execute = AsyncMock(return_value={"result": "should-not-run"})
    monkeypatch.setattr(pm, "get_spec_by_function_name", lambda _function_name: None)

    result = await pm.call_function("alpha.do", helper=None, arguments="{}")

    assert "Function spec for alpha.do not found" in json.loads(result)["error"]
    plugin.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_function_records_missing_spec_as_error_telemetry(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    plugin = pm.get_plugin("alpha")
    plugin.execute = AsyncMock(return_value={"result": "should-not-run"})
    monkeypatch.setattr(pm, "get_spec_by_function_name", lambda _function_name: None)
    events = []

    class FakeDB:
        def record_tool_call_event(self, **kwargs):
            events.append(kwargs)

    result = await pm.call_function(
        "alpha.do",
        helper=SimpleNamespace(db=FakeDB()),
        arguments=json.dumps({"chat_id": 77, "user_id": 42}),
    )

    assert "Function spec for alpha.do not found" in json.loads(result)["error"]
    plugin.execute.assert_not_awaited()
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert "Function spec for alpha.do not found" in events[0]["error"]
    assert events[0]["chat_id"] == 77
    assert events[0]["user_id"] == 42


@pytest.mark.asyncio
async def test_call_function_respects_plugin_guard(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_guard_plugin(plugin_dir / "guard.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    result = await pm.call_function("guard.do", helper=None, arguments="{}")

    assert json.loads(result) == {"success": False, "error": "blocked"}


def test_disabled_plugins_for_user_without_db_returns_empty(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    assert pm.disabled_plugins_for_user(42) == set()
    assert pm.disabled_plugins_for_user(None) == set()


def test_disabled_plugins_for_user_with_db(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def get_user_settings(self, user_id):
            if user_id == 42:
                return {"disabled_plugins": ["weather", "time"]}
            return {}

    pm.set_db(FakeDB())
    assert pm.disabled_plugins_for_user(42) == {"weather", "time"}
    assert pm.disabled_plugins_for_user(7) == set()
    assert pm.disabled_plugins_for_user(None) == set()


def test_is_plugin_disabled_for_user_handles_none_inputs(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def get_user_settings(self, user_id):
            return {"disabled_plugins": ["weather"]}

    pm.set_db(FakeDB())
    assert pm.is_plugin_disabled_for_user(None, 42) is False
    assert pm.is_plugin_disabled_for_user("weather", None) is False
    assert pm.is_plugin_disabled_for_user("weather", 42) is True
    assert pm.is_plugin_disabled_for_user("", 42) is False


def test_disabled_plugins_for_user_normalizes_list(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def get_user_settings(self, user_id):
            return {
                "disabled_plugins": [
                    "  weather  ",
                    "weather",
                    "",
                    "   ",
                    "time",
                    "time",
                ],
            }

    pm.set_db(FakeDB())
    assert pm.disabled_plugins_for_user(42) == {"weather", "time"}


def test_disabled_plugins_for_user_invalid_settings_shape(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def get_user_settings(self, user_id):
            return None

    pm.set_db(FakeDB())
    assert pm.disabled_plugins_for_user(42) == set()


def test_user_settings_scope_reuses_disabled_plugin_and_skill_settings(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def __init__(self):
            self.calls = []

        def get_user_settings(self, user_id):
            self.calls.append(user_id)
            return {
                "disabled_plugins": ["weather"],
                "disabled_skills": ["demo"],
            }

    db = FakeDB()
    pm.set_db(db)

    with pm.user_settings_scope(42):
        assert pm.disabled_plugins_for_user(42) == {"weather"}
        assert pm.is_plugin_disabled_for_user("weather", 42) is True
        assert pm.disabled_skills_for_user(42) == {"demo"}
        assert db.calls == [42]

    assert pm.disabled_plugins_for_user(42) == {"weather"}
    assert db.calls == [42, 42]


@pytest.mark.asyncio
async def test_user_settings_scope_reuses_settings_across_plugin_phases(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def __init__(self):
            self.calls = []

        def get_user_settings(self, user_id):
            self.calls.append(user_id)
            return {
                "disabled_plugins": ["blocked"],
                "disabled_skills": ["demo"],
            }

    class AllowedPlugin:
        plugin_id = "allowed"

        def get_plugin_id(self):
            return self.plugin_id

        async def on_user_message(self, payload):
            return None

        async def contribute_prompt_fragment(self, slot, payload):
            return "allowed"

        async def on_before_chat_request(self, messages, payload):
            return messages

    class BlockedPlugin(AllowedPlugin):
        plugin_id = "blocked"

    pm.set_db(FakeDB())
    pm.plugins.update({"allowed": AllowedPlugin, "blocked": BlockedPlugin})
    pm.plugin_instances.update({
        "allowed": AllowedPlugin(),
        "blocked": BlockedPlugin(),
    })

    with pm.user_settings_scope(42):
        await pm.dispatch_observe("on_user_message", "payload", user_id=42)
        assert await pm.collect_fragments("slot", "payload", user_id=42) == ["allowed"]
        assert await pm.apply_mutators("on_before_chat_request", "payload", [], user_id=42) == []
        assert pm.disabled_skills_for_user(42) == {"demo"}

    assert pm.db.calls == [42]


@pytest.mark.asyncio
async def test_user_settings_scope_async_preloads_via_async_db_call(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def __init__(self):
            self.sync_calls = []
            self.async_calls = []

        def get_user_settings(self, user_id):
            self.sync_calls.append(user_id)
            return {
                "disabled_plugins": ["weather"],
                "disabled_skills": ["demo"],
            }

        async def get_user_settings_async(self, user_id):
            self.async_calls.append(user_id)
            return {
                "disabled_plugins": ["weather"],
                "disabled_skills": ["demo"],
            }

    db = FakeDB()
    pm.set_db(db)

    async with pm.user_settings_scope_async(42):
        assert pm.disabled_plugins_for_user(42) == {"weather"}
        assert pm.is_plugin_disabled_for_user("weather", 42) is True
        assert pm.disabled_skills_for_user(42) == {"demo"}
        assert db.async_calls == [42]
        assert db.sync_calls == []

    assert db.sync_calls == []


@pytest.mark.asyncio
async def test_async_hook_dispatchers_preload_user_settings_async(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class FakeDB:
        def __init__(self):
            self.sync_calls = []
            self.async_calls = []

        def get_user_settings(self, user_id):
            self.sync_calls.append(user_id)
            return {"disabled_plugins": []}

        async def get_user_settings_async(self, user_id):
            self.async_calls.append(user_id)
            return {"disabled_plugins": []}

    db = FakeDB()
    pm.set_db(db)

    await pm.dispatch_observe("on_user_message", object(), user_id=42)
    await pm.dispatch_blocking("on_session_before_delete", object(), user_id=42)
    assert await pm.collect_fragments("stats_block", object(), user_id=42) == []
    assert await pm.collect_objects("settings_menu_buttons", object(), user_id=42) == []
    assert await pm.apply_mutators("on_before_chat_request", object(), ["m"], user_id=42) == ["m"]
    assert db.sync_calls == []
    assert len(db.async_calls) == 5

    # Inside an outer async scope, all hook dispatchers reuse the preloaded cache.
    db.async_calls.clear()
    async with pm.user_settings_scope_async(42):
        await pm.dispatch_observe("on_user_message", object(), user_id=42)
        await pm.dispatch_blocking("on_session_before_delete", object(), user_id=42)
        await pm.collect_fragments("stats_block", object(), user_id=42)
        await pm.collect_objects("settings_menu_buttons", object(), user_id=42)
        await pm.apply_mutators("on_before_chat_request", object(), ["m"], user_id=42)
    assert db.sync_calls == []
    assert db.async_calls == [42]


@pytest.mark.asyncio
async def test_call_function_records_tool_telemetry(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    events = []

    class FakeDB:
        def record_tool_call_event(self, **kwargs):
            events.append(kwargs)

    request_context = RequestContext(
        chat_id=77,
        user_id=42,
        message_id=123,
        session_id="session-1",
        request_id="req-1",
    )

    result = await pm.call_function(
        "alpha.do",
        helper=SimpleNamespace(db=FakeDB()),
        arguments=json.dumps({"chat_id": 77, "user_id": 42}),
        request_context=request_context,
    )

    assert json.loads(result) == {"result": "ok"}
    assert len(events) == 1
    assert events[0]["function_name"] == "alpha.do"
    assert events[0]["plugin_name"] == "alpha"
    assert events[0]["status"] == "success"
    assert events[0]["chat_id"] == 77
    assert events[0]["user_id"] == 42
    assert events[0]["request_id"] == "req-1"


@pytest.mark.asyncio
async def test_call_function_prefers_async_db_telemetry_without_sync_loop_warning(tmp_path, caplog):
    import logging
    from bot.database import Database

    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    Database._reset_singleton()
    Database.configure(db_path=str(tmp_path / "telemetry.db"))
    db = Database()
    try:
        caplog.set_level(logging.WARNING, logger="bot.database")
        caplog.clear()
        result = await pm.call_function(
            "alpha.do",
            helper=SimpleNamespace(db=db),
            arguments=json.dumps({"chat_id": 77, "user_id": 42}),
        )
        assert json.loads(result) == {"result": "ok"}
        assert "Sync Database call from the event loop thread" not in caplog.text

        events = await db._run_db_method("list_tool_call_events", limit=10)
        assert len(events) == 1
        assert events[0]["function_name"] == "alpha.do"
        assert events[0]["status"] == "success"
    finally:
        Database._reset_singleton()


@pytest.mark.asyncio
async def test_call_function_records_ok_false_as_error(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    _write_ok_false_plugin(plugin_dir / "ok_false.py")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    events = []

    class FakeDB:
        def record_tool_call_event(self, **kwargs):
            events.append(kwargs)

    result = await pm.call_function(
        "ok_false.do",
        helper=SimpleNamespace(db=FakeDB()),
        arguments=json.dumps({"chat_id": 77, "user_id": 42}),
    )

    assert json.loads(result) == {"ok": False, "code": "REMOTE_BLOCKED", "message": "blocked"}
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["error"] == "blocked"

@pytest.mark.asyncio
async def test_subagent_preserves_empty_parent_allow_list(tmp_path):
    from bot.plugins.agent_tools import AgentToolsPlugin
    plugin_dir = tmp_path / 'plugins'
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / 'example.py', 'Example', 'work')
    manager = PluginManager(config={'plugins': []}, plugins_directory=str(plugin_dir))
    manager.load_plugins()
    helper = SimpleNamespace(resolve_allowed_plugins=AsyncMock(return_value=[]))
    allowed = await AgentToolsPlugin._resolve_parent_allowed_plugins(
        helper, RequestContext(chat_id=10, user_id=42, session_id='a'), {})
    specs, names = manager.get_subagent_function_specs(helper, 'model', parent_allowed_plugins=allowed)
    assert allowed == []
    assert specs == []
    assert names == set()

@pytest.mark.asyncio
async def test_subagent_unavailable_parent_permissions_are_empty(tmp_path):
    from bot.plugins.agent_tools import AgentToolsPlugin
    context = RequestContext(chat_id=10, user_id=42, session_id='a')
    resolver = AgentToolsPlugin._resolve_parent_allowed_plugins
    assert await resolver(SimpleNamespace(), context, {}) == []
    missing_chat = SimpleNamespace(resolve_allowed_plugins=AsyncMock(return_value=['All']))
    assert await resolver(missing_chat, None, {}) == []
    missing_chat.resolve_allowed_plugins.assert_not_awaited()
    assert await resolver(SimpleNamespace(resolve_allowed_plugins=AsyncMock(return_value=None)), context, {}) == []
    assert await resolver(SimpleNamespace(resolve_allowed_plugins=AsyncMock(side_effect=RuntimeError('offline'))), context, {}) == []
    assert await resolver(SimpleNamespace(resolve_allowed_plugins=AsyncMock(return_value=['All'])), context, {}) == ['All']
    plugin_dir = tmp_path / 'plugins'
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / 'example.py', 'Example', 'work')
    manager = PluginManager(config={'plugins': []}, plugins_directory=str(plugin_dir))
    manager.load_plugins()
    assert manager.get_subagent_function_specs(SimpleNamespace(), 'model') == ([], set())


def test_get_functions_specs_caches_normalized_specs_across_calls_and_lookups(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_counting_plugin(plugin_dir / "counting.py")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    first = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    second = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["counting"])
    assert pm.get_plugin_name_by_function_name("counting.do") == "counting"
    assert pm.get_spec_by_function_name("counting.do") is not None

    assert first == second
    assert pm.plugins["counting"].call_count == 1


def test_invalidate_spec_cache_and_reinitialize_refresh_specs(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "alpha.py", "AlphaPlugin", "do")
    _write_plugin(plugin_dir / "beta.py", "BetaPlugin", "run")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])

    alpha = pm.get_plugin("alpha")
    beta = pm.get_plugin("beta")
    alpha.get_spec = lambda: [{
        "name": "do",
        "description": "updated-alpha",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }]
    beta.get_spec = lambda: [{
        "name": "run",
        "description": "updated-beta",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }]

    # Targeted invalidation refreshes only alpha (both specs cache and function index).
    pm.get_spec_by_function_name("alpha.do")  # prime function index before invalidation
    pm.invalidate_spec_cache("alpha")
    assert pm.get_spec_by_function_name("alpha.do")["description"] == "updated-alpha"
    specs = {
        s["function"]["name"]: s["function"]["description"]
        for s in pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    }
    assert specs["alpha_do"] == "updated-alpha"
    assert specs["beta_run"] == "x"

    # invalidate_function_index invalidates all cached specs too.
    pm.invalidate_function_index()
    specs = {
        s["function"]["name"]: s["function"]["description"]
        for s in pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    }
    assert specs["beta_run"] == "updated-beta"

    # reinitialize reloads plugins and drops old cached specs.
    _write_plugin(plugin_dir / "gamma.py", "GammaPlugin", "go")
    pm.reinitialize()
    assert pm._plugin_specs_cache == {}
    names = [
        s["function"]["name"]
        for s in pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    ]
    assert "gamma_go" in names


def test_dynamic_spec_plugin_bypasses_spec_cache(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "dyn.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin

        class DynPlugin(Plugin):
            has_dynamic_specs = True
            calls = 0

            def get_source_name(self) -> str:
                return "Dyn"

            def get_spec(self):
                DynPlugin.calls += 1
                return [{
                    "name": f"op_{DynPlugin.calls}",
                    "description": "dyn",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "ok"}
    """), encoding="utf-8")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    first = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    second = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])

    assert [s["function"]["name"] for s in first] == ["dyn_op_1"]
    assert [s["function"]["name"] for s in second] == ["dyn_op_2"]
    assert pm.plugins["dyn"].calls == 2
    assert "dyn" not in pm._plugin_specs_cache


@pytest.mark.asyncio
async def test_apply_mutators_respects_mode_scoped_hooks_and_disabled_plugins(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class GlobalMutator:
        plugin_id = "global_m"
        mode_scoped_hooks = False

        async def on_before_chat_request(self, messages, payload):
            return [*messages, "global_m"]

    class ScopedMutator:
        plugin_id = "scoped_m"
        mode_scoped_hooks = True
        instantiated = 0

        def __init__(self):
            ScopedMutator.instantiated += 1

        async def on_before_chat_request(self, messages, payload):
            return [*messages, "scoped_m"]

    class FakeDB:
        def get_user_settings(self, user_id):
            if user_id == 42:
                return {"disabled_plugins": ["scoped_m"]}
            return {}

    pm.set_db(FakeDB())
    pm.plugins.update({"global_m": GlobalMutator, "scoped_m": ScopedMutator})

    # Out-of-mode skips scoped_m without even instantiating it; global_m still runs.
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["other"]
    ) == ["global_m"]
    assert ScopedMutator.instantiated == 0

    # Empty list and ["None"] also enforce mode scope.
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=[]
    ) == ["global_m"]
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["None"]
    ) == ["global_m"]
    assert ScopedMutator.instantiated == 0

    # Explicitly allowing scoped_m runs both.
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["scoped_m"]
    ) == ["global_m", "scoped_m"]
    assert ScopedMutator.instantiated == 1

    # allowed_plugins=["All"] and None run both.
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["All"]
    ) == ["global_m", "scoped_m"]
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=None
    ) == ["global_m", "scoped_m"]

    # Per-user disabled_plugins takes precedence even when mode allows the plugin.
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], user_id=42, allowed_plugins=["scoped_m"]
    ) == ["global_m"]
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], user_id=42, allowed_plugins=["All"]
    ) == ["global_m"]


def test_failing_get_spec_is_not_cached_and_retries_cleanly(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "flaky.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin

        class FlakyPlugin(Plugin):
            attempts = 0

            def get_source_name(self) -> str:
                return "Flaky"

            def get_spec(self):
                FlakyPlugin.attempts += 1
                if FlakyPlugin.attempts == 1:
                    raise RuntimeError("transient spec failure")
                return [{
                    "name": "do",
                    "description": "recovered",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "ok"}
    """), encoding="utf-8")

    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    first = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    assert first == []
    assert "flaky" not in pm._plugin_specs_cache

    second = pm.get_functions_specs(helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"])
    assert [s["function"]["name"] for s in second] == ["flaky_do"]
    assert pm.plugins["flaky"].attempts == 2
    assert "flaky" in pm._plugin_specs_cache


@pytest.mark.asyncio
async def test_apply_mutators_respects_instance_level_mode_scoped_hooks(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

    class InstanceScopedMutator:
        plugin_id = "inst_scoped"
        mode_scoped_hooks = False

        def __init__(self):
            self.mode_scoped_hooks = True

        async def on_before_chat_request(self, messages, payload):
            return [*messages, "inst_scoped"]

    pm.plugins["inst_scoped"] = InstanceScopedMutator

    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["other"]
    ) == []
    assert await pm.apply_mutators(
        "on_before_chat_request", None, [], allowed_plugins=["inst_scoped"]
    ) == ["inst_scoped"]


def _cleanup_plugin_sys_modules(*plugin_names: str) -> None:
    for name in plugin_names:
        mod = f"bot.plugins.{name}"
        prefix = f"{mod}."
        for key in [k for k in list(sys.modules) if k == mod or k.startswith(prefix)]:
            sys.modules.pop(key, None)


@pytest.mark.asyncio
async def test_package_plugin_loads_from_init_and_executes(tmp_path):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_basic"
    pkg_dir.mkdir(parents=True)
    _write_plugin(pkg_dir / "__init__.py", "PkgBasicPlugin", "ping")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert "pkg_basic" in pm.plugins
        assert pm.plugins["pkg_basic"].__name__ == "PkgBasicPlugin"
        specs = pm.get_functions_specs(
            helper=None, model_to_use="llmgateway/high", allowed_plugins=["All"]
        )
        assert [s["function"]["name"] for s in specs] == ["pkg_basic_ping"]
        result = await pm.call_function("pkg_basic.ping", helper=None, arguments="{}")
        assert json.loads(result) == {"result": "ok"}
    finally:
        _cleanup_plugin_sys_modules("pkg_basic")


@pytest.mark.asyncio
async def test_package_plugin_supports_relative_imports(tmp_path):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_rel"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "helper.py").write_text(textwrap.dedent("""
        def compute_value() -> str:
            return "from_helper"
    """), encoding="utf-8")
    (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
        from ..plugin import Plugin
        from .helper import compute_value

        class PkgRelPlugin(Plugin):
            def get_source_name(self) -> str:
                return "PkgRel"

            def get_spec(self):
                return [{
                    "name": "run",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                return {"value": compute_value()}
    """), encoding="utf-8")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert "pkg_rel" in pm.plugins
        result = await pm.call_function("pkg_rel.run", helper=None, arguments="{}")
        assert json.loads(result) == {"value": "from_helper"}
    finally:
        _cleanup_plugin_sys_modules("pkg_rel")


def test_package_plugin_reexport_ignores_foreign_and_abstract_classes(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_reexport"
    pkg_dir.mkdir(parents=True)

    (tmp_path / "ext_pkg_plugin.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin

        class AForeignPlugin(Plugin):
            def get_source_name(self) -> str:
                return "Foreign"

            def get_spec(self):
                return []

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "foreign"}
    """), encoding="utf-8")

    (pkg_dir / "impl.py").write_text(textwrap.dedent("""
        from abc import abstractmethod
        from bot.plugins.plugin import Plugin

        class BaseAbstractPlugin(Plugin):
            @abstractmethod
            def custom_hook(self):
                raise NotImplementedError

        class ConcreteSubmodulePlugin(BaseAbstractPlugin):
            def custom_hook(self):
                return "ok"

            def get_source_name(self) -> str:
                return "Concrete"

            def get_spec(self):
                return [{
                    "name": "do",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                return {"result": "concrete"}
    """), encoding="utf-8")

    (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
        from ext_pkg_plugin import AForeignPlugin
        from .impl import BaseAbstractPlugin, ConcreteSubmodulePlugin

        __all__ = ["AForeignPlugin", "BaseAbstractPlugin", "ConcreteSubmodulePlugin"]
    """), encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert "pkg_reexport" in pm.plugins
        assert pm.plugins["pkg_reexport"].__name__ == "ConcreteSubmodulePlugin"
    finally:
        _cleanup_plugin_sys_modules("pkg_reexport")
        sys.modules.pop("ext_pkg_plugin", None)


def test_package_discovery_filters_non_plugin_directories(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()

    # Valid package
    (plugin_dir / "valid_pkg").mkdir()
    _write_plugin(plugin_dir / "valid_pkg" / "__init__.py", "ValidPkgPlugin", "do")

    # Directory without __init__.py
    (plugin_dir / "no_init_dir").mkdir()
    _write_plugin(plugin_dir / "no_init_dir" / "mod.py", "NoInitPlugin", "do")

    # Hidden, dunder, __pycache__, and NON_PLUGIN_NAMES directories
    for skipped in (".hidden_pkg", "__dunder_pkg", "__pycache__", "hooks"):
        d = plugin_dir / skipped
        d.mkdir()
        _write_plugin(d / "__init__.py", "SkippedPlugin", "do")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert list(pm.plugins.keys()) == ["valid_pkg"]
        assert pm._get_available_plugin_files() == ["valid_pkg"]
    finally:
        _cleanup_plugin_sys_modules("valid_pkg", ".hidden_pkg", "__dunder_pkg", "__pycache__", "hooks")


def test_package_and_file_conflict_non_strict_prefers_package(tmp_path, caplog):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "dup_mod"
    pkg_dir.mkdir(parents=True)

    _write_plugin(plugin_dir / "dup_mod.py", "FileDupPlugin", "from_file")
    _write_plugin(pkg_dir / "__init__.py", "PkgDupPlugin", "from_pkg")

    try:
        with caplog.at_level("WARNING"):
            pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert pm.plugins["dup_mod"].__name__ == "PkgDupPlugin"
        assert any("Ambiguous plugin 'dup_mod'" in rec.message for rec in caplog.records)
    finally:
        _cleanup_plugin_sys_modules("dup_mod")


def test_package_and_file_conflict_strict_raises(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "dup_strict"
    pkg_dir.mkdir(parents=True)

    _write_plugin(plugin_dir / "dup_strict.py", "FileDupPlugin", "from_file")
    _write_plugin(pkg_dir / "__init__.py", "PkgDupPlugin", "from_pkg")
    monkeypatch.setenv("PLUGIN_STRICT_VALIDATION", "true")

    try:
        with pytest.raises(ValueError, match="Ambiguous plugin 'dup_strict'"):
            PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    finally:
        _cleanup_plugin_sys_modules("dup_strict")


def test_package_plugin_enabled_plugins_and_validation(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins"
    (plugin_dir / "pkg_good").mkdir(parents=True)
    _write_plugin(plugin_dir / "pkg_good" / "__init__.py", "PkgGoodPlugin", "do")

    (plugin_dir / "pkg_broken").mkdir(parents=True)
    (plugin_dir / "pkg_broken" / "__init__.py").write_text(
        "raise RuntimeError('boom')\n", encoding="utf-8"
    )

    try:
        pm = PluginManager(
            config={"plugins": ["pkg_good"]},
            plugins_directory=str(plugin_dir),
        )
        assert list(pm.plugins.keys()) == ["pkg_good"]

        monkeypatch.setenv("PLUGIN_STRICT_VALIDATION", "true")
        with pytest.raises(ValueError, match="Enabled plugins failed to load: \\['pkg_broken'\\]"):
            PluginManager(
                config={"plugins": ["pkg_broken"]},
                plugins_directory=str(plugin_dir),
            )

        with pytest.raises(ValueError, match="Enabled plugins not found: \\['pkg_goo'\\].*pkg_good"):
            PluginManager(
                config={"plugins": ["pkg_goo"]},
                plugins_directory=str(plugin_dir),
            )
    finally:
        _cleanup_plugin_sys_modules("pkg_good", "pkg_broken")


@pytest.fixture
def restore_real_plugin_modules():
    """Временные agent_tools/skills затирают в sys.modules настоящие модули — возвращаем их."""
    names = ("agent_tools", "skills")
    saved = {
        k: v for k, v in sys.modules.items()
        if any(k == f"bot.plugins.{n}" or k.startswith(f"bot.plugins.{n}.") for n in names)
    }
    yield
    _cleanup_plugin_sys_modules(*names)
    sys.modules.update(saved)


def test_legacy_skills_alias_in_plugins_allow_list(tmp_path, monkeypatch, caplog, restore_real_plugin_modules):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "agent_tools.py", "AgentToolsLegacyPlugin", "do")
    monkeypatch.setenv("PLUGIN_STRICT_VALIDATION", "true")
    with caplog.at_level(logging.WARNING):
        pm = PluginManager(config={"plugins": ["skills"]}, plugins_directory=str(plugin_dir))
    assert list(pm.plugins.keys()) == ["agent_tools"]
    assert pm.enabled_plugins == ["agent_tools"]
    assert any("deprecated" in r.getMessage() for r in caplog.records)


def test_legacy_alias_not_applied_when_real_plugin_exists(tmp_path, caplog, restore_real_plugin_modules):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "skills.py", "RealSkillsPlugin", "do")
    _write_plugin(plugin_dir / "agent_tools.py", "AgentToolsLegacyPlugin", "do")
    with caplog.at_level(logging.WARNING):
        pm = PluginManager(config={"plugins": ["skills"]}, plugins_directory=str(plugin_dir))
    assert list(pm.plugins.keys()) == ["skills"]
    assert not any("deprecated" in r.getMessage() for r in caplog.records)


def test_filter_allowed_plugins_maps_legacy_name(tmp_path, monkeypatch, restore_real_plugin_modules):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    _write_plugin(plugin_dir / "agent_tools.py", "AgentToolsLegacyPlugin", "do")
    monkeypatch.setenv("PLUGIN_STRICT_VALIDATION", "true")
    pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
    assert pm.filter_allowed_plugins(["skills", "agent_tools"]) == ["agent_tools"]
    pm.plugins.clear()
    with pytest.raises(ValueError):
        pm.filter_allowed_plugins(["skills"])


def test_legacy_alias_tables_are_consistent():
    from bot.plugin_manager import LEGACY_PLUGIN_ALIASES
    from bot.plugins.agent_tools import AgentToolsPlugin

    assert AgentToolsPlugin.legacy_plugin_ids == {
        old for old, new in LEGACY_PLUGIN_ALIASES.items() if new == AgentToolsPlugin.plugin_id
    }


def test_package_plugin_supports_future_annotations_with_dataclass(tmp_path):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_dc"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
        from __future__ import annotations

        from dataclasses import dataclass
        from bot.plugins.plugin import Plugin

        @dataclass
        class Item:
            name: str
            count: int = 1

        class PkgDataclassPlugin(Plugin):
            def get_source_name(self) -> str:
                return "PkgDC"

            def get_spec(self):
                return [{
                    "name": "make",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                item = Item(name="test")
                return {"name": item.name, "count": item.count}
    """), encoding="utf-8")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))

        assert "pkg_dc" in pm.plugins
        assert pm.plugins["pkg_dc"].__name__ == "PkgDataclassPlugin"
    finally:
        _cleanup_plugin_sys_modules("pkg_dc")


@pytest.mark.asyncio
async def test_package_plugin_reinitialize_and_sys_modules_cleanup_on_error(tmp_path):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_reload"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "sub.py").write_text("VALUE = 'v1'\n", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin
        from .sub import VALUE

        class PkgReloadPlugin(Plugin):
            def get_source_name(self) -> str:
                return "PkgReload"

            def get_spec(self):
                return [{
                    "name": "ver",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }]

            async def execute(self, function_name, helper, **kwargs):
                return {"value": VALUE}
    """), encoding="utf-8")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
        res1 = await pm.call_function("pkg_reload.ver", helper=None, arguments="{}")
        assert json.loads(res1) == {"value": "v1"}
        assert "bot.plugins.pkg_reload" in sys.modules
        assert "bot.plugins.pkg_reload.sub" in sys.modules

        # Update submodule and reinitialize -> picks up new submodule state.
        (pkg_dir / "sub.py").write_text("VALUE = 'v2_reloaded'\n", encoding="utf-8")
        importlib.invalidate_caches()
        pm.reinitialize()
        res2 = await pm.call_function("pkg_reload.ver", helper=None, arguments="{}")
        assert json.loads(res2) == {"value": "v2_reloaded"}

        # Break __init__.py after importing submodule -> sys.modules entries must be cleaned up.
        (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
            from . import sub
            raise RuntimeError("broken on reload")
        """), encoding="utf-8")
        pm.reinitialize()
        assert "pkg_reload" not in pm.plugins
        assert "bot.plugins.pkg_reload" not in sys.modules
        assert "bot.plugins.pkg_reload.sub" not in sys.modules
    finally:
        _cleanup_plugin_sys_modules("pkg_reload")


def test_package_plugin_commands_are_collected(tmp_path):
    plugin_dir = tmp_path / "plugins"
    pkg_dir = plugin_dir / "pkg_cmd"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text(textwrap.dedent("""
        from bot.plugins.plugin import Plugin

        class PkgCmdPlugin(Plugin):
            def get_source_name(self) -> str:
                return "PkgCmd"

            def get_spec(self):
                return []

            async def execute(self, function_name, helper, **kwargs):
                return {}

            def get_commands(self):
                return [{
                    "command": "pkgcmd",
                    "description": "Package command",
                    "handler": self._handle,
                }]

            async def _handle(self, update, context):
                return None
    """), encoding="utf-8")

    try:
        pm = PluginManager(config={"plugins": []}, plugins_directory=str(plugin_dir))
        commands = pm.get_plugin_commands()
        assert len(commands) == 1
        assert commands[0]["command"] == "pkgcmd"
        assert commands[0]["plugin_name"] == "pkg_cmd"
    finally:
        _cleanup_plugin_sys_modules("pkg_cmd")
