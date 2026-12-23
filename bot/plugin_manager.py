import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import importlib
import importlib.util
import inspect
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import difflib

from .plugins.background import BackgroundTask
from .plugins.db_handle import DbHandle
from .plugins.plugin import Plugin
from .user_settings import (
    USER_DISABLED_SKILLS_SETTING,
    USER_DISABLED_PLUGINS_SETTING,
    get_user_settings,
    normalize_string_list,
)
from .tool_result import tool_response_error, tool_response_succeeded
from .validation import validate_function_args

logger = logging.getLogger(__name__)
FRAMEWORK_TOOL_ARGS = {"chat_id", "user_id", "message_id", "request_context"}
# Файлы в каталоге плагинов, которые плагинами не являются: базовый класс и
# служебные модули фреймворка (импортируются напрямую, а не через загрузчик).
NON_PLUGIN_MODULES = {
    '__init__.py', 'plugin.py', 'background.py', 'db_handle.py', 'hooks.py',
}
NON_PLUGIN_NAMES = {Path(name).stem for name in NON_PLUGIN_MODULES}
# Старые имена плагинов -> текущие. Нужны, чтобы PLUGINS/allow-list со старым
# именем не падали при PLUGIN_STRICT_VALIDATION=true.
LEGACY_PLUGIN_ALIASES = {"skills": "agent_tools"}
MODEL_FUNCTION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class _RequestUserSettingsCache:
    manager_id: int
    user_id: int | None
    loaded: bool = False
    disabled_plugins: frozenset[str] = field(default_factory=frozenset)
    disabled_skills: frozenset[str] = field(default_factory=frozenset)


_request_user_settings_cache: ContextVar[_RequestUserSettingsCache | None] = ContextVar(
    "request_user_settings_cache",
    default=None,
)


class PluginManager:

    def __init__(self, config, plugins_directory="plugins"):
        self.config = dict(config or {})
        self.plugins = {}
        self.plugin_instances = {}
        self.load_errors: dict[str, str] = {}
        self.openai = None
        self.bot = None
        self.db = None
        self.db_handle: DbHandle | None = None
        self._background_tasks: dict[str, asyncio.Task] = {}
        self.enabled_plugins = [p for p in (self.config.get('plugins', []) or []) if p]
        self._legacy_alias_warned: set[str] = set()
        self.strict_validation = str(os.getenv("PLUGIN_STRICT_VALIDATION", "false")).lower() == "true"
        self.storage_root = os.getenv("PLUGIN_STORAGE_ROOT")
        if not self.storage_root:
            self.storage_root = str((Path(__file__).resolve().parent.parent / "data").resolve())
        os.makedirs(self.storage_root, exist_ok=True)
        self._model_tool_name_to_canonical: dict[str, str] = {}
        self._canonical_tool_name_to_model: dict[str, str] = {}
        self._function_index: dict[str, tuple[str, dict]] | None = None
        self._plugin_specs_cache: dict[str, list[dict]] = {}

        current_dir = Path(__file__).parent
        self.plugins_directory = current_dir / plugins_directory

        self.load_plugins()

    def set_openai(self, openai):
        """Устанавливает ссылку на openai и обновляет все существующие инстансы плагинов"""
        self.openai = openai
        self.bot = getattr(openai, "bot", None)
        for _plugin_name, instance in self.plugin_instances.items():
            if (
                getattr(instance, "openai", None) is openai
                and getattr(instance, "db_handle", self.db_handle) is self.db_handle
            ):
                continue
            self._call_initialize(
                instance,
                openai=openai,
                bot=self.bot,
                storage_root=self.storage_root,
                db=getattr(self, "db_handle", None),
                plugin_config=self._plugin_config_segment(instance),
                invalidate_function_index=self.invalidate_function_index,
            )

    def set_db(self, db) -> None:
        """Устанавливает ссылку на БД для чтения пользовательских настроек.

        Идемпотентен: безопасно вызывать повторно (и с тем же `db`, и с новым).
        Также пересоздаёт ``self.db_handle`` (async-фасад) при каждом вызове.
        """
        self.db = db
        self.db_handle = DbHandle(db) if db is not None else None
        if self.openai is not None:
            self.set_openai(self.openai)

    def _call_initialize(self, plugin: Plugin, **kwargs: Any) -> None:
        """Call ``plugin.initialize`` with only the kwargs its signature accepts.

        This is the compatibility shim that lets the framework pass new
        parameters (``db``, ``plugin_config``) without breaking plugins that
        still use the legacy ``(openai, bot, storage_root)`` signature.
        """
        method = getattr(plugin, "initialize", None)
        if method is None:
            return
        try:
            sig = inspect.signature(method)
        except (TypeError, ValueError):
            # Builtin / C-implemented — fall back to passing everything and
            # tolerating TypeError at the call boundary.
            try:
                method(**kwargs)
            except TypeError:
                logger.debug(
                    "plugin %s initialize did not accept new kwargs; calling empty",
                    getattr(plugin, "plugin_id", None) or type(plugin).__name__,
                )
                method()
            return

        params = sig.parameters
        accepts_var_keyword = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if accepts_var_keyword:
            filtered = kwargs
        else:
            filtered = {k: v for k, v in kwargs.items() if k in params}

        method(**filtered)

    def _plugin_config_segment(self, plugin: Plugin) -> Dict[str, Any]:
        """Return the config slice for ``plugin``: keys whose name starts with its prefix.

        Keys are kept with their original prefix (plugin slices its own).
        """
        try:
            prefix = plugin.get_config_prefix()
        except Exception:  # noqa: BLE001 — never let plugin code break init
            prefix = None
        if not prefix:
            return {}
        config = getattr(self, "config", None) or {}
        return {k: v for k, v in config.items() if k.startswith(prefix)}

    @contextmanager
    def user_settings_scope(self, user_id: int | None):
        """Cache user settings-derived values for one request/task context."""
        current = _request_user_settings_cache.get()
        if current is not None and current.manager_id == id(self) and current.user_id == user_id:
            yield
            return
        token = _request_user_settings_cache.set(
            _RequestUserSettingsCache(manager_id=id(self), user_id=user_id)
        )
        try:
            yield
        finally:
            _request_user_settings_cache.reset(token)

    async def preload_user_settings_async(self, user_id: int | None) -> None:
        """Populate the active user_settings_scope cache via the async DB path.

        No-op if there is no db, no user_id, or no active scope for this task —
        callers that skip this still fall back to the existing sync read inside
        `_request_user_settings`, now bounded by `Database`'s op-lock timeout.
        """
        if self.db is None or user_id is None:
            return
        cache = _request_user_settings_cache.get()
        if cache is None or cache.manager_id != id(self) or cache.user_id != user_id:
            return
        if cache.loaded:
            return
        get_async = getattr(self.db, "get_user_settings_async", None)
        if not callable(get_async):
            return
        settings = get_async(user_id)
        if inspect.isawaitable(settings):
            settings = await settings
        settings = settings if isinstance(settings, dict) else {}
        cache.disabled_plugins = frozenset(
            normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING))
        )
        cache.disabled_skills = frozenset(
            normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING))
        )
        cache.loaded = True

    @asynccontextmanager
    async def user_settings_scope_async(self, user_id: int | None):
        """`user_settings_scope` + `preload_user_settings_async` in one call."""
        with self.user_settings_scope(user_id):
            await self.preload_user_settings_async(user_id)
            yield

    def _request_user_settings(self, user_id: int | None) -> _RequestUserSettingsCache | None:
        if self.db is None or user_id is None:
            return None

        cache = _request_user_settings_cache.get()
        if cache is not None and cache.manager_id == id(self) and cache.user_id == user_id:
            if not cache.loaded:
                settings = get_user_settings(self.db, user_id)
                cache.disabled_plugins = frozenset(
                    normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING))
                )
                cache.disabled_skills = frozenset(
                    normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING))
                )
                cache.loaded = True
            return cache

        settings = get_user_settings(self.db, user_id)
        return _RequestUserSettingsCache(
            manager_id=id(self),
            user_id=user_id,
            loaded=True,
            disabled_plugins=frozenset(
                normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING))
            ),
            disabled_skills=frozenset(
                normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING))
            ),
        )

    def disabled_plugins_for_user(self, user_id: int | None) -> set[str]:
        """Возвращает множество имён плагинов, отключённых пользователем."""
        settings = self._request_user_settings(user_id)
        if settings is None:
            return set()
        return set(settings.disabled_plugins)

    def disabled_skills_for_user(self, user_id: int | None) -> set[str]:
        """Возвращает множество skills, отключённых пользователем."""
        settings = self._request_user_settings(user_id)
        if settings is None:
            return set()
        return set(settings.disabled_skills)

    def is_plugin_disabled_for_user(self, plugin_name: str | None, user_id: int | None) -> bool:
        """Отключён ли `plugin_name` для `user_id`. Пустое/None имя плагина → False."""
        return bool(plugin_name) and plugin_name in self.disabled_plugins_for_user(user_id)

    def _discover_plugin_entries(self) -> dict[str, Path]:
        """Возвращает отсортированное отображение имя_плагина -> путь к файлу или __init__.py пакета."""
        plugins_path = Path(self.plugins_directory)
        if not plugins_path.exists() or not plugins_path.is_dir():
            return {}

        entries: dict[str, Path] = {}

        for p in sorted(plugins_path.glob("*.py")):
            if (
                not p.is_file()
                or p.name in NON_PLUGIN_MODULES
                or p.name.startswith(".")
                or p.name.startswith("__")
            ):
                continue
            entries[p.stem] = p

        for p in sorted(plugins_path.iterdir()):
            if not p.is_dir():
                continue
            name = p.name
            if (
                name == "__pycache__"
                or name.startswith(".")
                or name.startswith("__")
                or name in NON_PLUGIN_NAMES
            ):
                continue
            pkg_path = p / "__init__.py"
            if not pkg_path.is_file():
                continue
            if name in entries:
                file_path = entries[name]
                if self.strict_validation:
                    raise ValueError(
                        f"Ambiguous plugin '{name}': both {file_path} and {pkg_path} exist"
                    )
                logger.warning(
                    "Ambiguous plugin '%s': both %s and %s exist; using package %s",
                    name,
                    file_path,
                    pkg_path,
                    pkg_path,
                )
            entries[name] = pkg_path

        return dict(sorted(entries.items()))

    def load_plugins(self):
        """Загружает все плагины из указанной директории."""
        # Очищаем существующие плагины и их инстансы перед загрузкой
        self.plugins.clear()
        self.plugin_instances.clear()
        self.load_errors.clear()

        entries = self._discover_plugin_entries()
        self.enabled_plugins = self._resolve_legacy_plugin_names(self.enabled_plugins, entries)
        for plugin_name, plugin_path in entries.items():
            if self.enabled_plugins and plugin_name not in self.enabled_plugins:
                continue
            plugin_module = self.load_plugin_module(plugin_name, plugin_path=plugin_path)
            if plugin_module:
                self.register_plugin(plugin_name, plugin_module)

        self._validate_enabled_plugins()
        self.invalidate_function_index()

    def load_plugin_module(self, plugin_name, plugin_path: Path | None = None):
        """Загружает модуль плагина по имени."""
        module_name = f"bot.plugins.{plugin_name}"
        is_package = False
        try:
            if plugin_path is None:
                pkg_init = Path(self.plugins_directory) / plugin_name / "__init__.py"
                if pkg_init.is_file():
                    plugin_path = pkg_init
                else:
                    plugin_path = Path(self.plugins_directory) / f"{plugin_name}.py"

            is_package = plugin_path.name == "__init__.py"
            if is_package:
                spec = importlib.util.spec_from_file_location(
                    module_name,
                    plugin_path,
                    submodule_search_locations=[str(plugin_path.parent)],
                )
                prefix = f"{module_name}."
                for key in [k for k in sys.modules if k == module_name or k.startswith(prefix)]:
                    sys.modules.pop(key, None)
                assert spec is not None and spec.loader is not None
                plugin_module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = plugin_module
                spec.loader.exec_module(plugin_module)
                return plugin_module

            spec = importlib.util.spec_from_file_location(module_name, plugin_path)
            assert spec is not None and spec.loader is not None
            plugin_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(plugin_module)
            return plugin_module
        except Exception as e:
            if is_package:
                prefix = f"{module_name}."
                for key in [k for k in sys.modules if k == module_name or k.startswith(prefix)]:
                    sys.modules.pop(key, None)
            self.load_errors[plugin_name] = f"{type(e).__name__}: {e}"
            logger.error(
                "Ошибка при загрузке плагина %s: %s",
                plugin_name,
                e,
                exc_info=True,
            )
            return None

    def register_plugin(self, plugin_name, plugin_module):
        """Регистрирует плагин в менеджере"""
        try:
            # Получаем класс плагина из модуля
            plugin_classes = [
                cls
                for name, cls in inspect.getmembers(plugin_module, inspect.isclass)
                if (
                    issubclass(cls, Plugin)
                    and cls is not Plugin
                    and not inspect.isabstract(cls)
                    and cls.__module__ == plugin_module.__name__
                )
            ]

            if not plugin_classes and hasattr(plugin_module, "__path__"):
                pkg_prefix = f"{plugin_module.__name__}."
                plugin_classes = [
                    cls
                    for name, cls in inspect.getmembers(plugin_module, inspect.isclass)
                    if (
                        issubclass(cls, Plugin)
                        and cls is not Plugin
                        and not inspect.isabstract(cls)
                        and cls.__module__.startswith(pkg_prefix)
                    )
                ]

            if not plugin_classes:
                logger.warning(f"No plugin class found in {plugin_name}")
                return

            # Регистрируем первый найденный класс плагина
            self.plugins[plugin_name] = plugin_classes[0]
            logger.info(f"Successfully registered plugin: {plugin_name}")

        except Exception as e:
            self.load_errors[plugin_name] = f"{type(e).__name__}: {e}"
            logger.error(
                "Error registering plugin %s: %s",
                plugin_name,
                e,
                exc_info=True,
            )

    async def execute(self, plugin_name, user_id, *args):
        """Единый интерфейс для вызова плагинов."""
        if plugin_name not in self.plugins:
            return f"Плагин {plugin_name} не найден."

        # Используем get_plugin и передаем user_id при создании
        plugin_instance = self.get_plugin(plugin_name)
        if not plugin_instance:
            return f"Не удалось создать экземпляр плагина {plugin_name}."

        if hasattr(plugin_instance, "execute"):
            result = await plugin_instance.execute(*args)
            return result
        else:
            return f"Плагин {plugin_name} не поддерживает метод execute."

    def reinitialize(self):
        """Переинициализирует плагин менеджер (перезагружает плагины)."""
        logger.info("Переинициализация плагинов...")
        self.plugins.clear()  # Очищаем список зарегистрированных плагинов
        self.load_plugins()  # Перезагружаем плагины из директории
        logger.info("Плагины переинициализированы.")

    def get_functions_specs(self, helper, model_to_use, allowed_plugins=None):
        """
        Return the list of function specs that can be called by the model

        :param helper: OpenAIHelper instance
        :param model_to_use: Model name
        :param allowed_plugins: List of allowed plugin names or ['All'] or ['None']
        :return: List of function specifications
        """
        # Если разрешенных плагинов нет или ['None'], возвращаем пустой список
        if not allowed_plugins or allowed_plugins == ['None']:
            return []

        seen_functions = set()
        all_specs = []

        # Перебираем все плагины
        for plugin_name, _plugin_class in self.plugins.items():
            # Пропускаем плагин если он не в списке разрешенных (кроме случая ['All'])
            if allowed_plugins != ['All'] and plugin_name not in allowed_plugins:
                continue

            try:
                plugin_instance = self.get_plugin(plugin_name)
                if not plugin_instance:
                    continue

                specs = self._get_normalized_specs(plugin_name, plugin_instance)
                for spec in specs:
                    if spec and spec.get('name') not in seen_functions:
                        seen_functions.add(spec.get('name'))
                        all_specs.append(spec)
                    elif spec:
                        msg = f"Duplicate function name detected: {spec.get('name')} in {plugin_name}"
                        if self.strict_validation:
                            raise ValueError(msg)
                        logger.warning(msg)
            except Exception as e:
                if self.strict_validation:
                    raise
                logger.error(f"Error instantiating plugin {plugin_name}: {str(e)}")
                continue

        return self._format_specs_for_model(all_specs)

    def _format_specs_for_model(self, specs):
        """
        Wrap function specs in the envelope expected by the target provider.
        Currently only the OpenAI-compatible [{"type": "function", "function": {...}}]
        form is produced; every model reaches this gateway as an OpenAI-compatible
        alias (see bot/model_constants.py).
        """
        model_specs = [self._spec_for_model(spec) for spec in specs]
        return [{"type": "function", "function": spec} for spec in model_specs]

    def _spec_for_model(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        model_spec = dict(spec)
        name = str(model_spec.get("name") or "")
        if name:
            model_spec["name"] = self.to_model_function_name(name)
        return model_spec

    def to_model_function_name(self, function_name: str) -> str:
        canonical = str(function_name or "")
        if not canonical:
            return canonical
        if not hasattr(self, "_model_tool_name_to_canonical"):
            self._model_tool_name_to_canonical = {}
        if not hasattr(self, "_canonical_tool_name_to_model"):
            self._canonical_tool_name_to_model = {}
        cached = self._canonical_tool_name_to_model.get(canonical)
        if cached:
            return cached

        candidate = canonical if MODEL_FUNCTION_NAME_RE.fullmatch(canonical) else re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            canonical,
        ).strip("_")
        if not candidate:
            candidate = "tool"

        existing = self._model_tool_name_to_canonical.get(candidate)
        if existing and existing != canonical:
            digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]
            candidate = f"{candidate}_{digest}"

        self._model_tool_name_to_canonical[candidate] = canonical
        self._canonical_tool_name_to_model[canonical] = candidate
        return candidate

    def to_canonical_function_name(self, function_name: str) -> str:
        name = str(function_name or "")
        if not hasattr(self, "_model_tool_name_to_canonical"):
            self._model_tool_name_to_canonical = {}
        if not hasattr(self, "_canonical_tool_name_to_model"):
            self._canonical_tool_name_to_model = {}
        return self._model_tool_name_to_canonical.get(name, name)

    def invalidate_spec_cache(self, plugin_name: str | None = None) -> None:
        """Сбрасывает кэш нормализованных спеков (для одного плагина или всех)."""
        self._function_index = None
        cache = getattr(self, "_plugin_specs_cache", None)
        if cache is None:
            self._plugin_specs_cache = {}
            return
        if plugin_name is None:
            cache.clear()
        else:
            cache.pop(plugin_name, None)

    def invalidate_function_index(self) -> None:
        """Явно сбрасывает индекс «имя функции → (плагин, spec)».

        Вызывается после load_plugins()/reinitialize() (набор плагинов мог
        измениться) и любым плагином с динамическими спеками после изменения
        набора инструментов (см. MCPServerPlugin.register_server/remove_server/
        _refresh_server_tools).
        """
        self._function_index = None
        self.invalidate_spec_cache()

    def _get_normalized_specs(self, plugin_name: str, plugin_instance: Plugin) -> List[Dict]:
        if getattr(plugin_instance, "has_dynamic_specs", False):
            return self._normalize_specs(plugin_instance.get_spec(), plugin_instance)
        cache = getattr(self, "_plugin_specs_cache", None)
        if cache is None:
            cache = {}
            self._plugin_specs_cache = cache
        cached = cache.get(plugin_name)
        if cached is not None:
            return cached
        specs = self._normalize_specs(plugin_instance.get_spec(), plugin_instance)
        cache[plugin_name] = specs
        return specs

    def _get_function_index(self) -> Dict[str, tuple]:
        if self._function_index is None:
            self._function_index = self._build_function_index()
        return self._function_index

    def _build_function_index(self) -> Dict[str, tuple]:
        """Полный проход по всем загруженным плагинам — ровно тот же цикл,
        что раньше выполнялся отдельно в get_plugin_name_by_function_name на
        каждый вызов. Один сломанный плагин не должен ронять сборку индекса —
        поведение один в один с текущим (см. test_call_function_lookup_skips_
        unrelated_broken_plugin), strict_validation здесь сознательно не
        учитывается (этот метод никогда не raise'ит — как и оба публичных
        метода, которые он заменяет)."""
        index: Dict[str, tuple] = {}
        for plugin_name in self.plugins.keys():
            try:
                plugin_instance = self.get_plugin(plugin_name)
                if not plugin_instance:
                    continue
                specs = self._get_normalized_specs(plugin_name, plugin_instance)
            except Exception as exc:  # noqa: BLE001 — см. docstring
                logger.error(
                    "Error building function index for plugin %s: %s",
                    plugin_name, exc, exc_info=True,
                )
                continue
            for spec in specs:
                name = spec.get("name")
                if not name:
                    continue
                # setdefault: первый встреченный плагин побеждает при коллизии
                # имён — так же, как сегодняшний линейный проход возвращает
                # первое совпадение по self.plugins.keys().
                index.setdefault(name, (plugin_name, spec))
                model_name = self.to_model_function_name(name)
                if model_name != name:
                    index.setdefault(model_name, (plugin_name, spec))
        return index

    def _lookup_function(self, function_name):
        canonical = self.to_canonical_function_name(function_name)
        index = self._get_function_index()
        entry = index.get(canonical) or index.get(function_name)
        if entry is not None:
            return entry
        # Промах: спека могла появиться после последней сборки индекса без
        # явного invalidate_function_index() (например, плагин не вызвал
        # колбэк). Пересобираем один раз и пробуем снова — не бесконечный
        # цикл, т.к. второй промах просто возвращает None, как и сегодня.
        self.invalidate_function_index()
        index = self._get_function_index()
        return index.get(canonical) or index.get(function_name)

    async def call_function(self, function_name, helper, arguments, request_context=None):
        """
        Call a function based on the name and parameters provided
        """
        function_name = self.to_canonical_function_name(function_name)
        started = time.monotonic()
        parsed_args: Dict[str, Any] = {}
        status = "error"
        error_msg = None
        direct_result = False
        plugin = self.__get_plugin_by_function_name(function_name)
        if not plugin:
            error_msg = f'Function {function_name} not found'
            await self._record_tool_call_event(
                helper,
                function_name,
                parsed_args,
                status=status,
                duration_ms=self._elapsed_ms(started),
                error=error_msg,
                direct_result=direct_result,
                request_context=request_context,
            )
            return json.dumps({'error': error_msg})

        try:
            logger.debug(f"Пытаемся разобрать аргументы функции {function_name}: {arguments}")
            parsed_args = json.loads(arguments)
            framework_args = {}
            if isinstance(parsed_args, dict):
                parsed_args.pop("request_context", None)
                if request_context is not None:
                    parsed_args.pop("chat_id", None)
                    parsed_args.pop("user_id", None)
                    parsed_args.pop("message_id", None)
                    framework_args = {
                        "chat_id": request_context.plugin_chat_id,
                        "user_id": request_context.user_id,
                        "request_context": request_context,
                    }
                    if request_context.message_id is not None:
                        framework_args["message_id"] = request_context.message_id

            spec = self.get_spec_by_function_name(function_name)
            if not spec:
                error_msg = f'Function spec for {function_name} not found'
                return json.dumps({'error': error_msg}, ensure_ascii=False)
            params = spec.get("parameters") or {}
            properties = params.get("properties") or {}
            validation_args = {
                key: value
                for key, value in parsed_args.items()
                if key not in FRAMEWORK_TOOL_ARGS or key in properties
            }
            for key, value in framework_args.items():
                if key in properties:
                    validation_args[key] = value
            errors = validate_function_args(spec, validation_args)
            if errors:
                error_msg = f'Invalid args for {function_name}: {errors}'
                return json.dumps({'error': error_msg}, ensure_ascii=False)

            if request_context is not None:
                parsed_args.update(framework_args)

            guard_result = await self._guard_tool_call(function_name, parsed_args, request_context=request_context)
            if guard_result:
                status = "error"
                error_msg = str(guard_result.get("error") or "Tool call blocked by plugin guard")
                return json.dumps(guard_result, ensure_ascii=False)

            logger.debug(f"Вызываем функцию {function_name} с аргументами: {parsed_args}")
            base_name = function_name.split(".", 1)[-1]
            result = await plugin.execute(base_name, helper, **parsed_args)

            logger.debug(f"Результат выполнения функции {function_name}: {result}")
            status = "success"
            if isinstance(result, dict):
                direct_result = isinstance(result.get("direct_result"), dict)
                if not tool_response_succeeded(result):
                    status = "error"
                    error_msg = tool_response_error(result)
            return json.dumps(result, default=str, ensure_ascii=False)

        except json.JSONDecodeError as e:
            error_msg = f"Ошибка разбора JSON аргументов функции {function_name}: {e}, Аргументы: {arguments}"
            logger.error(error_msg)
            return json.dumps({'error': error_msg}, ensure_ascii=False)
        except Exception as e:
            error_msg = f"Ошибка выполнения функции {function_name}: {str(e)}"
            logger.error(error_msg)
            return json.dumps({'error': error_msg}, ensure_ascii=False)
        finally:
            await self._record_tool_call_event(
                helper,
                function_name,
                parsed_args,
                status=status,
                duration_ms=self._elapsed_ms(started),
                error=error_msg,
                direct_result=direct_result,
                request_context=request_context,
            )

    async def _guard_tool_call(self, function_name, parsed_args, *, request_context=None):
        for plugin_name in sorted(self.plugins.keys()):
            try:
                plugin = self.get_plugin(plugin_name)
            except Exception:
                logger.debug("Failed to instantiate plugin guard %s", plugin_name, exc_info=True)
                continue
            guard = getattr(plugin, "guard_tool_call", None)
            if not callable(guard):
                continue
            try:
                result = guard(
                    function_name=function_name,
                    arguments=parsed_args,
                    request_context=request_context,
                )
                if inspect.isawaitable(result):
                    result = await result
            except Exception:
                logger.exception("Tool-call guard failed in plugin %s", plugin_name)
                continue
            if result:
                return result
        return None

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return max(0, int((time.monotonic() - started) * 1000))

    async def _record_tool_call_event(
        self,
        helper,
        function_name: str,
        parsed_args: Dict[str, Any],
        *,
        status: str,
        duration_ms: int,
        error: str | None,
        direct_result: bool,
        request_context=None,
    ) -> None:
        db = getattr(helper, "db", None) if helper is not None else None
        record_async = getattr(db, "record_tool_call_event_async", None)
        record: Any = getattr(db, "record_tool_call_event", None)
        if not callable(record_async) and not callable(record):
            return

        chat_id = getattr(request_context, "chat_id", None) if request_context is not None else None
        user_id = getattr(request_context, "user_id", None) if request_context is not None else None
        request_id = getattr(request_context, "request_id", None) if request_context is not None else None
        if chat_id is None:
            chat_id = parsed_args.get("chat_id")
        if user_id is None:
            user_id = parsed_args.get("user_id")

        event_kwargs = dict(
            function_name=function_name,
            plugin_name=self.get_plugin_name_by_function_name(function_name),
            status=status,
            duration_ms=duration_ms,
            error=error,
            direct_result=direct_result,
            chat_id=chat_id,
            user_id=user_id,
            request_id=request_id,
        )
        try:
            if callable(record_async):
                await record_async(**event_kwargs)
            else:
                record(**event_kwargs)
        except Exception:
            logger.debug("Failed to record tool-call telemetry for %s", function_name, exc_info=True)

    def get_plugin_source_name(self, function_name) -> str:
        """
        Return the source name of the plugin
        """
        plugin = self.__get_plugin_by_function_name(function_name)
        if not plugin:
            return ''
        return plugin.get_source_name()

    def get_spec_by_function_name(self, function_name):
        entry = self._lookup_function(function_name)
        return entry[1] if entry else None

    def get_plugin_name_by_function_name(self, function_name):
        entry = self._lookup_function(function_name)
        return entry[0] if entry else None

    def is_function_allowed(self, function_name, allowed_plugins):
        function_name = self.to_canonical_function_name(function_name)
        if allowed_plugins == ['All']:
            return True
        if not allowed_plugins or allowed_plugins == ['None']:
            return False
        plugin_name = self.get_plugin_name_by_function_name(function_name)
        return plugin_name in allowed_plugins

    def get_subagent_function_specs(
        self,
        helper,
        model_to_use,
        parent_allowed_plugins=None,
        blocked_function_names=None,
    ):
        """
        Return tool specs available to a subagent: same allow-list as the parent,
        minus an explicit set of blocked function names. Always returns OpenAI-style
        specs; subagents do not currently support the Google function_declarations form.
        """
        blocked = set(blocked_function_names or ())
        specs = self.get_functions_specs(helper, model_to_use, [] if parent_allowed_plugins is None else parent_allowed_plugins)
        if isinstance(specs, dict):
            return [], set()
        filtered = []
        allowed_function_names = set()
        for tool in specs or []:
            function_spec = tool.get("function") or {}
            name = function_spec.get("name")
            canonical_name = self.to_canonical_function_name(name)
            if not name or canonical_name in blocked:
                continue
            filtered.append(tool)
            allowed_function_names.add(canonical_name)
        return filtered, allowed_function_names

    def __get_plugin_by_function_name(self, function_name):
        """
        Находит плагин по имени функции
        """
        plugin_name = self.get_plugin_name_by_function_name(function_name)
        if not plugin_name:
            return None
        return self.get_plugin(plugin_name)

    def get_plugin(self, plugin_name):
        """
        Returns the plugin instance with the given name

        :param plugin_name: The name of the plugin
        :return: The plugin instance or None if not found
        """
        # Проверяем кеш инстансов
        if plugin_name in self.plugin_instances:
            instance = self.plugin_instances[plugin_name]
            if not hasattr(instance, 'openai') or not instance.openai:
                self._call_initialize(
                    instance,
                    openai=self.openai,
                    bot=self.bot,
                    storage_root=self.storage_root,
                    db=getattr(self, "db_handle", None),
                    plugin_config=self._plugin_config_segment(instance),
                    invalidate_function_index=self.invalidate_function_index,
                )
            if not getattr(instance, "plugin_id", None):
                instance.plugin_id = plugin_name
            if not getattr(instance, "function_prefix", None):
                instance.function_prefix = instance.plugin_id
            return instance

        # Если инстанса нет в кеше, создаем новый
        plugin_class = self.plugins.get(plugin_name)
        if plugin_class:
            instance = plugin_class()
            if not getattr(instance, "plugin_id", None):
                instance.plugin_id = plugin_name
            if not getattr(instance, "function_prefix", None):
                instance.function_prefix = instance.plugin_id
            if self.openai or self.storage_root:
                self._call_initialize(
                    instance,
                    openai=self.openai,
                    bot=self.bot,
                    storage_root=self.storage_root,
                    db=getattr(self, "db_handle", None),
                    plugin_config=self._plugin_config_segment(instance),
                    invalidate_function_index=self.invalidate_function_index,
                )
            self.plugin_instances[plugin_name] = instance
            return instance
        return None

    def close_all(self):
        for instance in self.plugin_instances.values():
            try:
                instance.close()
            except Exception as exc:
                logger.warning(f"Error closing plugin {instance}: {exc}")

    async def close_all_async(self) -> None:
        """Await async cleanup on every loaded plugin.

        Mirrors close_all() but for plugins that need async teardown.
        Exceptions per plugin are logged and swallowed — every plugin gets
        its chance to clean up.
        """
        for instance in self.plugin_instances.values():
            try:
                await instance.close_async()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Error in close_async for plugin %s: %s",
                    type(instance).__name__,
                    exc,
                )

    def _normalize_specs(self, specs: List[Dict], plugin_instance: Plugin) -> List[Dict]:
        normalized = []
        prefix = plugin_instance.get_function_prefix()
        for spec in specs:
            if not spec or "name" not in spec:
                continue
            name = spec["name"]
            if "." not in name:
                spec = dict(spec)
                spec["name"] = f"{prefix}.{name}"
            normalized.append(spec)
        return normalized

    def _validate_enabled_plugins(self):
        if not self.enabled_plugins:
            return
        missing = [p for p in self.enabled_plugins if p and p not in self.plugins]
        if not missing:
            return

        available_files = self._get_available_plugin_files()
        failed_to_load = [p for p in missing if p in available_files]
        unknown = [p for p in missing if p not in available_files]

        messages = []
        if failed_to_load:
            messages.append(f"Enabled plugins failed to load: {failed_to_load}")
        if unknown:
            suggestions = {
                name: self._suggest_plugin_names(name, available_files)
                for name in unknown
            }
            messages.append(
                "Enabled plugins not found: "
                f"{unknown}. Suggestions: {suggestions}"
            )

        msg = " | ".join(messages)
        if self.strict_validation:
            raise ValueError(msg)
        logger.error(msg)

    def _get_available_plugin_files(self) -> list[str]:
        return list(self._discover_plugin_entries().keys())

    def _suggest_plugin_names(self, name: str, candidates: list[str]) -> list[str]:
        if not name or not candidates:
            return []
        return difflib.get_close_matches(name, candidates, n=3, cutoff=0.6)

    def _resolve_legacy_plugin_names(self, names, known) -> list[str]:
        """Подменяет устаревшие имена плагинов на текущие; `known` - реально существующие имена
        (если плагин с таким именем есть, алиас не применяется). Порядок сохраняется, дубли убираются."""
        resolved: list[str] = []
        for name in names:
            target = LEGACY_PLUGIN_ALIASES.get(name)
            if target and name not in known:
                if name not in self._legacy_alias_warned:
                    self._legacy_alias_warned.add(name)
                    logger.warning(
                        "Plugin name '%s' is deprecated, use '%s' instead (it enables the whole '%s' plugin)",
                        name,
                        target,
                        target,
                    )
                name = target
            if name not in resolved:
                resolved.append(name)
        return resolved

    def filter_allowed_plugins(self, allowed_plugins: List[str] | None) -> List[str]:
        if not allowed_plugins or allowed_plugins == ['None']:
            return []
        if allowed_plugins == ['All']:
            return ['All']
        allowed_plugins = self._resolve_legacy_plugin_names(allowed_plugins, self.plugins)
        missing = [p for p in allowed_plugins if p not in self.plugins]
        if missing:
            msg = f"Allowed plugins not found: {missing}"
            if self.strict_validation:
                raise ValueError(msg)
            logger.error(msg)
        return [p for p in allowed_plugins if p in self.plugins]

    def has_plugin(self, plugin_name: str) -> bool:
        """Проверяет существование плагина по имени"""
        return plugin_name in self.plugins

    def get_plugin_commands(self) -> List[Dict]:
        """Возвращает список всех команд от всех плагинов с базовой валидацией."""
        commands = []
        seen_commands = set()
        for plugin_name in self.plugins.keys():
            try:
                plugin_instance = self.get_plugin(plugin_name)
                if not plugin_instance:
                    continue

                plugin_commands = plugin_instance.get_commands() or []
                for cmd in plugin_commands:
                    normalized = self._validate_and_normalize_command(cmd, plugin_name)
                    if not normalized:
                        continue
                    if normalized.get("command"):
                        if normalized["command"] in seen_commands:
                            logger.error(
                                f"Duplicate plugin command '{normalized['command']}' from {plugin_name}"
                            )
                            continue
                        seen_commands.add(normalized["command"])
                    commands.append(normalized)
            except Exception as e:
                logger.error(f"Ошибка при получении команд плагина {plugin_name}: {e}")
        return commands

    def build_bot_commands(self) -> Dict[str, List[Dict]]:
        """
        Build plugin command registrations and menu entries.
        Returns:
          - plugin_commands: validated command dicts (for handlers)
          - menu_entries: list of dicts with command/description for menus
        """
        plugin_commands = self.get_plugin_commands()
        menu_entries = []
        for cmd in plugin_commands:
            if cmd.get("add_to_menu") and cmd.get("command") and cmd.get("description"):
                menu_entries.append({
                    "command": cmd["command"],
                    "description": cmd["description"],
                })
        return {"plugin_commands": plugin_commands, "menu_entries": menu_entries}

    def _validate_and_normalize_command(self, cmd: Dict, plugin_name: str) -> Dict | None:
        if not isinstance(cmd, dict):
            logger.error(f"Invalid command definition from {plugin_name}: not a dict")
            return None

        if cmd.get("callback_query_handler") and cmd.get("callback_pattern"):
            cmd = dict(cmd)
            cmd["plugin_name"] = plugin_name
            cmd.setdefault("handler_kwargs", {})
            return cmd

        command = cmd.get("command")
        description = cmd.get("description")
        handler = cmd.get("handler")
        if not command or not description or not handler:
            logger.error(f"Invalid command definition from {plugin_name}: {cmd}")
            return None

        if isinstance(command, str) and command.startswith("/"):
            command = command[1:]

        if not isinstance(command, str) or " " in command:
            logger.error(f"Invalid command name from {plugin_name}: {command}")
            return None

        if not callable(handler):
            logger.error(f"Invalid handler for command '{command}' from {plugin_name}")
            return None

        normalized = dict(cmd)
        normalized["command"] = command
        normalized.setdefault("handler_kwargs", {})
        normalized.setdefault("add_to_menu", True)
        normalized["plugin_name"] = plugin_name
        return normalized

    def get_message_handlers(self) -> List[Dict]:
        """Возвращает список обработчиков сообщений от всех плагинов."""
        handlers = []
        for plugin_name in self.plugins.keys():
            plugin_instance = self.get_plugin(plugin_name)
            if plugin_instance:
                plugin_handlers = plugin_instance.get_message_handlers()
                for handler in plugin_handlers:
                    if 'plugin_name' not in handler:
                        handler['plugin_name'] = plugin_name
                handlers.extend(plugin_handlers)
        return handlers

    def get_prompt_handlers(self) -> List[Dict]:
        """Возвращает список pre-chat обработчиков обычного текста от всех плагинов."""
        handlers = []
        for plugin_name in self.plugins.keys():
            plugin_instance = self.get_plugin(plugin_name)
            if plugin_instance:
                plugin_handlers = plugin_instance.get_prompt_handlers()
                for handler in plugin_handlers:
                    if 'plugin_name' not in handler:
                        handler['plugin_name'] = plugin_name
                handlers.extend(plugin_handlers)
        return handlers

    def get_plugin_help_texts(self) -> List[Dict]:
        """Возвращает дополнительные help-тексты от всех плагинов."""
        help_texts = []
        for plugin_name in self.plugins.keys():
            try:
                plugin_instance = self.get_plugin(plugin_name)
                if not plugin_instance:
                    continue
                help_text = plugin_instance.get_help_text()
                if help_text:
                    help_texts.append({
                        "plugin_name": plugin_name,
                        "text": help_text,
                    })
            except Exception as e:
                logger.error(f"Ошибка при получении help-текста плагина {plugin_name}: {e}")
        return help_texts

    # ------------------------------------------------------------------ #
    # Hook framework (Stage 0)                                           #
    # ------------------------------------------------------------------ #

    def _active_plugin_instances(
        self,
        user_id: int | None,
        *,
        allowed_plugins: list[str] | set[str] | frozenset[str] | None = None,
    ) -> List[Plugin]:
        """Return live plugin instances respecting per-user disabled set.

        Order is **sorted by plugin_name** for deterministic sequential hooks.
        """
        disabled = self.disabled_plugins_for_user(user_id)
        if allowed_plugins is None or "All" in allowed_plugins:
            enforce_mode_scope = False
            allowed_set: frozenset[str] = frozenset()
        elif not allowed_plugins or (len(allowed_plugins) == 1 and "None" in allowed_plugins):
            enforce_mode_scope = True
            allowed_set = frozenset()
        else:
            enforce_mode_scope = True
            allowed_set = frozenset(allowed_plugins)

        result: List[Plugin] = []
        for plugin_name in sorted(self.plugins.keys()):
            if plugin_name in disabled:
                continue
            out_of_mode = enforce_mode_scope and plugin_name not in allowed_set
            if out_of_mode and getattr(self.plugins.get(plugin_name), "mode_scoped_hooks", False):
                continue
            try:
                instance = self.get_plugin(plugin_name)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "plugin_hook_error",
                    extra={
                        "plugin_id": plugin_name,
                        "hook": "instance",
                        "event": "get_plugin",
                        "exc_class": type(exc).__name__,
                    },
                    exc_info=exc,
                )
                continue
            if instance is None:
                continue
            if out_of_mode and getattr(instance, "mode_scoped_hooks", False):
                continue
            result.append(instance)
        return result

    def _log_hook_error(
        self, plugin: Plugin, event_name: str, hook_kind: str, exc: BaseException
    ) -> None:
        plugin_id = getattr(plugin, "plugin_id", None) or type(plugin).__name__
        logger.error(
            "plugin_hook_error",
            extra={
                "plugin_id": plugin_id,
                "hook": hook_kind,
                "event": event_name,
                "exc_class": type(exc).__name__,
            },
            exc_info=exc,
        )

    async def dispatch_observe(
        self, event_name: str, payload: Any, *, user_id: int | None = None
    ) -> None:
        """Fan out an observer event to every subscribed plugin concurrently.

        Plugin exceptions are logged and swallowed; they never propagate.
        """
        async with self.user_settings_scope_async(user_id):
            plugins = self._active_plugin_instances(user_id)
            coros = []
            targets: List[Plugin] = []
            for plugin in plugins:
                method = getattr(plugin, event_name, None)
                if method is None:
                    continue
                coros.append(method(payload))
                targets.append(plugin)
            if not coros:
                return
            results = await asyncio.gather(*coros, return_exceptions=True)
            for plugin, result in zip(targets, results, strict=True):
                if isinstance(result, BaseException):
                    self._log_hook_error(plugin, event_name, "observe", result)

    async def dispatch_blocking(
        self, event_name: str, payload: Any, *, user_id: int | None = None
    ) -> None:
        """Run a blocking event sequentially; one plugin's failure does NOT stop others.

        Policy A: every subscriber gets a chance to handle the event; the
        dispatcher returns normally only after all of them have tried.
        """
        async with self.user_settings_scope_async(user_id):
            plugins = self._active_plugin_instances(user_id)
            for plugin in plugins:
                method = getattr(plugin, event_name, None)
                if method is None:
                    continue
                try:
                    await method(payload)
                except Exception as exc:  # noqa: BLE001
                    self._log_hook_error(plugin, event_name, "blocking", exc)

    async def collect_fragments(
        self, slot: str, payload: Any, *, user_id: int | None = None
    ) -> List[str]:
        """Collect non-empty string fragments from every subscribed plugin.

        Order matches the deterministic plugin order (sorted by plugin_name).
        Plugins that raise are skipped; plugins returning ``None`` or empty
        strings are skipped.
        """
        async with self.user_settings_scope_async(user_id):
            plugins = self._active_plugin_instances(user_id)
            fragments: List[str] = []
            for plugin in plugins:
                method = getattr(plugin, "contribute_prompt_fragment", None)
                if method is None:
                    continue
                try:
                    fragment = await method(slot, payload)
                except Exception as exc:  # noqa: BLE001
                    self._log_hook_error(plugin, slot, "fragment", exc)
                    continue
                if not fragment:
                    continue
                if not isinstance(fragment, str):
                    # Why: collect_fragments всегда ждёт строки; объекты идут через collect_objects.
                    logger.warning(
                        "Plugin %s returned non-string fragment for slot=%s (got %s); skipping",
                        type(plugin).__name__, slot, type(fragment).__name__,
                    )
                    continue
                fragments.append(fragment)
            return fragments

    async def collect_objects(
        self, slot: str, payload: Any, *, user_id: int | None = None
    ) -> List[Any]:
        """Collect non-None object contributions from every subscribed plugin.

        Order matches the deterministic plugin order (sorted by plugin_name).
        Plugins that raise are skipped. Plugins returning ``None`` are skipped;
        other falsy values (empty list, ``0``) are kept — caller decides semantics.
        """
        async with self.user_settings_scope_async(user_id):
            plugins = self._active_plugin_instances(user_id)
            objects: List[Any] = []
            for plugin in plugins:
                method = getattr(plugin, "contribute_prompt_fragment", None)
                if method is None:
                    continue
                try:
                    obj = await method(slot, payload)
                except Exception as exc:  # noqa: BLE001
                    self._log_hook_error(plugin, slot, "object", exc)
                    continue
                if obj is None:
                    continue
                objects.append(obj)
            return objects

    async def apply_mutators(
        self,
        event_name: str,
        payload: Any,
        value: Any,
        *,
        user_id: int | None = None,
        allowed_plugins: list[str] | set[str] | frozenset[str] | None = None,
    ) -> Any:
        """Run a mutator chain (currently used for ``on_before_chat_request``).

        Each plugin receives the latest ``value`` (plus ``payload``) and may
        return a replacement. ``None`` means "no change". On exception the
        previous good value is retained and the chain continues.
        """
        async with self.user_settings_scope_async(user_id):
            plugins = self._active_plugin_instances(user_id, allowed_plugins=allowed_plugins)
            for plugin in plugins:
                method = getattr(plugin, event_name, None)
                if method is None:
                    continue
                try:
                    new_value = await method(value, payload)
                except Exception as exc:  # noqa: BLE001
                    self._log_hook_error(plugin, event_name, "mutator", exc)
                    continue
                if new_value is not None:
                    value = new_value
            return value

    async def start_background_tasks(self, application: Any) -> None:
        """Start every plugin-declared background task as a supervised asyncio task.

        On exception inside the coroutine factory we log and sleep
        ``interval_seconds`` before retrying — the task is never permanently
        killed by a transient error.
        """
        for plugin_name in sorted(self.plugins.keys()):
            try:
                plugin = self.get_plugin(plugin_name)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Error initializing plugin %s background tasks: %s",
                    plugin_name,
                    exc,
                    exc_info=True,
                )
                continue
            if plugin is None:
                continue
            try:
                tasks = plugin.get_background_tasks() or []
            except Exception as exc:  # noqa: BLE001
                self._log_hook_error(plugin, "get_background_tasks", "background_init", exc)
                continue
            for task in tasks:
                if not isinstance(task, BackgroundTask):
                    logger.warning(
                        "plugin %s returned non-BackgroundTask entry; skipping",
                        plugin_name,
                    )
                    continue
                key = f"{plugin_name}.{task.name}"
                if key in self._background_tasks:
                    logger.warning("background task %s already running; skipping", key)
                    continue
                self._background_tasks[key] = asyncio.create_task(
                    self._background_task_loop(plugin_name, task, application),
                    name=key,
                )

    async def _background_task_loop(
        self,
        plugin_name: str,
        task: BackgroundTask,
        application: Any,
    ) -> None:
        while True:
            try:
                await task.coroutine_factory(application=application)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "background_task_error",
                    extra={
                        "plugin_id": plugin_name,
                        "task": task.name,
                        "exc_class": type(exc).__name__,
                    },
                    exc_info=exc,
                )
            try:
                await asyncio.sleep(task.interval_seconds)
            except asyncio.CancelledError:
                raise

    async def stop_background_tasks(self, timeout: float = 10.0) -> None:
        """Cancel all background tasks and wait up to ``timeout`` seconds."""
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks.values())
        for task in tasks:
            task.cancel()
        try:
            await asyncio.wait(tasks, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            logger.warning("error while stopping background tasks: %s", exc)
        self._background_tasks.clear()

    def register_plugin_schemas(self) -> None:
        """Execute DDL declared by every plugin via ``register_schema()``.

        Called from ``bot/__main__.py`` AFTER ``set_db`` and BEFORE
        ``set_openai`` so plugin-owned tables exist before ``initialize`` runs.

        Plugin instances are created here without invoking ``initialize`` —
        ``set_openai`` will run ``initialize`` exactly once per instance later.
        """
        if self.db is None:
            logger.debug("register_plugin_schemas called before set_db; skipping")
            return
        errors: list[tuple[str, BaseException]] = []
        for plugin_name in sorted(self.plugins.keys()):
            plugin = self._get_or_create_bare_instance(plugin_name)
            if plugin is None:
                continue
            try:
                statements = plugin.register_schema() or []
            except Exception as exc:  # noqa: BLE001
                self._log_hook_error(plugin, "register_schema", "schema", exc)
                errors.append((plugin_name, exc))
                continue
            if not statements:
                continue
            try:
                with self.db.get_connection() as conn:
                    for ddl in statements:
                        conn.execute(ddl)
            except Exception as exc:  # noqa: BLE001
                self._log_hook_error(plugin, "register_schema", "schema", exc)
                errors.append((plugin_name, exc))
        if errors:
            details = "; ".join(
                f"{plugin_name}: {type(exc).__name__}: {exc}"
                for plugin_name, exc in errors
            )
            raise RuntimeError(f"Plugin schema registration failed: {details}")

    def _get_or_create_bare_instance(self, plugin_name: str) -> Plugin | None:
        """Return cached instance or create a new one WITHOUT calling ``initialize``."""
        instance = self.plugin_instances.get(plugin_name)
        if instance is not None:
            return instance
        plugin_class = self.plugins.get(plugin_name)
        if plugin_class is None:
            return None
        instance = plugin_class()
        if not getattr(instance, "plugin_id", None):
            instance.plugin_id = plugin_name
        if not getattr(instance, "function_prefix", None):
            instance.function_prefix = instance.plugin_id
        self.plugin_instances[plugin_name] = instance
        return instance

    def get_status_summary(self) -> dict[str, Any]:
        """Return diagnostic summary of loaded plugins, load errors, and background tasks."""
        plugins_info: list[dict[str, Any]] = []
        for plugin_name in sorted(self.plugins.keys()):
            source_name = plugin_name
            tools_count = 0
            commands_count = 0
            background_tasks_count = 0
            try:
                instance = self.get_plugin(plugin_name)
                if instance is not None:
                    try:
                        source_name = str(instance.get_source_name() or plugin_name)
                    except Exception:  # noqa: BLE001
                        source_name = plugin_name
                    try:
                        specs = instance.get_spec() or []
                        tools_count = len(specs)
                    except Exception:  # noqa: BLE001
                        tools_count = 0
                    try:
                        commands = instance.get_commands() or []
                        commands_count = len(commands)
                    except Exception:  # noqa: BLE001
                        commands_count = 0
                    try:
                        bg_tasks = instance.get_background_tasks() or []
                        background_tasks_count = len(bg_tasks)
                    except Exception:  # noqa: BLE001
                        background_tasks_count = 0
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Error inspecting plugin %s for status summary: %s",
                    plugin_name,
                    exc,
                )
            plugins_info.append(
                {
                    "name": plugin_name,
                    "source_name": source_name,
                    "tools_count": tools_count,
                    "commands_count": commands_count,
                    "background_tasks_count": background_tasks_count,
                }
            )

        active_task_names = sorted(
            name
            for name, task in self._background_tasks.items()
            if task is not None and not task.done()
        )
        return {
            "loaded_count": len(self.plugins),
            "plugins": plugins_info,
            "load_errors": dict(self.load_errors),
            "active_background_tasks": {
                "count": len(active_task_names),
                "names": active_task_names,
            },
        }
