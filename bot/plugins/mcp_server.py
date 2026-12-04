from __future__ import annotations
import logging
from contextlib import AsyncExitStack
from typing import Dict, List, Any, Optional
import json
import asyncio
import math
import os
import tempfile
from pathlib import Path

from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp import ClientSession

from .plugin import Plugin
from .. import net_safety

logger = logging.getLogger(__name__)


def _mcp_input_schema_to_openai_parameters(input_schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """MCP inputSchema — уже полноценная JSON Schema (type/properties/required/enum/
    вложенные object и array), совпадающая по форме с полем "parameters" в OpenAI
    function calling. Поэтому берём её как есть, а не пересобираем по одному полю:
    старый код терял enum, вложенные объекты и всё, кроме верхнеуровневых type+description.
    """
    if isinstance(input_schema, dict) and input_schema:
        return input_schema
    return {"type": "object", "properties": {}, "required": []}


def _mcp_call_result_to_dict(result: Any) -> Dict[str, Any]:
    """call_mcp_function() отдаёт результат прямо в PluginManager.call_function()
    (bot/plugin_manager.py:487: json.dumps(result, default=str, ensure_ascii=False)).
    Без этой конвертации CallToolResult — pydantic-объект, json.dumps падает на нём и
    default=str превращает ответ в нечитаемый repr вместо текста/данных для модели.
    """
    is_error = getattr(result, "is_error", False)
    content = getattr(result, "content", None) or []
    texts = [block.text for block in content if getattr(block, "type", None) == "text"]
    if is_error:
        return {"error": "; ".join(texts) or "MCP tool call failed"}
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured if isinstance(structured, dict) else {"result": structured}
    other = [
        getattr(block, "type", None) or type(block).__name__
        for block in content
        if getattr(block, "type", None) != "text"
    ]
    out: Dict[str, Any] = {"result": "\n".join(texts) if texts else None}
    if other:
        # image/audio/resource blocks cannot be passed to the model as text; say so
        # instead of silently returning an empty result.
        out["omitted_content"] = other
        if not texts:
            out["result"] = f"[{len(other)} non-text content block(s) omitted: {', '.join(other)}]"
    return out


def _escape_md_legacy(text: str) -> str:
    """Экранирует спецсимволы Telegram legacy Markdown (_ * ` [)."""
    for ch in ("_", "*", "`", "["):
        text = text.replace(ch, f"\\{ch}")
    return text


def _escape_md_inline_code(text: str) -> str:
    """Заменяет обратный апостроф внутри inline-кода Telegram legacy Markdown."""
    return text.replace("`", "'")


class MCPServerPlugin(Plugin):
    """
    Плагин для поддержки сторонних MCP (Machine Conversation Protocol) серверов.
    Позволяет взаимодействовать с различными API, реализующими протокол MCP.
    """

    returns_untrusted_content = True
    dangerous_tools = frozenset({"register_mcp_server"})
    has_dynamic_specs = True

    def __init__(self):
        """Инициализация плагина"""
        self.openai = None
        self.bot = None
        self.servers = {}  # Словарь для хранения конфигураций серверов
        self.config_path: Path | None = None
        self.admin_ids = self._get_admin_ids()
        self.allowed_users = self._get_allowed_users()
        self.allow_private_hosts = os.getenv("MCP_ALLOW_PRIVATE_HOSTS", "false").strip().lower() in {
            "1", "true", "yes", "on",
        }  # тот же паттерн, что PluginManager.strict_validation, bot/plugin_manager.py:66
        self.max_response_bytes = int(os.getenv("MCP_MAX_RESPONSE_BYTES", "10000000"))
        self.sessions: Dict[str, ClientSession] = {}
        # Why: stdio_client + ClientSession используют anyio cancel scopes, которые
        # обязаны закрываться той же task, что открывала. Поэтому per-server
        # держим owner-task: она открывает stack, ждёт close_event, закрывает stack.
        self._session_owners: Dict[str, tuple[asyncio.Task, asyncio.Event]] = {}
        self._refresh_tasks: Dict[str, asyncio.Task] = {}
        self._connect_locks: Dict[str, asyncio.Lock] = {}
        self._invalidate_function_index = lambda: None

    def initialize(
        self, openai=None, bot=None, storage_root: str | None = None,
        invalidate_function_index=None,
    ) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        if invalidate_function_index is not None:
            self._invalidate_function_index = invalidate_function_index
        configured = os.getenv("MCP_SERVERS_CONFIG_PATH")
        if configured:
            self.config_path = Path(configured)
        elif storage_root:
            os.makedirs(storage_root, exist_ok=True)
            self.config_path = Path(storage_root) / "mcp_servers.json"
        else:
            self.config_path = self._get_config_path()
        self.load_servers_config()

    def _ensure_config_path(self) -> Path:
        if self.config_path is None:
            self.config_path = self._get_config_path()
        return self.config_path

    def _get_config_path(self) -> Path:
        """Получает путь к файлу конфигурации MCP серверов"""
        configured = os.getenv("MCP_SERVERS_CONFIG_PATH")
        if configured:
            return Path(configured)
        repo_root = Path(__file__).resolve().parent.parent.parent
        return repo_root / "data" / "mcp_servers.json"

    def _get_admin_ids(self) -> List[int]:
        """Получает список ID администраторов из переменной окружения"""
        admin_ids_str = os.getenv("ADMIN_USER_IDS", "")
        if not admin_ids_str or admin_ids_str == "-":
            return []
        
        try:
            return [int(user_id.strip()) for user_id in admin_ids_str.split(",") if user_id.strip()]
        except ValueError:
            logger.error("Некорректный формат ADMIN_USER_IDS, должны быть указаны числовые ID пользователей")
            return []

    def _get_allowed_users(self) -> Optional[List[int]]:
        """Получает список пользователей, которым разрешено использовать MCP серверы.

        Возвращает None для "*" (разрешено всем) или список user_id.
        При пустой строке, "-" или ошибке парсинга возвращает [] (fail-closed: только админы).
        """
        allowed_users_str = os.getenv("MCP_SERVERS_ALLOWED_USERS", "*").strip()
        if allowed_users_str == "*":
            # Разрешено всем пользователям
            return None
        if not allowed_users_str or allowed_users_str == "-":
            # Fail-closed: только администраторы
            return []

        try:
            # Парсим список идентификаторов
            return [int(user_id.strip()) for user_id in allowed_users_str.split(",") if user_id.strip()]
        except ValueError:
            logger.error("Некорректный формат MCP_SERVERS_ALLOWED_USERS, должны быть указаны числовые ID пользователей или *")
            return []

    def _get_request_timeout(self) -> float:
        """Единый парсер таймаута MCP_REQUEST_TIMEOUT для stdio и HTTP."""
        raw = os.getenv("MCP_REQUEST_TIMEOUT", "30")
        try:
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("timeout must be positive and finite")
            return value
        except (TypeError, ValueError):
            logger.warning("Некорректный MCP_REQUEST_TIMEOUT=%r, используем 30.0", raw)
            return 30.0

    def is_user_allowed(self, user_id: int) -> bool:
        """
        Проверяет, разрешено ли пользователю использовать MCP серверы
        
        :param user_id: ID пользователя
        :return: True если разрешено, False если нет
        """
        # Администраторам всегда разрешено
        if self.is_admin(user_id):
            return True
        
        # None означает "*" — разрешено всем
        if self.allowed_users is None:
            return True
        
        # Иначе проверяем наличие в списке разрешенных (пустой список = только админы)
        return user_id in self.allowed_users

    def load_servers_config(self):
        """Загружает конфигурацию серверов из JSON файла"""
        config_path = self._ensure_config_path()
        try:
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                if not isinstance(loaded, dict):
                    raise ValueError("MCP servers config must be a JSON object")
                self.servers = loaded
                logger.info(f"Загружена конфигурация {len(self.servers)} MCP серверов")
            else:
                self.servers = {}
                logger.info("Файл конфигурации MCP серверов не найден, используем пустой список")
                
                # Загружаем серверы по умолчанию из переменной окружения
                default_servers = os.getenv("DEFAULT_MCP_SERVERS", "")
                if default_servers:
                    self._load_default_servers(default_servers)
        except Exception as e:
            logger.error(
                "Ошибка при загрузке конфигурации MCP серверов из %s: %s; сохраняем текущую конфигурацию в памяти",
                config_path,
                str(e),
            )

    def _load_default_servers(self, default_servers_str: str):
        """Загружает серверы по умолчанию из переменной окружения"""
        try:
            for server_config in default_servers_str.split(","):
                parts = server_config.strip().split(":")
                if len(parts) >= 2:
                    server_name = parts[0].strip()
                    base_url = ":".join(parts[1:]).strip()  # Учитываем, что URL может содержать двоеточия
                    
                    # Инициализируем сервер без инструментов (они будут загружены при первом использовании)
                    self.servers[server_name] = {
                        "base_url": base_url,
                        "api_key": None,
                        "description": f"Сервер {server_name} по умолчанию",
                        "tools": []
                    }
                    logger.info(f"Добавлен сервер по умолчанию: {server_name} -> {base_url}")
        except Exception as e:
            logger.error(f"Ошибка при загрузке серверов по умолчанию: {str(e)}")

    def save_servers_config(self):
        """Сохраняет конфигурацию серверов в JSON файл атомарно."""
        config_path = self._ensure_config_path()
        tmp_path: Optional[str] = None
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(config_path.parent),
                prefix=f".{config_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(self.servers, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, config_path)
            tmp_path = None
            logger.info(f"Сохранена конфигурация {len(self.servers)} MCP серверов")
        except Exception as e:
            logger.error(f"Ошибка при сохранении конфигурации MCP серверов: {str(e)}")
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def is_admin(self, user_id: int) -> bool:
        """Проверяет, является ли пользователь администратором"""
        return user_id in self.admin_ids

    def get_source_name(self) -> str:
        """Возвращает имя источника плагина"""
        return "MCP Server"

    def get_spec(self) -> List[Dict]:
        """
        Возвращает спецификации функций, доступных через MCP серверы.

        Собирает спецификации от всех зарегистрированных MCP серверов.
        """
        specs = []
        
        # Добавляем функции управления серверами
        specs.append({
            "name": "register_mcp_server",
            "description": (
                "Register a new MCP server (HTTP or stdio) so its tools become available as model "
                "functions. Call only when an administrator explicitly asks to connect a specific "
                "MCP server; regular users may not register servers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "server_name": {
                        "type": "string",
                        "description": "Unique short server id, used as the prefix for its tool names."
                    },
                    "base_url": {
                        "type": "string",
                        "description": "Base HTTP(S) URL of the MCP server; required when transport='http'."
                    },
                    "api_key": {
                        "type": "string",
                        "description": "Optional Bearer token for HTTP transport, sent in the Authorization header."
                    },
                    "description": {
                        "type": "string",
                        "description": "Short purpose description shown in the server list."
                    },
                    "transport": {
                        "type": "string",
                        "description": "'http' for remote servers, 'stdio' for a local process.",
                        "enum": ["http", "stdio"]
                    },
                    "command": {
                        "type": "string",
                        "description": "Executable to launch for transport='stdio', e.g. 'npx' or an absolute binary path."
                    },
                    "args": {
                        "type": "array",
                        "description": "Command-line arguments for the stdio process.",
                        "items": {"type": "string"}
                    },
                    "env": {
                        "type": "object",
                        "description": "Extra environment variables for the stdio process, as a key→value object."
                    },
                    "user_id": {
                        "type": "integer",
                        "description": "Telegram user id of the caller; checked against the admin list."
                    }
                },
                "required": ["server_name"]
            }
        })

        specs.append({
            "name": "list_mcp_servers",
            "description": (
                "Return all registered MCP servers with their URL/transport and loaded tool count. "
                "Call to show which MCP sources are currently connected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "Telegram user id of the caller; used for logging."
                    }
                },
                "required": []
            }
        })

        specs.append({
            "name": "remove_mcp_server",
            "description": (
                "Remove a registered MCP server and disable all its tools. Call only on an explicit "
                "admin request, using the exact name shown by list_mcp_servers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "server_name": {
                        "type": "string",
                        "description": "Server name exactly as shown in list_mcp_servers."
                    },
                    "user_id": {
                        "type": "integer",
                        "description": "Telegram user id of the caller; checked against the admin list."
                    }
                },
                "required": ["server_name"]
            }
        })
        
        # Динамически добавляем функции от зарегистрированных серверов
        for server_name, server_config in self.servers.items():
            if not isinstance(server_config, dict):
                continue
            tools = server_config.get("tools")
            if isinstance(tools, list) and tools:
                for tool in tools:
                    if not isinstance(tool, dict):
                        continue
                    tool_name = tool.get("name")
                    if not isinstance(tool_name, str) or not tool_name:
                        continue
                    # Модифицируем спецификацию, добавляя серверу префикс
                    tool_spec = tool.copy()
                    tool_spec["name"] = f"{server_name}_{tool_name}"
                    tool_desc = tool.get("description") or f"Tool {tool_name}"
                    tool_spec["description"] = f"[{server_name}] {tool_desc}"
                    if not isinstance(tool_spec.get("parameters"), dict):
                        tool_spec["parameters"] = {"type": "object", "properties": {}, "required": []}
                    specs.append(tool_spec)
            else:
                # Если инструменты не загружены, планируем фоновое обновление, но
                # только когда есть запущенный event loop (get_spec может вызываться
                # синхронно при сборке схемы). Ссылку на task сохраняем, чтобы GC
                # не убил его и чтобы close_async мог дождаться завершения.
                self._schedule_tools_refresh(server_name)

        return specs

    def _schedule_tools_refresh(self, server_name: str) -> None:
        """Запускает _refresh_server_tools только если event loop работает.

        Без этой проверки asyncio.create_task() в синхронном get_spec падает
        RuntimeError'ом при первом вызове из инициализации.
        """
        existing = self._refresh_tasks.get(server_name)
        if existing is not None and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._refresh_server_tools(server_name))
        self._refresh_tasks[server_name] = task

        def _done(t: asyncio.Task) -> None:
            self._refresh_tasks.pop(server_name, None)
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                logger.error(f"Ошибка фонового обновления tools для {server_name}: {exc}")

        task.add_done_callback(_done)

    async def _refresh_server_tools(self, server_name: str):
        """
        Асинхронно обновляет список инструментов для сервера
        
        :param server_name: Имя сервера для обновления
        """
        if server_name not in self.servers:
            return
        
        server_config = self.servers[server_name]
        try:
            # Проверяем тип транспорта
            if server_config.get("transport") == "stdio":
                # Для stdio транспорта получаем инструменты через сессию
                session = await self._get_or_create_session(server_name)
                if session:
                    tools_data = await self._fetch_stdio_tools(session)
                    if tools_data:
                        server_config["tools"] = tools_data
                        self.save_servers_config()
                        self._invalidate_function_index()
                        logger.info(f"Обновлены инструменты для сервера {server_name} (stdio): {len(tools_data)} инструментов")
            else:
                # Для HTTP транспорта используем существующий метод
                tools_data = await self._fetch_server_tools(
                    server_config["base_url"], 
                    server_config.get("api_key")
                )
                
                if tools_data:
                    server_config["tools"] = tools_data
                    self.save_servers_config()
                    self._invalidate_function_index()
                    logger.info(f"Обновлены инструменты для сервера {server_name} (http): {len(tools_data)} инструментов")
                
        except Exception as e:
            logger.error(f"Ошибка при обновлении инструментов сервера {server_name}: {str(e)}")

    async def _fetch_stdio_tools(self, session: ClientSession) -> List[Dict]:
        """
        Получает список инструментов от MCP сервера через stdio транспорт
        
        :param session: Активная сессия клиента MCP
        :return: Список инструментов в формате спецификаций OpenAI
        """
        try:
            # list_tools() -> types.ListToolsResult; сами тулы лежат в .tools
            mcp_tools = await session.list_tools()

            openai_tools = []
            for tool in mcp_tools.tools:
                openai_tools.append({
                    "name": tool.name,
                    "description": tool.description or f"Инструмент {tool.name}",
                    # tool.input_schema — snake_case в mcp 2.x (было tool.inputSchema в 1.x)
                    "parameters": _mcp_input_schema_to_openai_parameters(tool.input_schema),
                })

            return openai_tools

        except Exception as e:
            logger.error(f"Ошибка при получении инструментов через stdio: {str(e)}")
            return []

    async def _get_or_create_session(self, server_name: str) -> Optional[ClientSession]:
        """
        Получает существующую сессию или создает новую для stdio транспорта
        """
        lock = self._connect_locks.setdefault(server_name, asyncio.Lock())
        async with lock:
            if server_name in self.sessions and self.sessions[server_name]:
                try:
                    # ClientSession.ping() не существует ни в mcp 1.26, ни в 2.1.1 —
                    # только send_ping(). До этой правки health-check всегда падал в
                    # except и код на каждый вызов молча пересоздавал stdio-процесс.
                    await self.sessions[server_name].send_ping()
                    return self.sessions[server_name]
                except Exception:
                    await self._close_session(server_name)

            return await self._connect_to_server(server_name)

    async def _close_session(self, server_name: str) -> None:
        """Сигналит owner-task закрыть stack и ждёт её завершения."""
        self.sessions.pop(server_name, None)
        entry = self._session_owners.pop(server_name, None)
        if entry is None:
            return
        owner_task, close_event = entry
        close_event.set()
        try:
            await owner_task
        except Exception as exc:
            logger.warning(f"Ошибка при закрытии MCP сессии {server_name}: {exc}")

    async def close_async(self) -> None:
        """Закрывает все stdio-сессии и отменяет фоновые refresh-задачи."""
        for task in list(self._refresh_tasks.values()):
            task.cancel()
        if self._refresh_tasks:
            await asyncio.gather(*self._refresh_tasks.values(), return_exceptions=True)
            self._refresh_tasks.clear()

        for server_name in list(self._session_owners.keys()):
            await self._close_session(server_name)
        self._connect_locks.clear()

    async def _connect_to_server(self, server_name: str) -> Optional[ClientSession]:
        """
        Подключается к MCP серверу через соответствующий транспорт
        
        :param server_name: Имя сервера
        :return: Клиентская сессия или None при ошибке
        """
        if server_name not in self.servers:
            return None
        
        server_config = self.servers[server_name]
        
        # Определяем тип транспорта
        transport_type = server_config.get("transport", "http")
        
        if transport_type == "stdio":
            return await self._connect_to_server_stdio(server_name)
        else:
            # По умолчанию используем HTTP транспорт
            # Для HTTP транспорта не нужна постоянная сессия
            return None

    async def _connect_to_server_stdio(self, server_name: str) -> Optional[ClientSession]:
        """
        Подключается к MCP серверу через Stdio транспорт
        
        :param server_name: Имя сервера
        :return: Клиентская сессия или None при ошибке
        """
        if server_name not in self.servers:
            return None
        
        server_config = self.servers[server_name]
        
        if "command" not in server_config:
            logger.error(f"Отсутствует команда для запуска MCP сервера {server_name}")
            return None
        
        server_params = StdioServerParameters(
            command=server_config["command"],
            args=server_config.get("args", []),
            env=server_config.get("env", {})
        )

        ready = asyncio.Event()
        close_event = asyncio.Event()
        result: Dict[str, Any] = {"session": None, "error": None}

        async def _owner() -> None:
            try:
                async with AsyncExitStack() as stack:
                    read_stream, write_stream = await stack.enter_async_context(
                        stdio_client(server_params)
                    )
                    timeout = self._get_request_timeout()
                    session = await stack.enter_async_context(
                        ClientSession(read_stream, write_stream, read_timeout_seconds=timeout)
                    )
                    await session.initialize()
                    result["session"] = session
                    ready.set()
                    await close_event.wait()
            except Exception as exc:
                result["error"] = exc
            finally:
                if not ready.is_set():
                    ready.set()

        owner_task = asyncio.create_task(_owner(), name=f"mcp_owner:{server_name}")
        await ready.wait()
        if result["error"] is not None:
            logger.error(
                f"Ошибка при подключении к MCP серверу {server_name} через stdio: {result['error']}"
            )
            return None
        session = result["session"]
        if session is None:
            return None
        self.sessions[server_name] = session
        self._session_owners[server_name] = (owner_task, close_event)
        logger.info(f"Установлено соединение с MCP сервером {server_name} через stdio транспорт")
        return session

    async def register_server(self, server_name: str, user_id: int, **kwargs) -> Dict:
        """
        Регистрирует новый MCP сервер и получает его функции.
        
        :param server_name: Уникальное имя сервера
        :param user_id: ID пользователя, выполняющего действие
        :param kwargs: Дополнительные параметры (base_url, api_key, description и т.д.)
        :return: Результат регистрации
        """
        try:
            # Проверяем права доступа
            if not self.is_admin(user_id):
                return {"error": self.t("mcp_register_admin_only")}
            
            # Проверяем, что сервер еще не зарегистрирован
            if server_name in self.servers:
                return {"error": self.t("mcp_server_already_registered", server_name=server_name)}
            
            # Определяем тип транспорта
            transport_type = kwargs.get("transport", "http").lower()
            
            if transport_type == "stdio":
                # Проверяем обязательные параметры для stdio транспорта
                if "command" not in kwargs:
                    return {"error": self.t("mcp_stdio_command_required")}
                
                # Создаем конфигурацию сервера
                self.servers[server_name] = {
                    "transport": "stdio",
                    "command": kwargs["command"],
                    "args": kwargs.get("args", []),
                    "env": kwargs.get("env", {}),
                    "description": kwargs.get("description", ""),
                    "tools": []
                }
                
                # Пытаемся подключиться и получить инструменты
                session = await self._connect_to_server_stdio(server_name)
                if not session:
                    # Удаляем сервер из конфигурации, если не удалось подключиться
                    del self.servers[server_name]
                    self._connect_locks.pop(server_name, None)
                    return {"error": self.t("mcp_stdio_connect_failed", server_name=server_name)}
                
                # Получаем список инструментов
                tools_data = await self._fetch_stdio_tools(session)
                
                if not tools_data:
                    # Закрываем stdio-сессию и удаляем сервер из конфигурации, если не удалось получить инструменты
                    await self._close_session(server_name)
                    self._connect_locks.pop(server_name, None)
                    del self.servers[server_name]
                    return {"error": self.t("mcp_tools_fetch_failed", server_name=server_name)}
                
                # Сохраняем инструменты в конфигурации
                self.servers[server_name]["tools"] = tools_data
                
            else:
                # Для HTTP транспорта
                if "base_url" not in kwargs:
                    return {"error": self.t("mcp_http_url_required")}
                
                # Получаем список инструментов от MCP сервера через HTTP
                tools_data = await self._fetch_server_tools(kwargs["base_url"], kwargs.get("api_key"))
                
                if not tools_data:
                    return {"error": self.t("mcp_http_tools_fetch_failed", base_url=kwargs["base_url"])}
                
                # Сохраняем конфигурацию сервера
                self.servers[server_name] = {
                    "transport": "http",
                    "base_url": kwargs["base_url"],
                    "api_key": kwargs.get("api_key"),
                    "description": kwargs.get("description", ""),
                    "tools": tools_data
                }
            
            # Сохраняем конфигурацию в файл
            self.save_servers_config()
            self._invalidate_function_index()
            
            tool_names = [tool["name"] for tool in self.servers[server_name]["tools"]]
            
            return {
                "success": True,
                "message": self.t("mcp_server_registered", server_name=server_name),
                "transport": transport_type,
                "tools_count": len(self.servers[server_name]["tools"]),
                "tools": tool_names
            }
            
        except Exception as e:
            logger.error(f"Ошибка при регистрации сервера {server_name}: {str(e)}")
            return {"error": str(e)}

    async def list_servers(self) -> Dict:
        """
        Возвращает список всех зарегистрированных MCP серверов.
        
        :return: Список серверов с их описаниями
        """
        result: Dict[str, Any] = {
            "servers": []
        }
        
        for server_name, config in self.servers.items():
            if not isinstance(config, dict):
                continue
            raw_tools = config.get("tools")
            valid_tools = [
                tool["name"]
                for tool in (raw_tools if isinstance(raw_tools, list) else [])
                if isinstance(tool, dict) and isinstance(tool.get("name"), str) and tool["name"]
            ]
            server_info = {
                "name": server_name,
                "transport": config.get("transport", "http"),
                "base_url": config.get("base_url", ""),
                "command": config.get("command", ""),
                "args": config.get("args", []),
                "description": config.get("description", ""),
                "tools_count": len(valid_tools),
                "tools": valid_tools,
            }
            result["servers"].append(server_info)
        
        return result

    async def remove_server(self, server_name: str, user_id: int, **_kwargs) -> Dict:
        """
        Удаляет зарегистрированный MCP сервер.
        
        :param server_name: Имя сервера для удаления
        :param user_id: ID пользователя, выполняющего действие
        :return: Результат удаления
        """
        # Проверяем права доступа
        if not self.is_admin(user_id):
            return {"error": self.t("mcp_remove_admin_only")}
            
        if server_name not in self.servers:
            return {"error": self.t("mcp_server_not_found", server_name=server_name)}

        # Удаляем из self.servers до любых await, чтобы исключить гонку/KeyError при конкурентном вызове
        self.servers.pop(server_name, None)

        # Отменяем и дожидаемся фоновой задачи обновления инструментов, если она есть
        refresh_task = self._refresh_tasks.pop(server_name, None)
        if refresh_task is not None and not refresh_task.done():
            refresh_task.cancel()
            await asyncio.gather(refresh_task, return_exceptions=True)

        # Закрываем активную сессию и чистим per-server lock, чтобы они не
        # утекали при последующих регистрациях с тем же или другими именами.
        await self._close_session(server_name)
        self._connect_locks.pop(server_name, None)

        # Сохраняем обновленную конфигурацию
        self.save_servers_config()
        self._invalidate_function_index()

        return {
            "success": True,
            "message": self.t("mcp_server_removed", server_name=server_name)
        }

    async def call_mcp_function(self, server_name: str, function_name: str, **kwargs) -> Dict:
        """
        Вызывает функцию на удаленном MCP сервере.
        
        :param server_name: Имя сервера
        :param function_name: Имя функции для вызова
        :param kwargs: Аргументы для функции
        :return: Результат выполнения функции
        """
        if server_name not in self.servers:
            return {"error": self.t("mcp_server_not_found", server_name=server_name)}
        
        server_config = self.servers[server_name]
        
        # Определяем тип транспорта
        transport_type = server_config.get("transport", "http")
        
        if transport_type == "stdio":
            # Для stdio транспорта
            try:
                # Получаем или создаем сессию
                session = await self._get_or_create_session(server_name)
                if not session:
                    return {"error": self.t("mcp_connect_failed", server_name=server_name)}
                
                # Вызываем инструмент
                result = await session.call_tool(function_name, arguments=kwargs)
                converted = _mcp_call_result_to_dict(result)
                serialized_size = len(
                    json.dumps(converted, ensure_ascii=False, default=str).encode("utf-8")
                )
                if serialized_size > self.max_response_bytes:
                    return {
                        "error": (
                            f"MCP stdio response exceeded limit "
                            f"({serialized_size} > {self.max_response_bytes} bytes)"
                        )
                    }
                return converted
            except Exception as e:
                logger.error(f"Ошибка при вызове функции {function_name} через stdio: {str(e)}")
                return {"error": str(e)}
        else:
            # Для HTTP транспорта используем существующий код
            base_url = server_config["base_url"]
            api_key = server_config.get("api_key")
            
            # Подготовка заголовков
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            
            # Подготовка данных запроса
            request_data = {
                "name": function_name,
                "arguments": kwargs
            }
            
            # Устанавливаем таймаут из конфигурации
            timeout = self._get_request_timeout()
            
            try:
                # Выполнение запроса к MCP серверу
                response = await net_safety.safe_request(
                    "POST",
                    f"{base_url.rstrip('/')}/execute",
                    headers=headers,
                    json=request_data,
                    timeout=timeout,
                    max_bytes=self.max_response_bytes,
                    allow_private=self.allow_private_hosts,
                )
                response.raise_for_status()
                result = response.json()

                return result

            except net_safety.SafeHTTPStatusError as e:
                logger.error(f"HTTP ошибка при вызове функции {function_name} на сервере {server_name}: {e}")
                return {
                    "error": self.t(
                        "mcp_http_error",
                        status_code=e.response.status_code,
                        response_text=e.response.text
                    )
                }
            except Exception as e:
                logger.error(f"Ошибка при вызове функции {function_name} на сервере {server_name}: {str(e)}")
                return {"error": str(e)}

    async def handle_mcp_servers_command(self, update, context):
        """
        Обработчик команды для управления MCP серверами.
        """
        user_id = update.effective_user.id
        
        # Проверяем права доступа для команды управления
        is_admin = self.is_admin(user_id)
        is_allowed = self.is_user_allowed(user_id)
        
        if not is_allowed:
            return {"text": self.t("mcp_access_denied"), "parse_mode": "Markdown"}
        
        servers_info = await self.list_servers()
        servers = servers_info.get("servers", [])
        
        if not servers:
            if not is_admin:
                return {"text": self.t("mcp_admin_only"), "parse_mode": "Markdown"}
        
        result = self.t("mcp_list_title") + "\n\n"
        for server in servers:
            name = _escape_md_legacy(str(server['name']))
            transport = _escape_md_legacy(str(server.get('transport', 'http')))
            result += f"• **{name}**\n"
            result += self.t("mcp_transport_label", transport=transport) + "\n"
            if server.get('transport') == 'stdio':
                raw_args = server.get('args')
                args_str = ' '.join(str(a) for a in raw_args) if isinstance(raw_args, list) else ''
                cmd = f"{server.get('command', '')} {args_str}".strip()
                result += self.t(
                    "mcp_command_label",
                    command=_escape_md_inline_code(cmd),
                ) + "\n"
            else:
                url = str(server.get('base_url', ''))
                result += self.t("mcp_url_label", url=_escape_md_inline_code(url)) + "\n"
            if server.get("description"):
                result += self.t(
                    "mcp_description_label",
                    description=_escape_md_legacy(str(server['description'])),
                ) + "\n"
            result += self.t("mcp_tools_count_label", count=server['tools_count']) + "\n\n"
        
        if is_admin:
            result += "\n" + self.t("mcp_admin_section_title") + "\n"
            result += self.t("mcp_admin_add_http") + "\n"
            result += self.t("mcp_admin_add_stdio") + "\n"
            result += self.t("mcp_admin_remove")
        
        return {"text": result, "parse_mode": "Markdown"}

    async def _fetch_server_tools(self, base_url: str, api_key: Optional[str] = None) -> List[Dict]:
        """
        Получает список инструментов от MCP сервера через HTTP
        
        :param base_url: URL MCP сервера
        :param api_key: API ключ для авторизации (опционально)
        :return: Список инструментов
        """
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        timeout = self._get_request_timeout()
        
        try:
            response = await net_safety.safe_get(
                f"{base_url.rstrip('/')}/tools",
                headers=headers,
                timeout=timeout,
                max_bytes=self.max_response_bytes,
                allow_private=self.allow_private_hosts,
            )
            response.raise_for_status()
            return response.json()

        except Exception as e:
            logger.error(f"Ошибка при получении инструментов с {base_url}: {str(e)}")
            return []

    async def execute(self, function_name: str, helper: Any, **kwargs) -> Dict:
        """
        Выполняет функции для MCP серверов.
        
        :param function_name: Имя функции для выполнения
        :param helper: Вспомогательный объект OpenAIHelper
        :param kwargs: Аргументы для функции
        :return: JSON-совместимый ответ
        """
        try:
            # Получаем ID пользователя (может отсутствовать)
            request_context = kwargs.get("request_context")
            user_id = kwargs.get("user_id")
            if user_id is None and request_context is not None:
                user_id = getattr(request_context, "user_id", None)

            # Отфильтровываем служебные ключи плагина
            clean_kwargs = {
                k: v for k, v in kwargs.items()
                if k not in ("user_id", "chat_id", "message_id", "request_context")
            }
            
            # Если user_id отсутствует и это вызов функции управления MCP сервером,
            # возвращаем ошибку авторизации
            if user_id is None:
                if function_name in ["register_mcp_server", "remove_mcp_server"]:
                    return {"error": self.t("mcp_user_id_required")}
            
            # Функции управления серверами
            if function_name == "register_mcp_server":
                if not user_id or not self.is_admin(user_id):
                    return {"error": self.t("mcp_manage_admin_only")}
                return await self.register_server(user_id=user_id, **clean_kwargs)
                
            elif function_name == "list_mcp_servers":
                if self.allowed_users is not None and (user_id is None or not self.is_user_allowed(user_id)):
                    return {"error": self.t("mcp_access_denied")}
                return await self.list_servers()
                
            elif function_name == "remove_mcp_server":
                if not user_id or not self.is_admin(user_id):
                    return {"error": self.t("mcp_manage_admin_only")}
                return await self.remove_server(user_id=user_id, **clean_kwargs)
            
            # Проверка прав доступа для использования инструментов MCP серверов
            if self.allowed_users is not None and (user_id is None or not self.is_user_allowed(user_id)):
                return {"error": self.t("mcp_access_denied")}
            
            # Проверяем, является ли это вызовом функции MCP сервера.
            # Сортируем по длине имени сервера по убыванию и проверяем, что
            # original_function_name действительно есть среди tools этого сервера.
            for server_name, server_config in sorted(
                self.servers.items(), key=lambda item: len(item[0]), reverse=True
            ):
                if not isinstance(server_config, dict):
                    continue
                prefix = f"{server_name}_"
                if function_name.startswith(prefix):
                    original_function_name = function_name[len(prefix):]
                    raw_tools = server_config.get("tools")
                    tool_names = {
                        t["name"]
                        for t in (raw_tools if isinstance(raw_tools, list) else [])
                        if isinstance(t, dict) and isinstance(t.get("name"), str)
                    }
                    if original_function_name not in tool_names:
                        continue
                    return await self.call_mcp_function(server_name, original_function_name, **clean_kwargs)
            
            return {"error": self.t("mcp_function_not_found", function_name=function_name)}
        
        except Exception as e:
            logger.error(f"Ошибка при выполнении функции {function_name}: {str(e)}")
            return {"error": str(e)}

    def get_commands(self) -> List[Dict]:
        """
        Возвращает список команд, поддерживаемых плагином.
        """
        return [
            {
                "command": "mcp_servers",
                "description": self.t("mcp_servers_command_description"),
                "handler": self.handle_mcp_servers_command,
                "handler_kwargs": {},
                "add_to_menu": True,
            }
        ]
