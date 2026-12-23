from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from .i18n import localized_text
from .plugins.plugin import Plugin
from .skill_script_routing import (
    _is_skills_agent_mode,
    _skill_script_routing_error,
    _system_message,
)
from .tool_result import direct_result_payload as _normalized_direct_result_payload
from .tool_router import ENABLE_DOMAIN_TOOL_NAME, append_enable_domain_tool

logger = logging.getLogger(__name__)

DELIVERY_TOOL_NAME = "agent_tools.deliver_to_user"
DELIVERY_PLUGIN_PREFIX = DELIVERY_TOOL_NAME.rsplit(".", 1)[0] + "."
MANAGE_PLAN_TOOL_NAME = DELIVERY_PLUGIN_PREFIX + "manage_plan_tasks"
ASK_USER_TOOL_NAME = DELIVERY_PLUGIN_PREFIX + "ask_telegram_user"

# Skill-инструменты бывшего плагина skills живут в agent_tools, но не относятся к агентскому
# workflow доставки; их вызов сам по себе не включает отложенную доставку.
SKILL_TOOL_NAMES = frozenset(
    DELIVERY_PLUGIN_PREFIX + name
    for name in (
        "list_skills", "get_skill", "get_skill_reference", "get_skill_resource",
        "create_skill", "activate_skill", "get_skill_status", "list_active_skills", "update_skill_progress",
        "run_skill_script", "run_skill_agent", "record_skill_reflection", "deactivate_skill",
    )
)

# Fallback set of dangerous tools used only when a plugin instance is unavailable
# (e.g. minimal test doubles without real Plugin subclasses). Real plugins declare
# their own ``dangerous_tools`` frozenset on the Plugin class.
DANGEROUS_TOOL_NAMES = frozenset({
    "terminal.terminal",
    "codeinterpreter.deep_analysis",
    "mcp_server.register_mcp_server",
    "agent_cron.create_cron_job",
    f"{DELIVERY_PLUGIN_PREFIX}create_skill",
    f"{DELIVERY_PLUGIN_PREFIX}run_skill_script",
    f"{DELIVERY_PLUGIN_PREFIX}run_skill_agent",
    DELIVERY_TOOL_NAME,
})

DELIVERY_REPAIR_MAX_ATTEMPTS = 2
DELIVERY_GRACE_ROUNDS = 2  # extra re-entry rounds beyond max_consecutive_calls while
                           # final_delivery_required=True and deliver_to_user has not
                           # yet succeeded
_TEXT_PREVIEW_LIMIT = 600

DELIVERY_REPAIR_PROMPT = (
    "The previous assistant text was not delivered to the user; treat it as internal progress. "
    "Continue solving the original user task from the current conversation state. Do not narrate "
    "a future action as the final response. Choose the next appropriate action: if the next step "
    "requires a tool, call that tool; if user input is needed, call agent_tools.ask_telegram_user; "
    "if the task is complete or blocked, call agent_tools.deliver_to_user with status, final text, "
    "artifacts if any, and a concise verification_summary or blocked_reason. If previous tool "
    "results created local files, use their paths as artifacts."
)
DELIVERY_REPAIR_ESCALATED_PROMPT = (
    "You repeated narrative text instead of calling a tool. Previously you wrote:\n"
    "«{narrative}»\n"
    "That text was treated as internal progress and never reached the user. "
    "Plain text is not a valid response. Choose exactly one path now:\n"
    "1) If you can perform what you described, call the appropriate tool right now. Do not narrate.\n"
    "2) If you cannot perform it, call agent_tools.deliver_to_user with status=\"blocked\" and put "
    "the concrete reason into blocked_reason (e.g. wrong path, missing data, tool unavailable, "
    "ambiguous request)."
)
DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT = (
    "You repeated a non-tool response again. Plain text is not a valid response. "
    "Choose exactly one path now: call the appropriate tool, or call agent_tools.deliver_to_user "
    "with status=\"blocked\" and put the concrete reason into blocked_reason."
)
REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION = (
    " In skills_agent mode, first update the active plan with "
    f"{MANAGE_PLAN_TOOL_NAME}(action=\"update\") or finish through "
    f"{DELIVERY_TOOL_NAME}(status=\"blocked\", blocked_reason=...)."
)


def _tool_spec_name(spec) -> str | None:
    if not isinstance(spec, dict):
        return None
    function_spec = spec.get("function")
    if isinstance(function_spec, dict):
        return function_spec.get("name")
    return spec.get("name")


def _to_canonical_tool_name(plugin_manager, name: str | None) -> str:
    if not name:
        return ""
    mapper = getattr(plugin_manager, "to_canonical_function_name", None)
    return mapper(name) if callable(mapper) else name


def _has_tool_specs(tools) -> bool:
    return bool(tools)


def _filter_tools_by_name(tools, suppressed_names: set[str], plugin_manager=None):
    if not suppressed_names:
        return tools

    def is_suppressed(name: str | None) -> bool:
        if not name:
            return False
        canonical = _to_canonical_tool_name(plugin_manager, name)
        return canonical in suppressed_names

    if isinstance(tools, list):
        return [
            spec for spec in tools
            if not is_suppressed(_tool_spec_name(spec))
        ]
    return tools


def _filter_tools_to_names(tools, allowed_names: set[str], plugin_manager=None):
    def is_allowed(name: str | None) -> bool:
        if not name:
            return False
        canonical = _to_canonical_tool_name(plugin_manager, name)
        return canonical in allowed_names

    if isinstance(tools, list):
        return [
            spec for spec in tools
            if is_allowed(_tool_spec_name(spec))
        ]
    return tools


def _tainted_plugin_ids(helper, tools_used) -> set[str]:
    """plugin_id из ``tools_used``, чьи плагины помечены returns_untrusted_content.

    ``tools_used`` копится по кругам одного и того же запроса и обновляется
    только ПОСЛЕ того как результаты текущего батча известны — то есть на
    момент подготовки батча N здесь лежат только инструменты из круга 1..N-1,
    никогда из текущего батча.
    Defensive: многие тестовые PluginManager-дублёры не реализуют get_plugin.
    """
    plugin_manager = getattr(helper, "plugin_manager", None)
    get_plugin = getattr(plugin_manager, "get_plugin", None)
    if not callable(get_plugin):
        return set()
    tainted: set[str] = set()
    for used_name in tools_used:
        plugin_id = str(used_name or "").split(".", 1)[0]
        if not plugin_id or plugin_id in tainted:
            continue
        try:
            plugin = get_plugin(plugin_id)
        except Exception:
            continue
        if plugin is not None and getattr(plugin, "returns_untrusted_content", False):
            tainted.add(plugin_id)
    return tainted


def is_dangerous_tool(helper, tool_name: str) -> bool:
    """Return True if ``tool_name`` is declared dangerous by its owning plugin.

    Falls back to ``DANGEROUS_TOOL_NAMES`` when the plugin is not registered
    (e.g. minimal test doubles) or does not expose a ``dangerous_tools`` set.
    """
    name = str(tool_name or "")
    if not name:
        return False
    prefix, sep, suffix = name.partition(".")
    short_name = suffix or name
    plugin_manager = getattr(helper, "plugin_manager", None)
    plugin = None
    get_plugin = getattr(plugin_manager, "get_plugin", None)
    if sep and prefix and callable(get_plugin):
        try:
            plugin = get_plugin(prefix)
        except Exception:
            plugin = None
    if plugin is None:
        get_plugin_by_fn = getattr(
            plugin_manager, "get_plugin_by_function_name", None
        )
        if callable(get_plugin_by_fn):
            try:
                plugin = get_plugin_by_fn(name)
            except Exception:
                plugin = None
    if plugin is None and callable(get_plugin):
        get_plugin_name_by_fn = getattr(
            plugin_manager, "get_plugin_name_by_function_name", None
        )
        if callable(get_plugin_name_by_fn):
            try:
                resolved_name = get_plugin_name_by_fn(name)
                if resolved_name:
                    plugin = get_plugin(resolved_name)
            except Exception:
                plugin = None
    if plugin is not None:
        declared = getattr(plugin, "dangerous_tools", None)
        if declared is not None:
            return short_name in declared or name in declared
    return name in DANGEROUS_TOOL_NAMES


def _overrides_batch_hooks(candidate) -> bool:
    start = getattr(candidate, "on_tool_batch_start", None)
    end = getattr(candidate, "on_tool_batch_end", None)
    steering = getattr(candidate, "on_steering_injected", None)
    start_func = getattr(start, "__func__", start)
    end_func = getattr(end, "__func__", end)
    steering_func = getattr(steering, "__func__", steering)
    base_steering = getattr(Plugin, "on_steering_injected", None)
    return (
        (callable(start) and start_func is not Plugin.on_tool_batch_start)
        or (callable(end) and end_func is not Plugin.on_tool_batch_end)
        or (callable(steering) and steering_func is not base_steering)
    )


def _iter_batch_hook_plugins(
    plugin_manager, *, user_id=None
) -> list[tuple[str, Any]]:
    if plugin_manager is None:
        return []
    plugins_map = getattr(plugin_manager, "plugins", None)
    if not isinstance(plugins_map, dict) or not plugins_map:
        return []
    disabled: set[str] = set()
    disabled_fn = getattr(plugin_manager, "disabled_plugins_for_user", None)
    if callable(disabled_fn):
        try:
            raw_disabled = disabled_fn(user_id)
            if raw_disabled:
                disabled = set(raw_disabled)
        except Exception:
            disabled = set()
    get_plugin = getattr(plugin_manager, "get_plugin", None)
    result: list[tuple[str, Any]] = []
    for name in sorted(plugins_map.keys()):
        if name in disabled:
            continue
        entry = plugins_map[name]
        if not _overrides_batch_hooks(entry):
            continue
        instance = None
        if isinstance(entry, type):
            if callable(get_plugin):
                try:
                    instance = get_plugin(name)
                except Exception:
                    continue
        else:
            instance = entry
        if instance is not None:
            result.append((name, instance))
    return result


class ToolLoopPolicy:
    """Loop-level policy rules decoupled from the transport/retry mechanics
    in ``bot/openai_tool_handler.py``.
    """

    delivery_tool_name: str = DELIVERY_TOOL_NAME
    delivery_plugin_prefix: str = DELIVERY_PLUGIN_PREFIX
    manage_plan_tool_name: str = MANAGE_PLAN_TOOL_NAME
    ask_user_tool_name: str = ASK_USER_TOOL_NAME
    delivery_grace_rounds: int = DELIVERY_GRACE_ROUNDS
    delivery_repair_max_attempts: int = DELIVERY_REPAIR_MAX_ATTEMPTS

    # --- Delivery contract ---

    def is_delivery_contract_required(
        self,
        helper,
        chat_id,
        final_delivery_required: bool,
        *,
        initial_plain_response: bool = False,
    ) -> bool:
        if _is_skills_agent_mode(helper, chat_id) and (
            final_delivery_required or initial_plain_response
        ):
            return True
        if not final_delivery_required:
            return False
        system_message = _system_message(helper, chat_id)
        if not isinstance(system_message, dict):
            return False
        mode_from_system = getattr(helper, "_mode_from_system_message", None)
        if not callable(mode_from_system):
            return False
        current_mode = mode_from_system(system_message)
        if not isinstance(current_mode, dict):
            return False
        prompt = str(current_mode.get("prompt_start") or "")
        return bool(
            current_mode.get("defer_direct_results")
            and self.delivery_tool_name in prompt
        )

    def can_deliver(self, helper, allowed_plugins) -> bool:
        is_allowed = getattr(helper.plugin_manager, "is_function_allowed", None)
        if not callable(is_allowed):
            return False
        return bool(is_allowed(self.delivery_tool_name, allowed_plugins))

    def delivery_contract_error(self, helper) -> dict:
        bot_language = (getattr(helper, "config", None) or {}).get("bot_language", "en")
        return {
            "direct_result": {
                "kind": "text",
                "format": "text",
                "value": localized_text("delivery_contract_error", bot_language),
                "internal_error": "delivery_contract_error",
            }
        }

    def build_delivery_repair_prompt(self, attempts: int, plain_text=None) -> str:
        plain_text_preview = str(plain_text or "").strip()[:_TEXT_PREVIEW_LIMIT]
        if attempts >= 1:
            return (
                DELIVERY_REPAIR_ESCALATED_PROMPT.format(narrative=plain_text_preview)
                if plain_text_preview
                else DELIVERY_REPAIR_ESCALATED_FALLBACK_PROMPT
            )
        return (
            f"{DELIVERY_REPAIR_PROMPT}\n\nUndelivered assistant text: {plain_text_preview}"
            if plain_text_preview
            else DELIVERY_REPAIR_PROMPT
        )

    def agent_delivery_workflow_active(
        self, tool_calls: list[dict], tools_used: tuple
    ) -> bool:
        names = [str(name or "") for name in tools_used]
        names.extend(
            str(call.get("name") or "") for call in tool_calls if isinstance(call, dict)
        )
        return any(
            name.startswith(self.delivery_plugin_prefix)
            and name != self.delivery_tool_name
            and name not in SKILL_TOOL_NAMES
            for name in names
        )

    def should_defer_direct_results(
        self,
        helper,
        *,
        mode_defers_direct_results: bool,
        tool_calls: list[dict],
        tools_used: tuple,
        allowed_plugins,
        tool_routing=None,
    ) -> bool:
        if mode_defers_direct_results:
            return True
        # Маршрутизатор счёл задачу многошаговой: картинка или схема может быть заготовкой
        # для презентации, поэтому не завершает ход, а возвращается модели
        if tool_routing is not None and tool_routing.routed:
            return self.can_deliver(helper, tool_routing.active_plugins)
        return (
            self.agent_delivery_workflow_active(tool_calls, tools_used)
            and self.can_deliver(helper, allowed_plugins)
        )

    def should_defer_tool_direct_result(
        self, response, defer_direct_results: bool, tool_name: str = ""
    ) -> bool:
        if not defer_direct_results:
            return False
        direct_result = _normalized_direct_result_payload(response)
        if direct_result and direct_result.get("kind") in {"final", "already_delivered"}:
            return False
        if tool_name in (self.ask_user_tool_name, self.delivery_tool_name):
            return False
        return True

    def should_require_final_delivery(
        self,
        helper,
        *,
        tool_result,
        defer_direct_results: bool,
        allowed_plugins,
    ) -> bool:
        return bool(
            tool_result.success
            and (defer_direct_results or tool_result.artifacts)
            and self.can_deliver(helper, allowed_plugins)
        )

    def order_execution_phases(self, prepared: list) -> list[list[tuple[int, Any]]]:
        return [
            [
                (idx, item)
                for idx, item in enumerate(prepared)
                if item[0] != self.delivery_tool_name
            ],
            [
                (idx, item)
                for idx, item in enumerate(prepared)
                if item[0] == self.delivery_tool_name
            ],
        ]

    def max_reentry_rounds(
        self, max_consecutive_calls: int, *, final_delivery_required: bool
    ) -> int:
        return max_consecutive_calls + (
            self.delivery_grace_rounds if final_delivery_required else 0
        )

    # --- Reentry tool filtering + forced planner + dynamic routing ---

    def reentry_tool_choice(
        self,
        tools,
        *,
        times: int,
        max_consecutive_calls: int,
        final_delivery_required: bool,
    ) -> str:
        if not _has_tool_specs(tools):
            return "none"
        limit = self.max_reentry_rounds(
            max_consecutive_calls,
            final_delivery_required=final_delivery_required,
        )
        return "auto" if times < limit else "none"

    def prepare_reentry_tools(
        self,
        helper,
        state,
        *,
        tools,
        max_consecutive_calls: int,
        force_planner_tool: bool = False,
    ) -> tuple[Any, Any]:
        suppressed_reentry_tools = set(state.suppressed_reentry_tools or ())
        tools = append_enable_domain_tool(tools, state.tool_routing)
        tools = _filter_tools_by_name(
            tools, suppressed_reentry_tools, helper.plugin_manager
        )
        if state.final_delivery_required and state.times >= max_consecutive_calls:
            tools = _filter_tools_to_names(
                tools, {self.delivery_tool_name}, helper.plugin_manager
            )
        tool_choice: Any = self.reentry_tool_choice(
            tools,
            times=state.times,
            max_consecutive_calls=max_consecutive_calls,
            final_delivery_required=state.final_delivery_required,
        )
        if (
            force_planner_tool
            and state.times < max_consecutive_calls
            and tool_choice != "none"
        ):
            planner_specs = _filter_tools_to_names(
                tools, {self.manage_plan_tool_name}, helper.plugin_manager
            )
            planner_name = (
                _tool_spec_name(planner_specs[0])
                if isinstance(planner_specs, list) and planner_specs
                else None
            )
            if planner_name:
                tools = planner_specs
                tool_choice = {"type": "function", "function": {"name": planner_name}}
            else:
                tools = []
                tool_choice = "none"

        if tool_choice == "none":
            tools = None
        return tools, tool_choice

    def handle_synthetic_tool_call(
        self,
        helper,
        state,
        *,
        tool_name: str,
        arguments: str,
        tool_call_id,
        canonical_arguments: str,
        log: logging.Logger | None = None,
    ) -> tuple[str, Any] | None:
        if tool_name != ENABLE_DOMAIN_TOOL_NAME:
            return None
        active_log = log or logger
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict):
                raise TypeError("tool arguments must be a JSON object")
            raw_domains = args.get("domains")
            if isinstance(raw_domains, str):
                raw_domains = [raw_domains]
            if not isinstance(raw_domains, list) or not raw_domains:
                raise TypeError("domains must be a non-empty list")
            if state.tool_routing is None:
                outcome = {
                    "enabled_domains": [],
                    "added_plugins": [],
                    "message": "Dynamic tool routing is not active for this turn.",
                }
            else:
                outcome = state.tool_routing.enable_domains(raw_domains)
                state.allowed_plugins = helper.plugin_manager.filter_allowed_plugins(
                    state.tool_routing.active_plugins
                )
            return (
                "synthetic",
                (tool_name, tool_call_id, json.dumps(outcome, ensure_ascii=False)),
            )
        except (json.JSONDecodeError, TypeError) as exc:
            active_log.warning(
                "Invalid arguments for %s chat_id=%s error=%s",
                ENABLE_DOMAIN_TOOL_NAME,
                state.chat_id,
                type(exc).__name__,
            )
            return (
                "error",
                (
                    tool_name,
                    canonical_arguments,
                    tool_call_id,
                    json.dumps(
                        {"error": f"Invalid arguments for {tool_name}"},
                        ensure_ascii=False,
                    ),
                ),
            )

    # --- Pre-execution taint & skill script routing ---

    def check_pre_execution(
        self,
        helper,
        state,
        *,
        tool_name: str,
        args: dict,
        log: logging.Logger | None = None,
    ) -> dict | None:
        active_log = log or logger
        if is_dangerous_tool(helper, tool_name):
            tainted = _tainted_plugin_ids(helper, state.tools_used)
            if tainted:
                active_log.warning(
                    "Dangerous tool %s called chat_id=%s user_id=%s after untrusted "
                    "content from plugins=%s",
                    tool_name,
                    state.chat_id,
                    state.user_id,
                    sorted(tainted),
                )
        routing_error = _skill_script_routing_error(
            helper,
            state.chat_id,
            tool_name,
            args,
            session_id=getattr(state.request_context, "session_id", None),
        )
        if routing_error:
            active_log.warning("Skill routing rejected tool=%s", tool_name)
            return routing_error
        return None

    # --- Planner preflight ---

    async def apply_plan_preflight(
        self,
        helper,
        prepared: list,
        errors: list,
        state,
        request_session_id,
    ) -> tuple[list, bool]:
        plan_preflight = getattr(helper, "plan_preflight_required", None)
        plan_required = bool(
            prepared
            and callable(plan_preflight)
            and await asyncio.to_thread(
                plan_preflight,
                state.chat_id,
                state.user_id,
                request_session_id,
                [{"name": call[0]} for call in prepared],
            )
        )
        if plan_required:
            planner_calls = []
            for call in prepared:
                tool_name, _, _, canonical_arguments, tool_call_id = call
                if tool_name == self.manage_plan_tool_name:
                    planner_calls.append(call)
                    continue
                errors.append((
                    tool_name,
                    canonical_arguments,
                    tool_call_id,
                    json.dumps({
                        "error": (
                            f"Call {self.manage_plan_tool_name} to create a plan "
                            "before executing tools."
                        )
                    }),
                ))
            prepared = planner_calls
        return prepared, plan_required

    # --- Generic plugin batch lifecycle hooks ---

    async def on_tool_batch_start(
        self,
        helper,
        state,
        *,
        log: logging.Logger | None = None,
    ) -> list[tuple[str, Any, Any]]:
        active_log = log or logger
        session_id = getattr(state.request_context, "session_id", None)
        contexts: list[tuple[str, Any, Any]] = []
        for plugin_name, plugin in _iter_batch_hook_plugins(
            getattr(helper, "plugin_manager", None),
            user_id=state.user_id,
        ):
            start_fn = getattr(plugin, "on_tool_batch_start", None)
            if callable(start_fn):
                try:
                    ctx = await start_fn(
                        chat_id=state.chat_id,
                        user_id=state.user_id,
                        session_id=session_id,
                    )
                except Exception as exc:
                    active_log.debug(
                        "Plugin %s on_tool_batch_start failed error=%s",
                        plugin_name,
                        type(exc).__name__,
                    )
                    continue
                contexts.append((plugin_name, plugin, ctx))
            elif callable(getattr(plugin, "on_tool_batch_end", None)):
                contexts.append((plugin_name, plugin, None))
        return contexts

    async def on_tool_batch_end(
        self,
        contexts: list[tuple[str, Any, Any]],
        tool_outcomes: list[tuple[str, bool]],
        *,
        log: logging.Logger | None = None,
    ) -> None:
        if not contexts:
            return
        active_log = log or logger
        for plugin_name, plugin, ctx in contexts:
            end_fn = getattr(plugin, "on_tool_batch_end", None)
            if not callable(end_fn):
                continue
            try:
                await end_fn(ctx, tool_outcomes)
            except Exception as exc:
                active_log.debug(
                    "Plugin %s on_tool_batch_end failed error=%s",
                    plugin_name,
                    type(exc).__name__,
                )

    async def on_steering_injected(
        self,
        helper,
        state,
        *,
        session_id: Any = None,
        steering_texts: list[str] | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        active_log = log or logger
        resolved_session_id = (
            session_id
            if session_id is not None
            else getattr(state.request_context, "session_id", None)
        )
        texts = list(steering_texts or ())
        for plugin_name, plugin in _iter_batch_hook_plugins(
            getattr(helper, "plugin_manager", None),
            user_id=state.user_id,
        ):
            hook_fn = getattr(plugin, "on_steering_injected", None)
            if not callable(hook_fn):
                continue
            try:
                await hook_fn(
                    chat_id=state.chat_id,
                    user_id=state.user_id,
                    session_id=resolved_session_id,
                    steering_texts=texts,
                )
            except Exception as exc:
                active_log.debug(
                    "Plugin %s on_steering_injected failed error=%s",
                    plugin_name,
                    type(exc).__name__,
                )

    # --- Repeated failure escalation ---

    def repeated_failure_escalation(self, helper, state) -> tuple[str, bool]:
        if _is_skills_agent_mode(helper, state.chat_id):
            return REPEATED_FAILURE_SKILLS_AGENT_INSTRUCTION, True
        return "", False


DEFAULT_TOOL_LOOP_POLICY = ToolLoopPolicy()
