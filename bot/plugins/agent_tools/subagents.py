from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, cast

from ...ai_events import AIToolCall
from ...artifact_paths import (
    _is_relative_to,
    artifact_workspace,
    is_deliverable,
    is_protected_path,
    session_files_workspace,
)
from ...request_context import RequestContext
from ...skill_script_routing import _skill_script_routing_error
from ...tool_loop_policies import _tainted_plugin_ids, is_dangerous_tool
from ...tool_result import direct_result_payload, tool_result_content
from ...utils import compute_session_scope_key, parse_model_choices
from .plans import _PlansMixin


FRAMEWORK_TOOL_ARGS = {"chat_id", "user_id", "message_id", "request_context"}


def _strip_framework_tool_args(args: Dict[str, Any]) -> None:
    for key in FRAMEWORK_TOOL_ARGS:
        args.pop(key, None)


MAX_SUBAGENTS = 5
SIDE_TASK_HISTORY_MESSAGES = 12
MAX_BACKGROUND_SUBAGENTS = 10
MIN_SUBAGENT_TOOL_ROUNDS = 10
MAX_SUBAGENT_TOOL_ROUNDS = 50
MIN_SUBAGENT_TIMEOUT_SECONDS = 30
MAX_SUBAGENT_TIMEOUT_SECONDS = 1800


def _model_choices_for_helper(helper) -> list[str]:
    get_model_choices = getattr(helper, "get_model_choices", None)
    if callable(get_model_choices):
        return get_model_choices()

    config = getattr(helper, "config", {}) or {}
    return parse_model_choices(config.get("model_choices"), config.get("model") or "")


def _int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logging.warning("Invalid %s=%r; using %s", name, raw, default)
        return default
    return max(minimum, min(value, maximum))


def _pkg_const(name: str, default: Any) -> Any:
    for pkg in (
        sys.modules.get(__package__ or ""),
        getattr(sys.modules.get("bot.plugins"), "agent_tools", None),
    ):
        if pkg is not None and hasattr(pkg, name):
            val = getattr(pkg, name)
            if val != default:
                return val
    return default


SUBAGENT_DEFAULT_TOOL_ROUNDS = _int_env(
    "SUBAGENT_DEFAULT_TOOL_ROUNDS",
    20,
    minimum=MIN_SUBAGENT_TOOL_ROUNDS,
    maximum=MAX_SUBAGENT_TOOL_ROUNDS,
)
SUBAGENT_TIMEOUT_SECONDS = _int_env(
    "SUBAGENT_TIMEOUT_SECONDS",
    400,
    minimum=MIN_SUBAGENT_TIMEOUT_SECONDS,
    maximum=MAX_SUBAGENT_TIMEOUT_SECONDS,
)
SUBAGENT_MAX_TOOL_RESULT_CHARS = _int_env(
    "SUBAGENT_MAX_TOOL_RESULT_CHARS",
    24000,
    minimum=1000,
    maximum=200000,
)
SUBAGENT_MAX_RESULT_CHARS = _int_env(
    "SUBAGENT_MAX_RESULT_CHARS",
    16000,
    minimum=1000,
    maximum=100000,
)
SUBAGENT_MAX_CONTEXT_TOKENS = _int_env(
    "SUBAGENT_MAX_CONTEXT_TOKENS",
    128000,
    minimum=8000,
    maximum=1000000,
)
_SUBAGENT_TRUNCATION_SUFFIX = "... [truncated]"
_SUBAGENT_TRIMMED_TOOL_PLACEHOLDER = "[earlier tool output trimmed to fit subagent context budget]"
_SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT = 600
_SUBAGENT_DIRECT_RESULT_METADATA_KEYS = (
    "kind",
    "format",
    "file_path",
    "path",
    "output_path",
    "artifact_path",
    "url",
    "mime_type",
    "caption",
    "add_value",
    "file_size",
    "status",
)
DEFAULT_SUBAGENT_TEMPERATURE = 0.2
SUBAGENT_CONSECUTIVE_REPEAT_LIMIT = 3
SUBAGENT_TOTAL_REPEAT_LIMIT = 5
INTERNAL_PUBLISH_TOOL = "agent_tools.internal_publish"
INTERNAL_PUBLISH_MODEL_TOOL = "agent_tools_internal_publish"
ASK_PARENT_TOOL = "agent_tools.ask_parent"
ASK_PARENT_MODEL_TOOL = "agent_tools_ask_parent"
SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS = _int_env(
    "SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS",
    120,
    minimum=10,
    maximum=600,
)
SUBAGENT_MAX_PARENT_QUESTIONS = 5
_ASK_PARENT_TIMEOUT_MARGIN_SECONDS = 2.0
SUBAGENT_BLOCKED_FUNCTIONS = {
    "agent_tools.manage_plan_tasks",
    "agent_tools.update_working_checkpoint",
    "agent_tools.ask_telegram_user",
    "agent_tools.cancel_pending_question",
    "agent_tools.deliver_to_user",
    "agent_tools.run_subagents",
    "agent_tools.manage_subagents",
    "agent_tools.manage_goal_runs",
    "agent_tools.find_installable_skills",
    "agent_tools.install_skill",
    "agent_tools.create_skill",
    "agent_tools.run_skill_agent",
    "agent_tools.update_skill_progress",
    "agent_tools.deactivate_skill",
    "reminders.set_reminder",
    "reminders.delete_reminder",
    "agent_cron.create_cron_job",
    "mcp_server.register_mcp_server",
    "mcp_server.remove_mcp_server",
}
_SUBAGENT_PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "subagent_system.md"
_SUBAGENT_SYSTEM_PROMPT_CACHE: str | None = None
_MAP_REDUCE_STRATEGIES = {"synthesize", "compare", "rank", "deduplicate"}
_SUBAGENT_MAX_OBSERVED_PATHS = 64
_SUBAGENT_MAX_SCANNED_ENTRIES = 2000
_SUBAGENT_SKIP_SCAN_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv"})
_OBSERVED_PATH_KEYS = ("workdir", "file_path", "output_path", "artifact_path", "path")
_DIRECT_RESULT_FILE_KINDS = frozenset({"file", "image", "photo", "document", "audio", "video", "voice"})


def _truncate_subagent_text(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_SUBAGENT_TRUNCATION_SUFFIX):
        return _SUBAGENT_TRUNCATION_SUFFIX[:limit]
    head_limit = limit - len(_SUBAGENT_TRUNCATION_SUFFIX)
    return text[:head_limit].rstrip() + _SUBAGENT_TRUNCATION_SUFFIX


def _compact_subagent_direct_result(direct_result: Dict[str, Any]) -> str:
    compact: Dict[str, Any] = {}
    for key in _SUBAGENT_DIRECT_RESULT_METADATA_KEYS:
        val = direct_result.get(key)
        if val is None:
            continue
        if isinstance(val, str):
            compact[key] = _truncate_subagent_text(val, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT)
        elif isinstance(val, (int, float, bool)):
            compact[key] = val
        else:
            compact[key] = _truncate_subagent_text(str(val), _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT)

    if "value" in direct_result and direct_result["value"] is not None:
        raw_value = direct_result["value"]
        if isinstance(raw_value, str):
            if len(raw_value) <= _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT:
                compact["value"] = raw_value
            else:
                compact["value_chars"] = len(raw_value)
                compact["value_preview"] = _truncate_subagent_text(
                    raw_value, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
                )
        elif isinstance(raw_value, (int, float, bool)):
            compact["value"] = raw_value
        else:
            serialized = tool_result_content(raw_value)
            compact["value_chars"] = len(serialized)
            compact["value_preview"] = _truncate_subagent_text(
                serialized, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
            )

    if "text" in direct_result and direct_result["text"] is not None:
        raw_text = direct_result["text"] if isinstance(direct_result["text"], str) else str(direct_result["text"])
        compact["text_chars"] = len(raw_text)
        if len(raw_text) <= _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT:
            compact["text"] = raw_text
        else:
            compact["text_preview"] = _truncate_subagent_text(
                raw_text, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
            )

    artifacts = direct_result.get("artifacts")
    if isinstance(artifacts, list):
        compact["artifacts_count"] = len(artifacts)
        compact_artifacts: List[Dict[str, Any]] = []
        for entry in artifacts[:20]:
            if not isinstance(entry, dict):
                continue
            item_summary: Dict[str, Any] = {}
            for key in _SUBAGENT_DIRECT_RESULT_METADATA_KEYS:
                val = entry.get(key)
                if val is None:
                    continue
                if isinstance(val, str):
                    item_summary[key] = _truncate_subagent_text(
                        val, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
                    )
                elif isinstance(val, (int, float, bool)):
                    item_summary[key] = val
                else:
                    item_summary[key] = _truncate_subagent_text(
                        str(val), _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
                    )
            entry_val = entry.get("value")
            if isinstance(entry_val, str) and entry_val:
                if len(entry_val) <= _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT:
                    item_summary["value"] = entry_val
                else:
                    item_summary["value_chars"] = len(entry_val)
                    item_summary["value_preview"] = _truncate_subagent_text(
                        entry_val, _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT
                    )
            if item_summary:
                compact_artifacts.append(item_summary)
        if compact_artifacts:
            compact["artifacts"] = compact_artifacts

    return json.dumps({"direct_result": compact}, ensure_ascii=False, default=str)


def _load_subagent_system_prompt() -> str:
    global _SUBAGENT_SYSTEM_PROMPT_CACHE
    if _SUBAGENT_SYSTEM_PROMPT_CACHE is None:
        try:
            _SUBAGENT_SYSTEM_PROMPT_CACHE = _SUBAGENT_PROMPT_PATH.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logging.error("Subagent system prompt missing at %s: %s", _SUBAGENT_PROMPT_PATH, exc)
            _SUBAGENT_SYSTEM_PROMPT_CACHE = (
                "You are a bounded subagent. Use available tools to complete the assigned task and "
                "return concise findings. Do not address the user directly."
            )
    return _SUBAGENT_SYSTEM_PROMPT_CACHE



class _SubagentsMixin:
    """Bounded parallel subagent execution, context budgeting, and tool loop."""

    async def _run_subagents(self, helper, *, request_context=None, **kwargs) -> Dict:
        subagents = kwargs.get("subagents") or []
        if not isinstance(subagents, list) or not subagents:
            return {"success": False, "error": "subagents must be a non-empty list"}
        if len(subagents) > MAX_SUBAGENTS:
            return {"success": False, "error": f"At most {MAX_SUBAGENTS} subagents can run at once"}

        shared_context = str(kwargs.get("shared_context") or "").strip()
        map_reduce_contract, contract_error = self._normalize_map_reduce_contract(kwargs.get("map_reduce"))
        if contract_error:
            return {"success": False, "error": contract_error}
        inherited_skill_context = self._active_skill_context_for_subagents(helper, kwargs)
        if inherited_skill_context:
            shared_context = "\n\n".join(
                part for part in (shared_context, inherited_skill_context) if part
            )
        parent_max_rounds = self._normalize_max_rounds(kwargs.get("max_rounds"))
        parent_timeout_seconds = self._normalize_timeout_seconds(kwargs.get("timeout_seconds"))
        parent_allowed_plugins = await self._resolve_parent_allowed_plugins(helper, request_context, kwargs)
        plan_constraints_block = await self._active_plan_constraints_for_subagents(request_context, kwargs)
        is_background = self._bool_arg(kwargs.get("background"), default=False)
        loop = None
        if is_background:
            active_bg = sum(1 for t in self._background_subagent_tasks if not t.done())
            if active_bg + len(subagents) > MAX_BACKGROUND_SUBAGENTS:
                return {
                    "success": False,
                    "error": (
                        f"At most {MAX_BACKGROUND_SUBAGENTS} concurrent background subagents are allowed "
                        f"({active_bg} active, {len(subagents)} requested)"
                    ),
                }
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return {"success": False, "error": "No running event loop for background subagents"}

        registry = getattr(self, "_subagent_registry", None)
        scope = self._resolve_subagent_scope(request_context, kwargs)
        reg_chat_id = (
            getattr(request_context, "plugin_chat_id", None)
            if request_context is not None
            else None
        )
        if reg_chat_id is None and request_context is not None:
            reg_chat_id = getattr(request_context, "chat_id", None)
        if reg_chat_id is None:
            reg_chat_id = kwargs.get("chat_id")
        reg_user_id = (
            getattr(request_context, "user_id", None)
            if request_context is not None
            else None
        )
        if reg_user_id is None:
            reg_user_id = kwargs.get("user_id")
        reg_session_id = (
            getattr(request_context, "session_id", None)
            if request_context is not None
            else kwargs.get("session_id")
        )

        runs: List[Any] = []
        tasks = []
        for item in subagents:
            item_dict = item if isinstance(item, dict) else {}
            run = None
            if registry is not None:
                subagent_id = str(item_dict.get("id") or "subagent").strip() or "subagent"
                role = str(item_dict.get("role") or "").strip()
                task_text = str(item_dict.get("task") or "").strip()
                item_max_rounds = self._normalize_max_rounds(item_dict.get("max_rounds"), parent_max_rounds)
                run = registry.create_run(
                    scope=scope,
                    chat_id=reg_chat_id,
                    user_id=reg_user_id,
                    session_id=reg_session_id,
                    subagent_id=subagent_id,
                    role=role,
                    task=task_text,
                    background=is_background,
                    max_rounds=item_max_rounds,
                )
            runs.append(run)
            tasks.append(
                self._run_one_subagent(
                    helper, item_dict, shared_context, kwargs, parent_max_rounds,
                    parent_timeout_seconds=parent_timeout_seconds,
                    request_context=request_context,
                    parent_allowed_plugins=parent_allowed_plugins,
                    map_reduce_contract=map_reduce_contract,
                    plan_constraints_block=plan_constraints_block,
                    run_id=run.run_id if run is not None else None,
                    allow_ask_parent=bool(is_background and run is not None),
                )
            )
        if is_background:
            assert loop is not None
            scheduled = []
            runs_meta: List[Dict[str, Any]] = []
            for item, run, task_coro in zip(subagents, runs, tasks, strict=True):
                item_dict = item if isinstance(item, dict) else {}
                task = loop.create_task(task_coro)
                if registry is not None and run is not None:
                    registry.attach_task(run.run_id, task)
                    runs_meta.append({
                        "run_id": run.run_id,
                        "id": run.subagent_id,
                        "role": run.role,
                        "status": run.status,
                    })
                self._background_subagent_tasks.add(task)
                task.add_done_callback(self._background_subagent_done)
                scheduled.append(str(item_dict.get("id") or "subagent").strip() or "subagent")
            return {
                "success": True,
                "background": True,
                "scheduled": len(scheduled),
                "subagents": scheduled,
                **({"runs": runs_meta} if runs_meta else {}),
                **(
                    {"map_reduce": self._map_reduce_summary(map_reduce_contract, [])}
                    if map_reduce_contract else {}
                ),
            }
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except BaseException:
            if registry is not None:
                for run in runs:
                    if run is not None and run.is_active:
                        registry.mark_finished(
                            run.run_id,
                            status="cancelled",
                            error="Subagent cancelled",
                        )
            raise
        normalized_results: List[Dict[str, Any]] = []
        for item, run, result in zip(subagents, runs, results, strict=True):
            item_dict = item if isinstance(item, dict) else {}
            subagent_id = str(item_dict.get("id") or "subagent").strip()
            role = str(item_dict.get("role") or "").strip()
            if isinstance(result, asyncio.CancelledError):
                if registry is not None:
                    for active_run in runs:
                        if active_run is not None and active_run.is_active:
                            registry.mark_finished(
                                active_run.run_id,
                                status="cancelled",
                                error="Subagent cancelled",
                            )
                raise result
            if isinstance(result, Exception):
                if registry is not None and run is not None:
                    registry.mark_finished(run.run_id, status="error", error=str(result))
                err_entry: Dict[str, Any] = {
                    "id": subagent_id,
                    "role": role,
                    "status": "error",
                    "error": str(result),
                }
                if run is not None:
                    err_entry["run_id"] = run.run_id
                normalized_results.append(err_entry)
            else:
                normalized_results.append(cast(Dict[str, Any], result))

        response = {
            "success": True,
            "subagents": normalized_results,
        }
        if map_reduce_contract:
            response["map_reduce"] = self._map_reduce_summary(map_reduce_contract, normalized_results)
        return response

    async def contribute_prompt_fragment(self, slot: str, payload: Any) -> Any | None:
        if slot != "side_task":
            super_fn = getattr(super(), "contribute_prompt_fragment", None)
            if super_fn is not None:
                return await super_fn(slot, payload)
            return None
        return await self._side_task_runner(payload)

    async def _side_task_runner(self, payload: Any):
        """Исполнитель отдельной задачи: один сабагент на копии недавней истории чата.

        Сабагент не пишет историю сессии и не берёт блокировку чата, поэтому идёт
        параллельно с основной задачей. None — плагин не разрешён в текущем режиме.
        """
        helper = getattr(self, "openai", None)
        task = str(getattr(payload, "task", "") or "").strip()
        chat_id = getattr(payload, "chat_id", None)
        if helper is None or not task or chat_id is None:
            return None
        user_id = getattr(payload, "user_id", None)
        session_id = getattr(payload, "session_id", None)
        message_id = getattr(payload, "message_id", None)
        request_context = RequestContext(
            chat_id=int(chat_id),
            user_id=int(user_id if user_id is not None else chat_id),
            message_id=message_id,
            session_id=session_id,
            request_id=f"side_task_{chat_id}_{message_id}",
            background=True,
        )
        kwargs = {"chat_id": chat_id, "user_id": user_id, "session_id": session_id}
        parent_allowed_plugins = await self._resolve_parent_allowed_plugins(helper, request_context, kwargs)
        if "All" not in parent_allowed_plugins and self.get_plugin_id() not in parent_allowed_plugins:
            return None
        context = self._side_task_history_excerpt(helper, chat_id)

        async def _run() -> str:
            result = await self._run_one_subagent(
                helper,
                {
                    "id": "side_task",
                    "role": "Side task worker",
                    "task": task,
                    "context": context,
                    "expected_output": (
                        "A concise final answer for the user in the language of the task. "
                        f"Publish every file the user should receive via {INTERNAL_PUBLISH_MODEL_TOOL} "
                        "with kind=file and its absolute path; published files are sent to the user."
                    ),
                },
                "",
                kwargs,
                self._normalize_max_rounds(None),
                parent_timeout_seconds=self._normalize_timeout_seconds(None),
                request_context=request_context,
                parent_allowed_plugins=parent_allowed_plugins,
            )
            if result.get("status") != "completed":
                logging.warning(
                    "Side task subagent failed chat_id=%s status=%s error=%s",
                    chat_id,
                    result.get("status"),
                    result.get("error"),
                )
                return ""
            text = str(result.get("result") or "").strip()
            artifacts = [
                {
                    "kind": "file",
                    "format": "path",
                    "value": str(item["value"]).strip(),
                    **({"caption": str(item["caption"])} if item.get("caption") else {}),
                }
                for item in result.get("published") or []
                if isinstance(item, dict) and item.get("kind") == "file" and str(item.get("value") or "").strip()
            ]
            if not artifacts:
                return text
            # Файлы отдаём как direct_result: бот отправит их и зарегистрирует в сессии как F#.
            return {"direct_result": {"kind": "final", "text": text, "artifacts": artifacts}}

        return _run

    @staticmethod
    def _side_task_history_excerpt(helper, chat_id) -> str:
        """Последние реплики чата текстом: сабагенту нужен контекст, к которому относится задача."""
        snapshot_fn = getattr(helper, "history_snapshot", None)
        history = snapshot_fn(chat_id) if callable(snapshot_fn) else None
        lines: List[str] = []
        for message in reversed(history or []):
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            lines.append(f"{message['role']}: {_truncate_subagent_text(content.strip(), 1500)}")
            if len(lines) >= SIDE_TASK_HISTORY_MESSAGES:
                break
        if not lines:
            return ""
        excerpt = "\n\n".join(reversed(lines))
        return "Recent conversation (the main task keeps running separately):\n" + excerpt

    @staticmethod
    def _normalize_map_reduce_contract(value: Any) -> tuple[Dict[str, Any] | None, str | None]:
        if value is None:
            return None, None
        if not isinstance(value, dict):
            return None, "map_reduce must be an object"
        if value.get("enabled") is False:
            return None, None
        reduce_goal = str(value.get("reduce_goal") or "").strip()
        if not reduce_goal:
            return None, "map_reduce.reduce_goal is required when map_reduce is provided"
        merge_strategy = str(value.get("merge_strategy") or "synthesize").strip() or "synthesize"
        if merge_strategy not in _MAP_REDUCE_STRATEGIES:
            return None, f"map_reduce.merge_strategy must be one of: {', '.join(sorted(_MAP_REDUCE_STRATEGIES))}"
        worker_contract_raw = value.get("worker_output_contract")
        worker_contract: Dict[str, Any] = {}
        if isinstance(worker_contract_raw, dict):
            summary = str(worker_contract_raw.get("summary") or "").strip()
            if summary:
                worker_contract["summary"] = summary
            sections = _PlansMixin._normalize_string_list(
                worker_contract_raw.get("required_sections")
            )
            if sections:
                worker_contract["required_sections"] = sections
            for key in ("evidence_required", "risk_required"):
                if key in worker_contract_raw:
                    worker_contract[key] = _SubagentsMixin._bool_arg(worker_contract_raw.get(key))
        return {
            "enabled": True,
            "reduce_goal": reduce_goal,
            "merge_strategy": merge_strategy,
            "worker_output_contract": worker_contract,
        }, None

    @staticmethod
    def _map_reduce_summary(
        contract: Dict[str, Any],
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        completed = sum(1 for item in results if item.get("status") == "completed")
        errored = sum(1 for item in results if item.get("status") == "error")
        timed_out = sum(1 for item in results if item.get("status") == "timeout")
        return {
            "enabled": True,
            "reduce_goal": contract.get("reduce_goal"),
            "merge_strategy": contract.get("merge_strategy", "synthesize"),
            "worker_count": len(results),
            "completed": completed,
            "errored": errored,
            "timed_out": timed_out,
        }

    @staticmethod
    def _resolve_subagent_scope(request_context, kwargs: Dict[str, Any]) -> str:
        chat_id = (
            getattr(request_context, "plugin_chat_id", None)
            if request_context is not None
            else None
        )
        if chat_id is None and request_context is not None:
            chat_id = getattr(request_context, "chat_id", None)
        if chat_id is None:
            chat_id = kwargs.get("chat_id")

        user_id = (
            getattr(request_context, "user_id", None)
            if request_context is not None
            else None
        )
        if user_id is None:
            user_id = kwargs.get("user_id")

        if request_context is not None:
            session_id = getattr(request_context, "session_id", None)
        else:
            session_id = kwargs.get("session_id")

        return compute_session_scope_key(chat_id, user_id, session_id)

    @staticmethod
    def _format_plan_constraints_for_subagent(contract: Dict[str, Any] | None) -> str:
        if not isinstance(contract, dict):
            return ""
        goal = " ".join(
            line.strip()
            for line in str(contract.get("goal") or "").splitlines()
            if line.strip()
        )
        raw_constraints = _PlansMixin._normalize_string_list(contract.get("constraints"))
        constraints = [
            " ".join(line.strip() for line in item.splitlines() if line.strip())
            for item in raw_constraints
        ]
        constraints = [item for item in constraints if item]
        if not goal and not constraints:
            return ""
        lines = ["Active plan constraints (must follow):"]
        if goal:
            lines.append(f"- Plan goal: {goal}")
        for constraint in constraints:
            lines.append(f"- {constraint}")
        return _truncate_subagent_text("\n".join(lines), 2000)

    async def _active_plan_constraints_for_subagents(
        self,
        request_context,
        kwargs: Dict[str, Any],
    ) -> str:
        if getattr(self, "db", None) is None:
            return ""
        scope = self._resolve_subagent_scope(request_context, kwargs)
        try:
            contract = await asyncio.to_thread(self._get_active_plan_contract, scope)
        except Exception:
            logging.debug("Failed to load active plan constraints for subagents", exc_info=True)
            return ""
        return self._format_plan_constraints_for_subagent(contract)

    def _active_skill_context_for_subagents(self, helper, kwargs: Dict[str, Any]) -> str:
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        with self._state_lock:
            scope_state = dict((self.active_skills or {}).get(scope) or {})
        if not scope_state:
            return ""

        disabled_skills: set[str] = set()
        try:
            disabled_skills = set(self._disabled_skills_for_user(helper, kwargs.get("user_id")) or set())
        except Exception:
            logging.debug("Failed to resolve disabled skills for subagent context", exc_info=True)

        available_skills = self.available_skills or {}
        lines = [
            "Active skills inherited from the parent agent:",
            (
                "If a subtask belongs to one of these skills, use that skill first. "
                "Call agent_tools.get_skill / agent_tools.get_skill_status for full instructions before scripts or execution."
            ),
        ]
        for skill_id, state in sorted(scope_state.items()):
            if skill_id in disabled_skills:
                continue
            info = available_skills.get(skill_id, {})
            name = info.get("name") or skill_id
            description = str(info.get("description") or "").strip().replace("\n", " ")
            if len(description) > 240:
                description = description[:240].rstrip() + "..."
            line = f"- {skill_id} ({name})"
            if description:
                line += f": {description}"
            current_step = state.get("current_step")
            if current_step is not None:
                line += f"; current_step={current_step}"
            context = state.get("context")
            if context:
                try:
                    context_text = json.dumps(context, ensure_ascii=False, sort_keys=True)
                except TypeError:
                    context_text = str(context)
                if len(context_text) > 500:
                    context_text = context_text[:500].rstrip() + "..."
                line += f"; active_context={context_text}"
            lines.append(line)
        return "\n".join(lines) if len(lines) > 2 else ""

    def _background_subagent_done(self, task: asyncio.Task) -> None:
        self._background_subagent_tasks.discard(task)
        try:
            result = task.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logging.error("Background subagent failed error=%s", type(exc).__name__)
            return
        logging.info(
            "Background subagent finished id=%s status=%s",
            result.get("id"),
            result.get("status"),
        )

    @staticmethod
    async def _resolve_parent_allowed_plugins(helper, request_context, kwargs: Dict[str, Any]) -> List[str]:
        resolver = getattr(helper, "resolve_allowed_plugins", None)
        if not callable(resolver):
            return []
        chat_id = (
            getattr(request_context, "chat_id", None) if request_context is not None else None
        ) or kwargs.get("chat_id")
        session_id = getattr(request_context, "session_id", None) if request_context is not None else None
        user_id = (
            getattr(request_context, "user_id", None) if request_context is not None else None
        )
        if user_id is None:
            user_id = kwargs.get("user_id")
        try:
            allowed = await resolver(chat_id, session_id, user_id) if chat_id is not None else []
        except Exception as exc:
            logging.warning("Failed to resolve parent allowed_plugins for subagents error=%s", type(exc).__name__)
            return []
        return list(allowed) if allowed is not None else []

    @staticmethod
    def _narrow_subagent_allowed_plugins(
        parent_allowed_plugins: List[str] | None,
        requested: Any,
    ) -> List[str]:
        parent = list(parent_allowed_plugins) if parent_allowed_plugins is not None else []
        if requested is None:
            return parent
        if not isinstance(requested, list):
            return []
        if not parent or parent == ["None"]:
            return []
        normalized: List[str] = []
        seen: set[str] = set()
        for entry in requested:
            if not isinstance(entry, str):
                continue
            name = entry.strip()
            if not name or name in seen:
                continue
            seen.add(name)
            normalized.append(name)
        if not normalized or normalized == ["None"]:
            return []
        if parent == ["All"]:
            if normalized == ["All"]:
                return ["All"]
            return [p for p in normalized if p not in {"All", "None"}]
        parent_set = set(parent)
        return [p for p in normalized if p in parent_set]

    @staticmethod
    async def _resolve_current_model(helper, user_id):
        async_resolver = getattr(helper, "get_current_model_async", None)
        if callable(async_resolver):
            return await async_resolver(user_id)
        resolver = getattr(helper, "get_current_model", None)
        return resolver(user_id) if callable(resolver) else None

    async def _run_one_subagent(
        self,
        helper,
        item: Dict[str, Any],
        shared_context: str,
        kwargs: Dict[str, Any],
        parent_max_rounds: int,
        *,
        parent_timeout_seconds: float | int | None = None,
        request_context=None,
        parent_allowed_plugins: List[str] | None = None,
        map_reduce_contract: Dict[str, Any] | None = None,
        plan_constraints_block: str | None = None,
        run_id: str | None = None,
        allow_ask_parent: bool = False,
    ) -> Dict:
        registry = getattr(self, "_subagent_registry", None) if run_id is not None else None
        item_dict = item if isinstance(item, dict) else {}
        subagent_id = str(item_dict.get("id") or "").strip()
        role = str(item_dict.get("role") or "").strip()
        task = str(item_dict.get("task") or "").strip()
        context = str(item_dict.get("context") or "").strip()
        map_key = str(item_dict.get("map_key") or subagent_id or "subagent").strip()
        expected_output = str(item_dict.get("expected_output") or "").strip()
        if not subagent_id or not role or not task:
            err_msg = "Subagent requires id, role, and task"
            if registry is not None and run_id is not None:
                registry.mark_finished(run_id, status="error", error=err_msg)
            err_result: Dict[str, Any] = {
                "id": subagent_id or "subagent",
                "role": role,
                "status": "error",
                "error": err_msg,
            }
            if run_id is not None:
                err_result["run_id"] = run_id
            return err_result

        started = time.monotonic()
        started_wall = time.time()
        observed_paths: set[str] = set()
        published: List[Dict[str, Any]] = []
        status = "error"
        stats: Dict[str, Any] = {"rounds_used": 0}
        duration_ms: int | None = None
        finished_marked = False
        model_to_use: Any = None
        scope = self._resolve_subagent_scope(request_context, kwargs)
        session_id = (
            getattr(request_context, "session_id", None)
            if request_context is not None
            else kwargs.get("session_id")
        )
        timeout_seconds = self._normalize_timeout_seconds(
            item_dict.get("timeout_seconds"), parent_timeout_seconds
        )
        try:
            user_id = kwargs.get("user_id")
            override_model = str(item_dict.get("model") or "").strip() or None
            model_choices = _model_choices_for_helper(helper)
            if override_model and override_model not in model_choices:
                logging.warning(
                    "Subagent %s requested unsupported model %r; falling back to parent model",
                    subagent_id,
                    override_model,
                )
                override_model = None
            if override_model:
                model_to_use = override_model
            else:
                model_to_use = await self._resolve_current_model(helper, user_id)
                model_to_use = model_to_use or (model_choices[0] if model_choices else None) or getattr(helper, "model", None)

            max_rounds = self._normalize_max_rounds(item_dict.get("max_rounds"), parent_max_rounds)
            temperature = self._normalize_temperature(item_dict.get("temperature"))

            chat_id_log = kwargs.get("chat_id")
            user_id_log = kwargs.get("user_id")
            logging.info(
                "Subagent start id=%s role=%s model=%s max_rounds=%s timeout_seconds=%s temperature=%s chat_id=%s user_id=%s",
                subagent_id,
                role,
                model_to_use,
                max_rounds,
                timeout_seconds,
                temperature,
                chat_id_log,
                user_id_log,
            )
            if registry is not None and run_id is not None:
                registry.update_progress(
                    run_id,
                    model=str(model_to_use) if model_to_use is not None else None,
                    current_action="starting",
                )

            if plan_constraints_block is None:
                plan_constraints_block = await self._active_plan_constraints_for_subagents(
                    request_context, kwargs
                )

            task_prompt = (
                f"Subagent id: {subagent_id}\n"
                f"Role: {role}\n"
                f"Task: {task}\n\n"
                f"Shared context:\n{shared_context or '(none)'}\n\n"
                f"Subagent-specific context:\n{context or '(none)'}"
            )
            if plan_constraints_block:
                task_prompt += f"\n\n{plan_constraints_block}"
            if map_reduce_contract:
                worker_contract = map_reduce_contract.get("worker_output_contract") or {}
                contract_lines = [
                    "",
                    "Map-reduce contract:",
                    "- You are a map worker, not the reducer.",
                    f"- Map key: {map_key}",
                    f"- Reduce goal: {map_reduce_contract.get('reduce_goal')}",
                    f"- Merge strategy: {map_reduce_contract.get('merge_strategy', 'synthesize')}",
                    "- Return findings for the parent reducer. Do not synthesize other workers.",
                ]
                if expected_output:
                    contract_lines.append(f"- Worker-specific expected output: {expected_output}")
                if worker_contract:
                    contract_lines.append(
                        "- Worker output contract: "
                        + json.dumps(worker_contract, ensure_ascii=False, sort_keys=True)
                    )
                task_prompt += "\n".join(contract_lines)
            elif expected_output:
                task_prompt += f"\n\nExpected output:\n{expected_output}"

            messages = [
                {
                    "role": "system",
                    "content": _load_subagent_system_prompt(),
                },
                {
                    "role": "user",
                    "content": task_prompt,
                },
            ]
            effective_allowed_plugins = self._narrow_subagent_allowed_plugins(
                parent_allowed_plugins,
                item_dict.get("allowed_plugins"),
            )
            result_text = await asyncio.wait_for(
                self._run_subagent_completion_loop(
                    helper, model_to_use, messages, kwargs, max_rounds, temperature,
                    published=published,
                    request_context=request_context,
                    parent_allowed_plugins=effective_allowed_plugins,
                    stats=stats,
                    observed_paths=observed_paths,
                    timeout_seconds=timeout_seconds,
                    run_id=run_id,
                    allow_ask_parent=allow_ask_parent,
                ),
                timeout=timeout_seconds,
            )
            partial_artifacts = await asyncio.to_thread(
                self._collect_subagent_partial_artifacts,
                started_wall,
                set(observed_paths),
                scope=scope,
                session_id=session_id,
            )
            if not result_text.strip() and not published:
                if partial_artifacts:
                    result_text = (
                        "Subagent finished without a textual answer, but created/updated partial artifacts:\n"
                        + "\n".join(f"- {p}" for p in partial_artifacts)
                    )
                else:
                    raise RuntimeError("Subagent returned no result or published artifacts")
            elif stats.get("hit_tool_limit") and partial_artifacts:
                result_text = (
                    result_text.rstrip()
                    + "\nCreated/updated partial artifacts:\n"
                    + "\n".join(f"- {p}" for p in partial_artifacts)
                )
            result_text = _truncate_subagent_text(result_text, _pkg_const("SUBAGENT_MAX_RESULT_CHARS", SUBAGENT_MAX_RESULT_CHARS))
            status = "completed"
            duration_ms = int((time.monotonic() - started) * 1000)
            if registry is not None and run_id is not None:
                registry.mark_finished(
                    run_id,
                    status=status,
                    result=result_text,
                    published=published,
                    partial_artifacts=partial_artifacts,
                    rounds_used=stats["rounds_used"],
                    duration_ms=duration_ms,
                )
                finished_marked = True
            result = {
                "id": subagent_id,
                "role": role,
                "status": status,
                "result": result_text,
                "published": published,
                "model": model_to_use,
                "rounds_used": stats["rounds_used"],
                "duration_ms": duration_ms,
            }
            if run_id is not None:
                result["run_id"] = run_id
            if partial_artifacts:
                result["partial_artifacts"] = partial_artifacts
            if map_reduce_contract or item_dict.get("map_key"):
                result["map_key"] = map_key
            return result
        except asyncio.TimeoutError:
            status = "timeout"
            duration_ms = int((time.monotonic() - started) * 1000)
            partial_artifacts = await asyncio.to_thread(
                self._collect_subagent_partial_artifacts,
                started_wall,
                set(observed_paths),
                scope=scope,
                session_id=session_id,
            )
            timeout_error = f"Subagent timed out after {timeout_seconds}s"
            if registry is not None and run_id is not None:
                registry.mark_finished(
                    run_id,
                    status=status,
                    error=timeout_error,
                    published=published,
                    partial_artifacts=partial_artifacts,
                    rounds_used=stats["rounds_used"],
                    duration_ms=duration_ms,
                )
                finished_marked = True
            result = {
                "id": subagent_id,
                "role": role,
                "status": status,
                "error": timeout_error,
                "published": published,
                "model": model_to_use,
                "rounds_used": stats["rounds_used"],
                "duration_ms": duration_ms,
            }
            if run_id is not None:
                result["run_id"] = run_id
            if partial_artifacts:
                result["partial_artifacts"] = partial_artifacts
            if map_reduce_contract or item_dict.get("map_key"):
                result["map_key"] = map_key
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            duration_ms = int((time.monotonic() - started) * 1000)
            if registry is not None and run_id is not None:
                registry.mark_finished(
                    run_id,
                    status="cancelled",
                    error="Subagent cancelled",
                    published=published,
                    rounds_used=stats["rounds_used"],
                    duration_ms=duration_ms,
                )
                finished_marked = True
            raise
        except Exception as exc:
            status = "error"
            duration_ms = int((time.monotonic() - started) * 1000)
            partial_artifacts = await asyncio.to_thread(
                self._collect_subagent_partial_artifacts,
                started_wall,
                set(observed_paths),
                scope=scope,
                session_id=session_id,
            )
            if registry is not None and run_id is not None:
                registry.mark_finished(
                    run_id,
                    status=status,
                    error=str(exc),
                    published=published,
                    partial_artifacts=partial_artifacts,
                    rounds_used=stats["rounds_used"],
                    duration_ms=duration_ms,
                )
                finished_marked = True
            result = {
                "id": subagent_id,
                "role": role,
                "status": status,
                "error": str(exc),
                "published": published,
                "model": model_to_use,
                "rounds_used": stats["rounds_used"],
                "duration_ms": duration_ms,
            }
            if run_id is not None:
                result["run_id"] = run_id
            if partial_artifacts:
                result["partial_artifacts"] = partial_artifacts
            if map_reduce_contract or item_dict.get("map_key"):
                result["map_key"] = map_key
            return result
        finally:
            if duration_ms is None:
                duration_ms = int((time.monotonic() - started) * 1000)
            if registry is not None and run_id is not None and not finished_marked:
                registry.mark_finished(
                    run_id,
                    status="error",
                    error="Subagent exited unexpectedly",
                    published=published,
                    rounds_used=stats["rounds_used"],
                    duration_ms=duration_ms,
                )
            logging.info(
                "Subagent finish id=%s status=%s duration_ms=%s rounds_used=%s published=%s",
                subagent_id, status, duration_ms, stats["rounds_used"], len(published),
            )

    @staticmethod
    def _normalize_max_rounds(value: Any, default: int | None = None) -> int:
        baseline = default if default is not None else _pkg_const("SUBAGENT_DEFAULT_TOOL_ROUNDS", SUBAGENT_DEFAULT_TOOL_ROUNDS)
        if value is None:
            return baseline
        try:
            requested = int(value)
        except (TypeError, ValueError):
            return baseline
        return max(MIN_SUBAGENT_TOOL_ROUNDS, min(requested, MAX_SUBAGENT_TOOL_ROUNDS))

    @staticmethod
    def _normalize_timeout_seconds(
        value: Any, default: float | int | None = None
    ) -> float | int:
        baseline = default if default is not None else _pkg_const("SUBAGENT_TIMEOUT_SECONDS", SUBAGENT_TIMEOUT_SECONDS)
        if value is None:
            return baseline
        try:
            requested = int(value)
        except (TypeError, ValueError):
            return baseline
        return max(MIN_SUBAGENT_TIMEOUT_SECONDS, min(requested, MAX_SUBAGENT_TIMEOUT_SECONDS))

    @staticmethod
    def _normalize_temperature(value: Any) -> float:
        if value is None:
            return DEFAULT_SUBAGENT_TEMPERATURE
        try:
            requested = float(value)
        except (TypeError, ValueError):
            return DEFAULT_SUBAGENT_TEMPERATURE
        return max(0.0, min(requested, 2.0))

    @staticmethod
    def _estimate_subagent_tokens(messages: List[Dict[str, Any]]) -> int:
        total_tokens = 0
        for message in messages:
            total_tokens += 4
            content = message.get("content")
            if isinstance(content, str):
                total_tokens += (len(content) + 2) // 3
            elif content is not None:
                total_tokens += (len(tool_result_content(content)) + 2) // 3
            tool_calls = message.get("tool_calls")
            if tool_calls:
                total_tokens += (len(tool_result_content(tool_calls)) + 2) // 3
        return total_tokens

    @staticmethod
    def _trim_subagent_messages_to_context_budget(
        messages: List[Dict[str, Any]],
        max_context_tokens: int,
    ) -> None:
        if _SubagentsMixin._estimate_subagent_tokens(messages) <= max_context_tokens:
            return
        if len(messages) <= 2:
            return

        last_assistant_idx = 2
        for idx in range(len(messages) - 1, 1, -1):
            if messages[idx].get("role") == "assistant":
                last_assistant_idx = idx
                break

        placeholder = _SUBAGENT_TRIMMED_TOOL_PLACEHOLDER
        placeholder_len = len(placeholder)
        passes = (
            range(2, last_assistant_idx),
            range(last_assistant_idx, len(messages)),
        )
        for index_range in passes:
            for idx in index_range:
                msg = messages[idx]
                if msg.get("role") != "tool":
                    continue
                content = msg.get("content")
                if content == placeholder:
                    continue
                if isinstance(content, str) and len(content) <= placeholder_len:
                    continue
                msg["content"] = placeholder
                if _SubagentsMixin._estimate_subagent_tokens(messages) <= max_context_tokens:
                    return

    @staticmethod
    def _bool_arg(value: Any, *, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _format_subagent_seconds(seconds: float) -> str:
        secs = max(0.0, float(seconds))
        if round(secs, 1) < 60.0:
            return f"{secs:.1f}s"
        total = max(60, int(secs))
        return f"{total // 60}m{total % 60:02d}s"

    async def _run_subagent_completion_loop(
        self,
        helper,
        model_to_use: str,
        messages: List[Dict[str, Any]],
        kwargs: Dict[str, Any],
        max_rounds: int,
        temperature: float,
        *,
        published: List[Dict[str, Any]] | None = None,
        request_context=None,
        parent_allowed_plugins: List[str] | None = None,
        stats: Dict[str, Any] | None = None,
        observed_paths: set[str] | None = None,
        timeout_seconds: float | int | None = None,
        run_id: str | None = None,
        allow_ask_parent: bool = False,
    ) -> str:
        registry = getattr(self, "_subagent_registry", None) if run_id is not None else None
        can_ask_parent = bool(allow_ask_parent and registry is not None and run_id is not None)
        tools, allowed_function_names = self._subagent_tools(
            helper,
            model_to_use,
            parent_allowed_plugins=parent_allowed_plugins,
            include_ask_parent=can_ask_parent,
        )
        repeated_fingerprints: set[str] = set()
        fingerprint_counts: Dict[str, int] = {}
        last_fingerprint = ""
        consecutive_count = 0
        ask_parent_calls = 0
        # Per-run taint tracking for the dangerous-tool-after-untrusted-content
        # warning (T08/T09 mirror of openai_tool_handler.DANGEROUS_TOOL_NAMES /
        # _tainted_plugin_ids). Local to this call, so concurrent subagents
        # (gathered in _run_subagents) never share taint state.
        run_tools_used: tuple[str, ...] = ()

        subagent_user_id = getattr(request_context, "user_id", None) or kwargs.get("user_id")
        loop_started_at = time.monotonic()

        for round_index in range(max_rounds + 1):
            is_final_round = round_index == max_rounds
            if registry is not None and run_id is not None:
                inbox_messages = registry.drain_inbox(run_id)
                if inbox_messages:
                    joined_text = "\n\n".join(
                        str(msg.get("text") or "").strip()
                        for msg in inbox_messages
                        if isinstance(msg, dict) and str(msg.get("text") or "").strip()
                    )
                    if joined_text:
                        messages.append({
                            "role": "user",
                            "content": f"[Parent clarification]\n{joined_text}",
                        })
            if tools and INTERNAL_PUBLISH_TOOL in allowed_function_names and max_rounds >= 3 and round_index == max_rounds - 1:
                messages.append({
                    "role": "user",
                    "content": (
                        "One tool round remains before budget exhaustion. "
                        "Publish any partial files or draft paths via agent_tools.internal_publish "
                        "so the parent can continue if needed."
                    ),
                })
            if is_final_round and round_index > 0:
                messages.append({
                    "role": "user",
                    "content": (
                        "Tool-call budget is exhausted. Do not call any more tools. "
                        "Synthesize your findings, include exact absolute paths of all files/drafts "
                        "you created or modified, and return your final answer now."
                    ),
                })
            output_max_tokens = helper.get_output_max_tokens()
            input_budget = max(
                1000,
                _pkg_const("SUBAGENT_MAX_CONTEXT_TOKENS", SUBAGENT_MAX_CONTEXT_TOKENS)
                - (output_max_tokens if isinstance(output_max_tokens, int) else 0),
            )
            self._trim_subagent_messages_to_context_budget(messages, input_budget)

            request_messages = messages
            if round_index >= 1 and not is_final_round:
                elapsed = time.monotonic() - loop_started_at
                if (
                    isinstance(timeout_seconds, (int, float))
                    and not isinstance(timeout_seconds, bool)
                    and timeout_seconds > 0
                ):
                    remaining = max(0.0, float(timeout_seconds) - elapsed)
                    time_part = (
                        f"elapsed {self._format_subagent_seconds(elapsed)} / "
                        f"limit {self._format_subagent_seconds(timeout_seconds)} "
                        f"(remaining {self._format_subagent_seconds(remaining)})"
                    )
                else:
                    time_part = f"elapsed {self._format_subagent_seconds(elapsed)}"
                request_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": f"[meter] step {round_index + 1}/{max_rounds} | {time_part}",
                    },
                ]

            request_kwargs = {
                "model": model_to_use,
                "messages": request_messages,
                "temperature": temperature,
                "max_tokens": output_max_tokens,
                "stream": False,
                "usage_source": "subagent",
            }
            if subagent_user_id is not None:
                request_kwargs["usage_user_id"] = subagent_user_id
            if tools:
                request_kwargs["tools"] = tools
                request_kwargs["tool_choice"] = "none" if is_final_round else "auto"

            if stats is not None:
                stats["rounds_used"] = round_index + 1
            if registry is not None and run_id is not None:
                registry.update_progress(
                    run_id,
                    rounds_used=round_index + 1,
                    current_action="synthesizing" if is_final_round else "thinking",
                )
            response = await helper.chat_completion(**request_kwargs)
            choices = getattr(response, "choices", None) or []
            if not choices:
                logging.warning(
                    "Subagent received empty choices model=%s round=%s",
                    model_to_use,
                    round_index,
                )
                return ""
            choice = choices[0]
            tool_calls = self._extract_tool_calls(choice, helper)
            if tool_calls and not is_final_round:
                messages.append(self._assistant_tool_calls_message(tool_calls))
                tool_responses: List[str | None] = [None] * len(tool_calls)
                pending_calls: List[tuple[int, Dict[str, str]]] = []
                ask_parent_seen_in_round = False
                max_parent_questions = int(
                    _pkg_const("SUBAGENT_MAX_PARENT_QUESTIONS", SUBAGENT_MAX_PARENT_QUESTIONS)
                )
                for index, call in enumerate(tool_calls):
                    call_name = call.get("name") or ""
                    if call_name == ASK_PARENT_TOOL and can_ask_parent:
                        if ask_parent_seen_in_round:
                            tool_responses[index] = json.dumps(
                                {
                                    "answered": False,
                                    "error": (
                                        "Only one ask_parent call is allowed per round; "
                                        "combine your questions into a single call."
                                    ),
                                },
                                ensure_ascii=False,
                            )
                            continue
                        try:
                            raw_ask_args = json.loads(call.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            tool_responses[index] = json.dumps(
                                {"answered": False, "error": f"Invalid arguments for {ASK_PARENT_TOOL}"},
                                ensure_ascii=False,
                            )
                            continue
                        _validated, validation_error = self._validate_ask_parent_args(raw_ask_args)
                        if validation_error is not None:
                            tool_responses[index] = json.dumps(
                                {"answered": False, "error": validation_error},
                                ensure_ascii=False,
                            )
                            continue
                        if ask_parent_calls >= max_parent_questions:
                            tool_responses[index] = json.dumps(
                                {
                                    "answered": False,
                                    "limit_reached": True,
                                    "error": (
                                        f"Maximum number of parent questions ({max_parent_questions}) "
                                        "reached for this subagent run. Proceed with best assumptions and note "
                                        "remaining unknowns in your final answer."
                                    ),
                                },
                                ensure_ascii=False,
                            )
                            continue
                        ask_parent_seen_in_round = True
                        ask_parent_calls += 1
                        pending_calls.append((index, call))
                        continue
                    fingerprint = self._tool_call_fingerprint(call)
                    fingerprint_counts[fingerprint] = fingerprint_counts.get(fingerprint, 0) + 1
                    if fingerprint == last_fingerprint:
                        consecutive_count += 1
                    else:
                        last_fingerprint = fingerprint
                        consecutive_count = 1
                    repeated = (
                        consecutive_count >= SUBAGENT_CONSECUTIVE_REPEAT_LIMIT
                        or fingerprint_counts[fingerprint] >= SUBAGENT_TOTAL_REPEAT_LIMIT
                    )
                    if repeated:
                        error = self._repeated_tool_call_error(
                            call,
                            consecutive_count=consecutive_count,
                            total_count=fingerprint_counts[fingerprint],
                        )
                        if fingerprint in repeated_fingerprints:
                            raise RuntimeError(error)
                        repeated_fingerprints.add(fingerprint)
                        tool_responses[index] = json.dumps(
                            {
                                "success": False,
                                "stuck_loop": True,
                                "error": error,
                                "instruction": "Choose a different tool call, change the arguments, or stop and report the blocker.",
                            },
                            ensure_ascii=False,
                        )
                        continue
                    if is_dangerous_tool(helper, call_name):
                        tainted = _tainted_plugin_ids(helper, run_tools_used)
                        if tainted:
                            logging.warning(
                                "Dangerous tool %s called (subagent) chat_id=%s user_id=%s "
                                "after untrusted content from plugins=%s",
                                call_name, kwargs.get("chat_id"), kwargs.get("user_id"),
                                sorted(tainted),
                            )
                    pending_calls.append((index, call))
                if pending_calls:
                    if registry is not None and run_id is not None:
                        unique_names = list(dict.fromkeys(
                            call.get("name") or "tool" for _idx, call in pending_calls
                        ))
                        names_label = ", ".join(unique_names)
                        registry.update_progress(
                            run_id,
                            current_action=f"calling {names_label}",
                            step_note=f"Calling {names_label}",
                        )
                    remaining_timeout: float | None = None
                    if (
                        isinstance(timeout_seconds, (int, float))
                        and not isinstance(timeout_seconds, bool)
                        and timeout_seconds > 0
                    ):
                        remaining_timeout = max(0.0, float(timeout_seconds) - (time.monotonic() - loop_started_at))
                    pending_responses = await asyncio.gather(*[
                        self._call_subagent_tool(
                            helper,
                            call,
                            allowed_function_names,
                            kwargs,
                            published=published,
                            request_context=request_context,
                            run_id=run_id,
                            remaining_timeout=remaining_timeout,
                        )
                        for _index, call in pending_calls
                    ])
                    for (index, _call), response in zip(pending_calls, pending_responses, strict=True):
                        tool_responses[index] = response
                    if registry is not None and run_id is not None:
                        registry.update_progress(
                            run_id,
                            published_count=len(published) if published is not None else 0,
                        )
                for call, tool_response in zip(tool_calls, tool_responses, strict=True):
                    call_name = call.get("name") or ""
                    is_ask_parent = call_name == ASK_PARENT_TOOL
                    direct = direct_result_payload(tool_response)
                    if direct is not None:
                        content = _compact_subagent_direct_result(direct)
                    else:
                        content = self._tool_result_content(tool_response or "")
                    content = _truncate_subagent_text(content, _pkg_const("SUBAGENT_MAX_TOOL_RESULT_CHARS", SUBAGENT_MAX_TOOL_RESULT_CHARS))
                    if not is_ask_parent:
                        get_plugin = getattr(getattr(helper, "plugin_manager", None), "get_plugin", None)
                        if callable(get_plugin):
                            plugin_id = str(call_name).split(".", 1)[0]
                            try:
                                plugin = get_plugin(plugin_id)
                            except Exception:
                                plugin = None
                            if plugin is not None and getattr(plugin, "returns_untrusted_content", False):
                                from ..plugin import wrap_untrusted_tool_output
                                content = wrap_untrusted_tool_output(plugin_id, content)
                        if observed_paths is not None:
                            self._record_observed_paths_from_tool_output(content, observed_paths)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": content,
                    })
                for call in tool_calls:
                    call_name = call.get("name") or ""
                    if call_name and call_name != ASK_PARENT_TOOL and call_name not in run_tools_used:
                        run_tools_used += (call_name,)
                continue

            text = self._choice_text(response)
            if text:
                return text
            if tool_calls:
                if stats is not None:
                    stats["hit_tool_limit"] = True
                return (
                    f"Subagent reached the tool-call limit ({max_rounds}) "
                    "without producing a textual answer."
                )
            return ""

        return ""

    @staticmethod
    def _record_observed_paths_from_tool_output(content: str, observed_paths: set[str]) -> None:
        if not content or len(observed_paths) >= _SUBAGENT_MAX_OBSERVED_PATHS:
            return
        try:
            parsed = json.loads(content)
        except Exception:
            return
        if not isinstance(parsed, dict):
            return

        def _add_candidate(val: Any) -> None:
            if len(observed_paths) >= _SUBAGENT_MAX_OBSERVED_PATHS:
                return
            if not isinstance(val, str):
                return
            cleaned = val.strip()
            if not cleaned or "\x00" in cleaned:
                return
            try:
                if not Path(cleaned).expanduser().is_absolute():
                    return
            except (OSError, ValueError):
                return
            observed_paths.add(cleaned)

        def _extract_from_dict(mapping: Dict[str, Any], *, allow_file_value: bool = False) -> None:
            for key in _OBSERVED_PATH_KEYS:
                _add_candidate(mapping.get(key))
            if (
                allow_file_value
                and str(mapping.get("kind") or "").strip().lower() in _DIRECT_RESULT_FILE_KINDS
            ):
                _add_candidate(mapping.get("value"))

        _extract_from_dict(parsed)
        direct = parsed.get("direct_result")
        if isinstance(direct, dict):
            _extract_from_dict(direct, allow_file_value=True)
            artifacts = direct.get("artifacts")
            if isinstance(artifacts, list):
                for entry in artifacts:
                    if len(observed_paths) >= _SUBAGENT_MAX_OBSERVED_PATHS:
                        break
                    if isinstance(entry, dict):
                        _extract_from_dict(entry, allow_file_value=True)

    def _scope_workdir_paths(self, scope: str) -> List[Path]:
        root = getattr(self, "workdir_root", None)
        if not isinstance(root, Path) or not root.exists():
            return []
        try:
            root_resolved = root.resolve()
        except OSError:
            return []
        safe_scope_fn = getattr(self, "_safe_scope_dir_name", None)
        safe_scope = (
            safe_scope_fn(scope)
            if callable(safe_scope_fn)
            else (scope.replace(":", "_").replace("/", "_") or "global")
        )
        is_scope_dir_fn = getattr(self, "_is_scope_dir_name", None)
        matches: List[Path] = []
        for dirpath, dirnames, _ in os.walk(root, topdown=True, followlinks=False):
            current_dir = Path(dirpath)
            rel = current_dir.relative_to(root)
            depth = 0 if rel == Path(".") else len(rel.parts)
            if depth < 1:
                continue
            kept: List[str] = []
            for name in dirnames:
                if name == safe_scope:
                    target = current_dir / name
                    try:
                        if not target.is_symlink():
                            resolved = target.resolve()
                            if _is_relative_to(resolved, root_resolved):
                                matches.append(resolved)
                    except OSError:
                        pass
                    continue
                if callable(is_scope_dir_fn) and is_scope_dir_fn(name):
                    continue
                kept.append(name)
            dirnames[:] = kept
        return matches

    def _collect_subagent_partial_artifacts(
        self,
        started_wall: float,
        observed_paths: set[str],
        *,
        scope: str,
        session_id: str | None = None,
        max_items: int = 20,
    ) -> List[str]:
        candidates: Dict[str, float] = {}
        cutoff = started_wall - 1.0
        storage_root = getattr(self, "storage_root", None)
        storage_root_opt = str(storage_root) if storage_root else None

        workdir_root = getattr(self, "workdir_root", None)
        workdir_root_resolved: Path | None = None
        if isinstance(workdir_root, Path):
            try:
                if workdir_root.exists():
                    workdir_root_resolved = workdir_root.resolve()
            except OSError:
                workdir_root_resolved = None

        allowed_roots: List[Path] = []
        seen_roots: set[Path] = set()

        def _add_allowed_root(path: Path) -> None:
            try:
                if path.is_symlink() or not path.exists() or not path.is_dir():
                    return
                resolved = path.resolve()
            except OSError:
                return
            if resolved not in seen_roots:
                seen_roots.add(resolved)
                allowed_roots.append(resolved)

        for scope_dir in self._scope_workdir_paths(scope):
            _add_allowed_root(scope_dir)

        if storage_root_opt:
            _add_allowed_root(artifact_workspace(storage_root_opt, scope))
            if session_id:
                try:
                    _add_allowed_root(session_files_workspace(storage_root_opt, str(session_id)))
                except (ValueError, OSError):
                    pass

        scanned_entries = 0

        def _scan_dir(root_path: Path, allowed_root_resolved: Path) -> None:
            nonlocal scanned_entries
            try:
                for dirpath, dirnames, filenames in os.walk(root_path, topdown=True, followlinks=False):
                    if scanned_entries >= _SUBAGENT_MAX_SCANNED_ENTRIES:
                        return
                    dirnames[:] = [
                        d for d in dirnames
                        if d not in _SUBAGENT_SKIP_SCAN_DIRS and not (Path(dirpath) / d).is_symlink()
                    ]
                    for fname in filenames:
                        scanned_entries += 1
                        if scanned_entries > _SUBAGENT_MAX_SCANNED_ENTRIES:
                            return
                        if fname.endswith(".tmp"):
                            continue
                        fpath = Path(dirpath) / fname
                        try:
                            if fpath.is_symlink():
                                continue
                            resolved = fpath.resolve()
                            if not _is_relative_to(resolved, allowed_root_resolved):
                                continue
                            if is_protected_path(str(resolved), storage_root=storage_root_opt):
                                continue
                            st = resolved.stat()
                        except OSError:
                            continue
                        if st.st_mtime >= cutoff:
                            candidates[str(resolved)] = st.st_mtime
            except OSError:
                return

        for allowed_root in allowed_roots:
            if scanned_entries >= _SUBAGENT_MAX_SCANNED_ENTRIES:
                break
            _scan_dir(allowed_root, allowed_root)

        confined_roots: List[tuple[Path, Path]] = [(ar, ar) for ar in allowed_roots]
        if isinstance(workdir_root, Path) and workdir_root_resolved is not None:
            workdir_abs = Path(os.path.abspath(str(workdir_root)))
            confined_roots.append((workdir_abs, workdir_root_resolved))
            if workdir_root_resolved != workdir_abs:
                confined_roots.append((workdir_root_resolved, workdir_root_resolved))

        for raw in observed_paths:
            if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
                continue
            try:
                path = Path(raw.strip()).expanduser()
                if not path.is_absolute():
                    continue
                if path.is_symlink():
                    continue
                abs_path = Path(os.path.abspath(str(path)))
                resolved = path.resolve()
                if any(
                    _is_relative_to(abs_path, lexical_root) and not _is_relative_to(resolved, resolved_root)
                    for lexical_root, resolved_root in confined_roots
                ):
                    continue
                if resolved.is_dir():
                    continue
                if not resolved.is_file() or path.name.endswith(".tmp"):
                    continue
                st = resolved.stat()
                if st.st_mtime < cutoff:
                    continue
                if is_protected_path(str(resolved), storage_root=storage_root_opt):
                    continue
                in_allowed_roots = any(_is_relative_to(resolved, ar) for ar in allowed_roots)
                if in_allowed_roots:
                    allowed_file = True
                elif workdir_root_resolved is not None and _is_relative_to(resolved, workdir_root_resolved):
                    allowed_file = False
                else:
                    allowed_file, _ = is_deliverable(
                        str(resolved),
                        scope=scope,
                        request_started_at=None,
                        storage_root=storage_root_opt,
                        session_id=str(session_id) if session_id is not None else None,
                    )
                if allowed_file:
                    candidates[str(resolved)] = st.st_mtime
            except (OSError, ValueError):
                continue

        ordered = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
        return [path for path, _mtime in ordered[:max_items]]

    @staticmethod
    def _tool_call_fingerprint(call: Dict[str, str]) -> str:
        raw_arguments = call.get("arguments") or "{}"
        try:
            parsed = json.loads(raw_arguments)
            normalized_arguments = json.dumps(
                parsed,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except json.JSONDecodeError:
            normalized_arguments = raw_arguments.strip()
        return f"{call.get('name') or ''}:{normalized_arguments}"

    @staticmethod
    def _repeated_tool_call_error(
        call: Dict[str, str],
        *,
        consecutive_count: int,
        total_count: int,
    ) -> str:
        return (
            f"Repeated identical tool call detected for {call.get('name')}: "
            f"{consecutive_count} consecutive repeats, {total_count} total repeats. "
            "Choose different arguments or stop and report the blocker."
        )

    def _subagent_tools(
        self,
        helper,
        model_to_use: str,
        *,
        parent_allowed_plugins: List[str] | None = None,
        include_ask_parent: bool = False,
    ) -> tuple[Any, set[str]]:
        plugin_manager = getattr(helper, "plugin_manager", None)
        if not plugin_manager:
            return None, set()

        get_subagent_specs = getattr(plugin_manager, "get_subagent_function_specs", None)
        if not callable(get_subagent_specs):
            logging.warning(
                "plugin_manager has no get_subagent_function_specs; subagents disabled"
            )
            return None, set()

        filtered_tools, allowed_function_names = get_subagent_specs(
            helper,
            model_to_use,
            parent_allowed_plugins=parent_allowed_plugins,
            blocked_function_names=SUBAGENT_BLOCKED_FUNCTIONS,
        )
        if not filtered_tools and not allowed_function_names:
            logging.warning(
                "Subagents have no callable tools (model=%s); running without tools",
                model_to_use,
            )
            return None, set()

        filtered_tools = list(filtered_tools)
        filtered_tools.append(self._internal_publish_tool_spec())
        allowed_function_names = set(allowed_function_names)
        allowed_function_names.add(INTERNAL_PUBLISH_TOOL)
        if include_ask_parent:
            filtered_tools.append(self._ask_parent_tool_spec())
            allowed_function_names.add(ASK_PARENT_TOOL)
        return filtered_tools, allowed_function_names

    @staticmethod
    def _ask_parent_tool_spec() -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": ASK_PARENT_MODEL_TOOL,
                "description": (
                    "Background-subagent-only: pause and ask the parent agent a concise clarifying "
                    "question when a critical ambiguity blocks progress. Do not use for trivial "
                    "details; make reasonable assumptions when safe."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Concise, specific question for the parent agent.",
                        },
                        "context": {
                            "type": "string",
                            "description": "Optional brief context explaining why the answer is needed.",
                        },
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional short list of candidate choices.",
                        },
                    },
                    "required": ["question"],
                },
            },
        }

    @staticmethod
    def _internal_publish_tool_spec() -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": INTERNAL_PUBLISH_MODEL_TOOL,
                "description": (
                    "Subagent-only: hand a finding or local artifact path back to the parent agent "
                    "without delivering anything to the Telegram user. The parent receives all "
                    "published items in the subagent's `published` list and can decide how to use them."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["text", "file", "note"],
                            "description": "Item type: free-form text, an artifact file path, or a short note.",
                        },
                        "value": {
                            "type": "string",
                            "description": "Text content or absolute file path, depending on kind.",
                        },
                        "caption": {
                            "type": "string",
                            "description": "Optional short caption that helps the parent pick the right item.",
                        },
                    },
                    "required": ["kind", "value"],
                },
            },
        }

    def _extract_tool_calls(self, choice, helper=None) -> List[Dict[str, str]]:
        message = getattr(choice, "message", None)
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        tool_calls = []
        for index, tool_call in enumerate(raw_tool_calls):
            if isinstance(tool_call, AIToolCall):
                model_name = tool_call.model_name or tool_call.name
                arguments = tool_call.arguments
            else:
                function = getattr(tool_call, "function", None)
                model_name = getattr(function, "name", "") if function else ""
                arguments = getattr(function, "arguments", "{}") if function else "{}"
            if not model_name:
                continue
            if model_name == INTERNAL_PUBLISH_MODEL_TOOL:
                name = INTERNAL_PUBLISH_TOOL
            elif model_name == ASK_PARENT_MODEL_TOOL:
                name = ASK_PARENT_TOOL
            else:
                plugin_manager = getattr(helper, "plugin_manager", None) if helper is not None else None
                name = (
                    plugin_manager.to_canonical_function_name(model_name)
                    if plugin_manager is not None and hasattr(plugin_manager, "to_canonical_function_name")
                    else model_name
                )
            tool_calls.append({
                "id": getattr(tool_call, "id", None) or f"sub_call_{index}",
                "name": name,
                "model_name": model_name,
                "arguments": arguments or "{}",
            })
        return tool_calls

    def _assistant_tool_calls_message(self, tool_calls: List[Dict[str, str]]) -> Dict[str, Any]:
        # The model's intermediate reasoning is dropped here: only the tool calls
        # survive into the next round, so subagent history does not grow with
        # reasoning traces. Matches the main chat loop, which also stores
        # ``content: None`` for assistant tool-call messages.
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call.get("model_name") or call["name"],
                        "arguments": call.get("arguments") or "{}",
                    },
                }
                for call in tool_calls
            ],
        }

    async def _call_subagent_tool(
        self,
        helper,
        call: Dict[str, str],
        allowed_function_names: set[str],
        kwargs: Dict[str, Any],
        *,
        published: List[Dict[str, Any]] | None = None,
        request_context=None,
        run_id: str | None = None,
        remaining_timeout: float | None = None,
    ) -> str:
        tool_name = call["name"]
        if tool_name == INTERNAL_PUBLISH_MODEL_TOOL:
            tool_name = INTERNAL_PUBLISH_TOOL
        elif tool_name == ASK_PARENT_MODEL_TOOL:
            tool_name = ASK_PARENT_TOOL
        else:
            plugin_manager = getattr(helper, "plugin_manager", None)
            if plugin_manager is not None and hasattr(plugin_manager, "to_canonical_function_name"):
                tool_name = plugin_manager.to_canonical_function_name(tool_name)
        if tool_name not in allowed_function_names:
            return json.dumps({"error": f"Tool {tool_name} is not available to subagents"}, ensure_ascii=False)

        try:
            args = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError:
            return json.dumps({"error": f"Invalid arguments for {tool_name}"}, ensure_ascii=False)
        if not isinstance(args, dict):
            return json.dumps({"error": f"Invalid arguments for {tool_name}"}, ensure_ascii=False)
        _strip_framework_tool_args(args)

        if tool_name == INTERNAL_PUBLISH_TOOL:
            return self._handle_internal_publish(args, published)
        if tool_name == ASK_PARENT_TOOL:
            return await self._handle_ask_parent(
                args,
                run_id=run_id,
                remaining_timeout=remaining_timeout,
            )

        if kwargs.get("chat_id") is not None:
            args["chat_id"] = kwargs.get("chat_id")
        args["user_id"] = (
            kwargs.get("user_id") if kwargs.get("user_id") is not None else kwargs.get("chat_id")
        )
        routing_error = _skill_script_routing_error(
            helper, kwargs.get("chat_id"), tool_name, args,
            session_id=getattr(request_context, "session_id", None),
        )
        if routing_error:
            return json.dumps(routing_error, ensure_ascii=False)
        return await helper.plugin_manager.call_function(
            tool_name,
            helper,
            json.dumps(args, ensure_ascii=False),
            request_context=request_context,
        )

    @staticmethod
    def _handle_internal_publish(
        args: Dict[str, Any],
        published: List[Dict[str, Any]] | None,
    ) -> str:
        if published is None:
            return json.dumps(
                {"error": "internal_publish is only available inside a subagent"},
                ensure_ascii=False,
            )
        kind = str(args.get("kind") or "").strip().lower()
        value = str(args.get("value") or "").strip()
        if kind not in {"text", "file", "note"}:
            return json.dumps({"error": "kind must be one of: text, file, note"}, ensure_ascii=False)
        if not value:
            return json.dumps({"error": "value is required"}, ensure_ascii=False)
        item: Dict[str, Any] = {"kind": kind, "value": value}
        caption = args.get("caption")
        if caption:
            item["caption"] = str(caption).strip()
        published.append(item)
        return json.dumps(
            {"success": True, "stored": True, "count": len(published)},
            ensure_ascii=False,
        )

    @staticmethod
    def _validate_ask_parent_args(
        args: Any,
    ) -> tuple[tuple[str, str, List[str] | None] | None, str | None]:
        if not isinstance(args, dict):
            return None, f"Invalid arguments for {ASK_PARENT_TOOL}"
        raw_question = args.get("question")
        if not isinstance(raw_question, str) or not raw_question.strip():
            return None, "question must be a non-empty string"
        question = raw_question.strip()

        raw_context = args.get("context")
        if raw_context is None:
            context = ""
        elif isinstance(raw_context, str):
            context = raw_context.strip()
        else:
            return None, "context must be a string"

        raw_options = args.get("options")
        options: List[str] | None = None
        if raw_options is not None:
            if not isinstance(raw_options, list) or any(not isinstance(opt, str) for opt in raw_options):
                return None, "options must be a list of strings"
            options = [opt.strip() for opt in raw_options if opt.strip()]

        return (question, context, options), None

    async def _handle_ask_parent(
        self,
        args: Dict[str, Any],
        *,
        run_id: str | None,
        remaining_timeout: float | None = None,
    ) -> str:
        registry = getattr(self, "_subagent_registry", None)
        if registry is None or not run_id:
            return json.dumps(
                {
                    "answered": False,
                    "error": "ask_parent is only available inside a registered background subagent",
                },
                ensure_ascii=False,
            )
        validated, validation_error = self._validate_ask_parent_args(args)
        if validation_error is not None or validated is None:
            return json.dumps(
                {"answered": False, "error": validation_error or "Invalid arguments"},
                ensure_ascii=False,
            )
        question, context, options = validated

        base_timeout = float(
            _pkg_const("SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS", SUBAGENT_ASK_PARENT_TIMEOUT_SECONDS)
        )
        if remaining_timeout is not None:
            if remaining_timeout <= 1.0:
                return json.dumps(
                    {
                        "answered": False,
                        "timed_out": True,
                        "timeout_seconds": 0.0,
                        "error": "Insufficient remaining subagent timeout to wait for parent answer",
                    },
                    ensure_ascii=False,
                )
            capped = float(remaining_timeout) - _ASK_PARENT_TIMEOUT_MARGIN_SECONDS
            if capped <= 0.0:
                capped = max(0.1, float(remaining_timeout) - 0.5)
            effective_timeout = min(base_timeout, capped)
        else:
            effective_timeout = base_timeout

        result = await registry.ask_parent(
            run_id,
            question,
            context=context,
            options=options,
            timeout_seconds=effective_timeout,
        )
        return json.dumps(result, ensure_ascii=False)

    def _tool_result_content(self, content: Any) -> str:
        return tool_result_content(content)

    def _choice_text(self, response) -> str:
        try:
            content = response.choices[0].message.content
        except Exception:
            return ""
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or ""))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return str(content or "")

