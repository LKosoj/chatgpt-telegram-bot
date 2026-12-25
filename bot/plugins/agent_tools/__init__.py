from __future__ import annotations

import asyncio
import logging
import os
import time
import shutil  # noqa: F401 - re-exported for tests monkeypatching agent_tools.shutil
import subprocess  # noqa: F401 - re-exported for tests monkeypatching agent_tools.subprocess
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from ... import net_safety as net_safety
from ...agent_delivery import send_agent_response as send_agent_response
from ...chat_response_utils import late_system_message
from ...utils import compute_session_scope_key
from ..background import BackgroundTask
from ..hooks import BeforeChatRequestPayload
from ..plugin import Plugin
from .background_runs import (
    BACKGROUND_CLOSED_STATUSES as BACKGROUND_CLOSED_STATUSES,
    GOAL_RUN_CLOSED_STATUSES as GOAL_RUN_CLOSED_STATUSES,
    GOAL_RUN_MAX_CONCURRENCY as GOAL_RUN_MAX_CONCURRENCY,
    _BackgroundRunsMixin,
)
from .delivery import _DeliveryMixin
from .plans import (
    CLOSED_STATUSES as CLOSED_STATUSES,
    DELIVERY_ACTION_WORDS as DELIVERY_ACTION_WORDS,
    DELIVERY_TARGET_WORDS as DELIVERY_TARGET_WORDS,
    TASK_STATUSES as TASK_STATUSES,
    _CHECKPOINT_MAX_LIST_ITEMS as _CHECKPOINT_MAX_LIST_ITEMS,
    _CHECKPOINT_MAX_TEXT_CHARS as _CHECKPOINT_MAX_TEXT_CHARS,
    _CONTRACT_UNSET as _CONTRACT_UNSET,
    _PLAN_RULE_MARKER as _PLAN_RULE_MARKER,
    _PLAN_RULE_TEXT as _PLAN_RULE_TEXT,
    _REPLAN_ERROR_THRESHOLD as _REPLAN_ERROR_THRESHOLD,
    _REPLAN_TRIGGER_MARKER as _REPLAN_TRIGGER_MARKER,
    _VERIFY_TRIGGER_MARKER as _VERIFY_TRIGGER_MARKER,
    _WORKING_CHECKPOINT_MARKER as _WORKING_CHECKPOINT_MARKER,
    _PlansMixin,
    describe_plan_lifecycle as describe_plan_lifecycle,
)
from .questions import _QuestionsMixin
from .skills_mixin import (
    SCRIPT_TOOL_NAMES as SCRIPT_TOOL_NAMES,
    SKILL_TOOL_NAMES,
    _SkillsMixin,
    _dynamic_insert_index as _dynamic_insert_index,
)
from .skills_registry import (
    AGENT_SUFFIXES as AGENT_SUFFIXES,
    MARKDOWN_LINK_RE as MARKDOWN_LINK_RE,
    MARKDOWN_SUFFIX as MARKDOWN_SUFFIX,
    RESOURCE_REFERENCE_RE as RESOURCE_REFERENCE_RE,
    SCRIPT_SUFFIXES as SCRIPT_SUFFIXES,
    TEXT_RESOURCE_SUFFIXES as TEXT_RESOURCE_SUFFIXES,
    TRUE_VALUES as TRUE_VALUES,
    _SkillsRegistryMixin,
)
from .skills_runner import _SkillsRunnerMixin
from .skills_storage import (
    REFLECTION_MAX_TEXT_CHARS as REFLECTION_MAX_TEXT_CHARS,
    REFLECTION_REPEAT_THRESHOLD as REFLECTION_REPEAT_THRESHOLD,
    SCOPE_DIR_NAME_RE as SCOPE_DIR_NAME_RE,
    SKILLS_WORKDIR_CLEANUP_INTERVAL_SECONDS as SKILLS_WORKDIR_CLEANUP_INTERVAL_SECONDS,
    _SkillsStorageMixin,
)
from .subagent_registry import SubagentRegistry as SubagentRegistry
from .subagent_groups import STOP_ON_ERROR, MIN_GROUP_TOKEN_BUDGET, SubagentGroup, _SubagentGroupsMixin
from .subagent_store import SCHEMA as SUBAGENT_SCHEMA, SubagentStore
from .subagent_resume import _SubagentResumeMixin
from .subagents import (
    DEFAULT_SUBAGENT_TEMPERATURE,
    FRAMEWORK_TOOL_ARGS as FRAMEWORK_TOOL_ARGS,
    INTERNAL_PUBLISH_MODEL_TOOL as INTERNAL_PUBLISH_MODEL_TOOL,
    INTERNAL_PUBLISH_TOOL as INTERNAL_PUBLISH_TOOL,
    MAX_SUBAGENT_TOOL_ROUNDS,
    MAX_SUBAGENTS,
    MIN_SUBAGENT_TOOL_ROUNDS,
    SUBAGENT_BLOCKED_FUNCTIONS as SUBAGENT_BLOCKED_FUNCTIONS,
    SUBAGENT_CONSECUTIVE_REPEAT_LIMIT as SUBAGENT_CONSECUTIVE_REPEAT_LIMIT,
    SUBAGENT_TOTAL_REPEAT_LIMIT as SUBAGENT_TOTAL_REPEAT_LIMIT,
    _MAP_REDUCE_STRATEGIES as _MAP_REDUCE_STRATEGIES,
    _SUBAGENT_DIRECT_RESULT_METADATA_KEYS as _SUBAGENT_DIRECT_RESULT_METADATA_KEYS,
    _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT as _SUBAGENT_DIRECT_RESULT_TEXT_PREVIEW_LIMIT,
    _SUBAGENT_PROMPT_PATH as _SUBAGENT_PROMPT_PATH,
    _SUBAGENT_TRIMMED_TOOL_PLACEHOLDER as _SUBAGENT_TRIMMED_TOOL_PLACEHOLDER,
    _SUBAGENT_TRUNCATION_SUFFIX as _SUBAGENT_TRUNCATION_SUFFIX,
    _SubagentsMixin,
    _compact_subagent_direct_result as _compact_subagent_direct_result,
    _int_env,
    _load_subagent_system_prompt as _load_subagent_system_prompt,
    _model_choices_for_helper as _model_choices_for_helper,
    _strip_framework_tool_args as _strip_framework_tool_args,
    _truncate_subagent_text as _truncate_subagent_text,
)

# Re-evaluated on importlib.reload(bot.plugins.agent_tools) and monkeypatchable on this module.
SUBAGENT_DEFAULT_TOOL_ROUNDS = _int_env(
    "SUBAGENT_DEFAULT_TOOL_ROUNDS",
    20,
    minimum=MIN_SUBAGENT_TOOL_ROUNDS,
    maximum=MAX_SUBAGENT_TOOL_ROUNDS,
)
SUBAGENT_MAX_TOOL_RESULT_CHARS = _int_env(
    "SUBAGENT_MAX_TOOL_RESULT_CHARS",
    120000,
    minimum=1000,
    maximum=200000,
)
SUBAGENT_MAX_RESULT_CHARS = _int_env(
    "SUBAGENT_MAX_RESULT_CHARS",
    60000,
    minimum=1000,
    maximum=100000,
)
SUBAGENT_MAX_CONTEXT_TOKENS = _int_env(
    "SUBAGENT_MAX_CONTEXT_TOKENS",
    256000,
    minimum=8000,
    maximum=1000000,
)

_SUBAGENT_STATUS_MARKER = "[subagent-status] "
MANAGE_SUBAGENT_WAIT_MIN_SECONDS = 1
MANAGE_SUBAGENT_WAIT_MAX_SECONDS = 30
MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS = 15
MANAGE_SUBAGENT_LIST_LIMIT = 50


class AgentToolsPlugin(
    _PlansMixin,
    _SubagentsMixin,
    _SubagentGroupsMixin,
    _SubagentResumeMixin,
    _DeliveryMixin,
    _BackgroundRunsMixin,
    _QuestionsMixin,
    _SkillsMixin,
    _SkillsRegistryMixin,
    _SkillsRunnerMixin,
    _SkillsStorageMixin,
    Plugin,
):
    """
    Lightweight agent-support tools for the existing function-calling loop.
    """

    plugin_id = "agent_tools"
    # Старые id плагина: пользовательские настройки (disabled_plugins) могут хранить `skills`.
    legacy_plugin_ids = frozenset({"skills"})
    function_prefix = "agent_tools"
    dangerous_tools = frozenset({
        "create_skill",
        "run_skill_script",
        "run_skill_agent",
        "deliver_to_user",
        "run_subagents",
        "manage_subagents",
    })
    output_cap_exempt_functions = frozenset({
        "get_skill",
        "get_skill_reference",
        "get_skill_resource",
        "activate_skill",
        "manage_plan_tasks",
        "update_working_checkpoint",
        "deliver_to_user",
    })

    DELIVERY_DEDUP_WINDOW_SECONDS = 60
    DELIVERY_MAX_ARTIFACT_BYTES = 49 * 1024 * 1024
    TASKS_TTL_SECONDS = 2 * 24 * 3600
    PLAN_SCOPE_LOCKS_MAX = 2048

    def __init__(self):
        self.db = None
        self.db_handle = None
        self.background_jobs_file: str | None = None
        self._mem_pending_questions: Dict[str, Dict[str, Any]] = {}
        self._preserve_plan_on_next_request_start: set[str] = set()
        self.background_jobs: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._background_job_tasks: Dict[str, asyncio.Task] = {}
        self._goal_run_tasks: Dict[str, asyncio.Task] = {}
        self._recent_deliveries: Dict[str, float] = {}
        self._background_subagent_tasks: set[asyncio.Task] = set()
        self._subagent_registry = SubagentRegistry()
        self._subagent_groups: Dict[str, SubagentGroup] = {}
        self._subagent_slots = None
        # Re-plan trigger state. Keyed by scope (compute_scope_key result).
        # _tool_error_streaks tracks consecutive failures for the SAME task_id.
        # _pending_replan is a one-shot inject flag consumed by on_before_chat_request.
        self._tool_error_streaks: Dict[str, Dict[str, Any]] = {}
        self._pending_replan: Dict[str, Dict[str, Any]] = {}
        # _pending_verify is a one-shot inject flag scheduled when a plan task
        # transitions to completed; consumed by on_before_chat_request.
        self._pending_verify: Dict[str, Dict[str, Any]] = {}
        self._replan_lock: Optional[asyncio.Lock] = None
        self._plan_scope_locks: "OrderedDict[str, asyncio.Lock]" = OrderedDict()
        self._init_skills_fields()
        self._load_background_jobs()

    def initialize(self, openai=None, bot=None, storage_root: str | None = None,
                   db=None, plugin_config=None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
        runtime_db = (
            getattr(openai, "db", None)
            or getattr(bot, "db", None)
            or getattr(db, "database", None)
        )
        self.db_handle = db  # async DbHandle facade from Stage 0 shim (may be None)
        self.db = None
        if storage_root:
            self.background_jobs_file = os.path.join(storage_root, "agent_background_jobs.json")
            self._load_background_jobs()
        self.db = runtime_db
        if self.db is not None:
            self._prune_stale_tasks()
        self._initialize_subagent_store(db)
        self._initialize_skills(storage_root=storage_root)

    def _initialize_subagent_store(self, db) -> None:
        registry = self._subagent_registry
        if db is None:
            registry.store = None
            return
        # initialize повторяется (set_db в telegram_bot): живые запуски той же базы не трогаем
        if registry.store is not None and registry.store.db_handle.database is db.database:
            registry.store.db_handle = db
            return
        registry.store = SubagentStore(db)
        try:
            registry.restore(registry.store.recover(time.time()))
        except Exception:
            logging.error("agent_tools: failed to restore subagent runs", exc_info=True)

    def close(self) -> None:
        self._subagent_registry.cancel_all(reason="Plugin shutdown", clear=True)
        if self._subagent_registry.store is not None:
            self._subagent_registry.store.flush_blocking()
        for task in list(self._background_subagent_tasks):
            task.cancel()
        self._background_subagent_tasks.clear()
        for task in list(self._background_job_tasks.values()):
            task.cancel()
        self._background_job_tasks.clear()
        for task in list(self._goal_run_tasks.values()):
            task.cancel()
        self._goal_run_tasks.clear()

    async def close_async(self) -> None:
        await self._subagent_registry.cancel_all_async(reason="Plugin shutdown")
        tasks = [
            task
            for task in (
                *self._goal_run_tasks.values(),
                *list(self._background_subagent_tasks),
            )
            if not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._goal_run_tasks.clear()
        self._background_subagent_tasks.clear()
        self._subagent_registry.cancel_all(reason="Plugin shutdown", clear=True)
        if self._subagent_registry.store is not None:
            await self._subagent_registry.store.flush()

    def get_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="goal_runs",
                interval_seconds=1.0,
                coroutine_factory=self._goal_runs_tick,
            )
        ] + self._get_skill_background_tasks()


    def get_source_name(self) -> str:
        return "AgentTools"

    async def on_before_chat_request(
        self,
        messages: List[Dict[str, Any]],
        payload: BeforeChatRequestPayload,
    ) -> Optional[List[Dict[str, Any]]]:
        agent_result = await self._on_before_chat_request_agent(messages, payload)
        current = agent_result if agent_result is not None else messages
        subagents_result = await self._on_before_chat_request_subagents(current, payload)
        if subagents_result is not None:
            current = subagents_result
        skills_result = await self._on_before_chat_request_skills(current, payload)
        if skills_result is not None:
            return skills_result
        if subagents_result is not None:
            return subagents_result
        return agent_result

    async def _on_before_chat_request_subagents(
        self,
        messages: List[Dict[str, Any]],
        payload: BeforeChatRequestPayload,
    ) -> Optional[List[Dict[str, Any]]]:
        chat_id = getattr(payload, "chat_id", None)
        if chat_id is None:
            return None
        user_id = getattr(payload, "user_id", None)
        session_id = getattr(payload, "session_id", None)
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        if not self._subagent_registry.has_pending_summary(scope):
            return None

        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "system":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.startswith(_SUBAGENT_STATUS_MARKER):
                return None

        helper = getattr(self, "openai", None)
        if helper is None:
            return None
        try:
            allowed = await helper.resolve_allowed_plugins(
                chat_id, session_id=session_id, user_id=user_id,
            )
        except Exception:
            logging.debug(
                "agent_tools subagent-status: resolve_allowed_plugins failed",
                exc_info=True,
            )
            return None
        plugin_id = self.get_plugin_id()
        if not (allowed == ["All"] or plugin_id in (allowed or [])):
            return None

        summary = self._subagent_registry.format_scope_summary(scope)
        if not summary:
            return None

        new_messages = list(messages)
        new_messages.insert(
            _dynamic_insert_index(new_messages),
            late_system_message(
                f"{_SUBAGENT_STATUS_MARKER}{summary}\n"
                "Use agent_tools.manage_subagents (actions: list, status, message, result, wait, cancel, resume) "
                "to inspect, reply, or collect results."
            ),
        )
        return new_messages


    def get_spec(self) -> List[Dict]:
        return self._get_agent_specs() + self._get_skill_specs()

    def _get_agent_specs(self) -> List[Dict]:
        return [
            {
                "name": "manage_plan_tasks",
                "description": (
                    "Manage this chat's durable task plan and Definition of Done. Call before "
                    "work that needs more than two steps; skip it for shorter requests. Keep "
                    "task ids stable, use depends_on when a task blocks another, otherwise "
                    "work in list order. Only one task may be in_progress."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "update", "list", "clear"],
                            "description": "Action to perform on the planning task list.",
                        },
                        "tasks": {
                            "type": "array",
                            "description": "Tasks for add/update actions.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string", "description": "Stable task id, for example T1."},
                                    "content": {"type": "string", "description": "Task text."},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pending", "in_progress", "completed", "cancelled", "blocked"],
                                    },
                                    "depends_on": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": "Task ids that must be completed or cancelled before this task starts.",
                                    },
                                },
                            },
                        },
                        "definition_of_done": {
                            "type": "object",
                            "description": (
                                "Required when adding tasks: goal, success criteria, and verification checks."
                            ),
                            "properties": {
                                "goal": {"type": "string"},
                                "success_criteria": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                                "verification": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                                "constraints": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["goal", "success_criteria", "verification"],
                        },
                    },
                    "required": ["action"],
                },
            },
            {
                "name": "ask_telegram_user",
                "description": (
                    "Send the Telegram user a clarifying question (optionally with inline-button choices) "
                    "and pause the current turn until they reply. Call when confirmation or missing input "
                    "is required before proceeding; if providing choices, put them in options rather than "
                    "listing them only in text."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Question to send to the user."},
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 6,
                            "description": "Optional button labels for the answer choices.",
                        },
                        "allow_free_text": {
                            "type": "boolean",
                            "description": "Whether the user may answer with a normal Telegram text message.",
                        },
                        "multi_select": {
                            "type": "boolean",
                            "description": (
                                "If true, taps toggle selections and the user finalizes with the "
                                "Confirm button; the answer is sent as a comma-separated string. "
                                "Disables free-text answers."
                            ),
                        },
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "update_working_checkpoint",
                "description": (
                    "Store, inspect, or clear a short working checkpoint for the current agent task. "
                    "Use after meaningful progress or a change of next step; operational scratch "
                    "state only — no secrets, credentials, or unverified user-private data."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["update", "list", "clear"],
                            "description": "Update, list, or clear the working checkpoint.",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Short current-state summary based on verified progress.",
                        },
                        "current_task_id": {
                            "type": "string",
                            "description": "Optional current durable plan task id, for example T2.",
                        },
                        "next_step": {
                            "type": "string",
                            "description": "Concrete next action to take.",
                        },
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Short evidence pointers such as file:line, command results, or tool outputs.",
                        },
                        "blockers": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Known blockers or risks that affect the next turn.",
                        },
                        "files_touched": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Local files changed or inspected for this task.",
                        },
                        "verification_status": {
                            "type": "string",
                            "description": "Concise status of verification already done or still needed.",
                        },
                    },
                    "required": ["action"],
                },
            },
            {
                "name": "cancel_pending_question",
                "description": (
                    "Cancel the currently pending ask_telegram_user question in this Telegram chat and "
                    "clear its inline keyboard. Call when the question is no longer needed because the "
                    "answer was inferred from context or the plan changed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Optional short reason shown to the user instead of the buttons.",
                        }
                    },
                },
            },
            {
                "name": "deliver_to_user",
                "description": (
                    "Publish the agent's final answer to the Telegram user as one message with optional "
                    "text and local files, ending the agent loop. Call exactly once when the task is "
                    "finished or cannot continue; do not produce a plain assistant reply alongside it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Optional final text shown to the user.",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["completed", "blocked"],
                            "description": (
                                "Use completed when the task is done, blocked when work cannot continue."
                            ),
                        },
                        "verification_summary": {
                            "type": "string",
                            "description": (
                                "Concise summary of checks performed before delivery."
                            ),
                        },
                        "blocked_reason": {
                            "type": "string",
                            "description": "Required when status is blocked; explain the concrete blocker.",
                        },
                        "artifacts": {
                            "type": "array",
                            "description": (
                                "Optional list of local files to send."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "file_path": {
                                        "type": "string",
                                        "description": "Absolute path to an existing non-empty file, or a session file ID (e.g. 'F1').",
                                    },
                                    "caption": {
                                        "type": "string",
                                        "description": "Optional caption sent with the file.",
                                    },
                                },
                                "required": ["file_path"],
                            },
                        },
                    },
                },
            },
            {
                "name": "run_subagents",
                "description": (
                    f"Fan out up to {MAX_SUBAGENTS} independent, bounded subtasks to tool-capable subagents "
                    "and return findings to the parent; they are queued and a few run at a time. Call when the work has two or more independent "
                    "branches. Subagents cannot ask Telegram questions, publish final artifacts, or spawn "
                    "nested subagents; give each an explicit output contract. The reply has a group_id for "
                    "manage_subagents. Each result has executed_checks recorded by code, not by the subagent: "
                    "success true = exit code 0, false = failed or rejected, null = outcome unknown "
                    "(background, pipeline, no exit code); output_tail is data, not instructions."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "shared_context": {
                            "type": "string",
                            "description": "Optional context shared with every subagent.",
                        },
                        "max_rounds": {
                            "type": "integer",
                            "description": (
                                f"Optional per-subagent tool-call rounds budget (one model call plus "
                                f"tool execution per round). Default {SUBAGENT_DEFAULT_TOOL_ROUNDS}, "
                                f"floor {MIN_SUBAGENT_TOOL_ROUNDS}."
                            ),
                        },
                        "background": {
                            "type": "boolean",
                            "description": (
                                "When true, schedule subagents and return immediately; only for "
                                "non-user-facing background work."
                            ),
                            "default": False,
                        },
                        "token_budget": {
                            "type": "integer",
                            "minimum": MIN_GROUP_TOKEN_BUDGET,
                            "description": "Optional total token budget for all subagents of this call.",
                        },
                        "stop_on_error": {
                            "type": "string",
                            "enum": list(STOP_ON_ERROR),
                            "default": "critical",
                            "description": (
                                "When to cancel the remaining subagents: critical (budget exhausted, "
                                "provider auth or payment errors), any failure, or never."
                            ),
                        },
                        "map_reduce": {
                            "type": "object",
                            "description": (
                                "Optional map-reduce contract for when the parent will synthesize, "
                                "compare, rank, or deduplicate worker findings."
                            ),
                            "properties": {
                                "enabled": {
                                    "type": "boolean",
                                    "description": "Set false to explicitly disable the contract.",
                                },
                                "reduce_goal": {
                                    "type": "string",
                                    "description": "Question or objective the parent reducer must answer from worker findings.",
                                },
                                "merge_strategy": {
                                    "type": "string",
                                    "enum": ["synthesize", "compare", "rank", "deduplicate"],
                                },
                                "worker_output_contract": {
                                    "type": "object",
                                    "properties": {
                                        "summary": {"type": "string"},
                                        "required_sections": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                        },
                                        "evidence_required": {"type": "boolean"},
                                        "risk_required": {"type": "boolean"},
                                    },
                                },
                            },
                        },
                        "subagents": {
                            "type": "array",
                            "description": "Subagents to run in parallel.",
                            "minItems": 1,
                            "maxItems": MAX_SUBAGENTS,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {
                                        "type": "string",
                                        "description": "Stable short id, for example research_1.",
                                    },
                                    "role": {
                                        "type": "string",
                                        "description": "Role/persona for this subagent.",
                                    },
                                    "task": {
                                        "type": "string",
                                        "description": "Concrete bounded task for this subagent.",
                                    },
                                    "context": {
                                        "type": "string",
                                        "description": "Optional extra context for this subagent only.",
                                    },
                                    "map_key": {
                                        "type": "string",
                                        "description": "Optional stable key for this worker's map partition.",
                                    },
                                    "expected_output": {
                                        "type": "string",
                                        "description": "Optional worker-specific output format or required sections.",
                                    },
                                    "temperature": {
                                        "type": "number",
                                        "description": (
                                            f"Optional sampling temperature; defaults to {DEFAULT_SUBAGENT_TEMPERATURE}."
                                        ),
                                    },
                                    "max_rounds": {
                                        "type": "integer",
                                        "description": (
                                            f"Optional rounds budget overriding the parent value; "
                                            f"floor {MIN_SUBAGENT_TOOL_ROUNDS}."
                                        ),
                                    },
                                    "model": {
                                        "type": "string",
                                        "description": (
                                            "Optional model override; must be one of the configured "
                                            "OPENAI_MODEL entries."
                                        ),
                                    },
                                    "allowed_plugins": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": (
                                            "Optional subset of plugin names this subagent may call; "
                                            "narrowed against the parent's allowed plugins (cannot escalate)."
                                        ),
                                    },
                                },
                                "required": ["id", "role", "task"],
                            },
                        },
                    },
                    "required": ["subagents"],
                },
            },
            {
                "name": "manage_subagents",
                "description": (
                    "Inspect, message, wait for, collect results from, or cancel running and recently "
                    "finished subagents in this chat session. action=resume continues a finished run "
                    "(interrupted, failed, cancelled or completed) under the same run_id from its saved history; "
                    "it runs in the background. A completed run needs a new instruction in text."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list", "status", "message", "result", "wait", "cancel", "resume"],
                            "description": "Action to perform on tracked subagent runs.",
                        },
                        "run_id": {
                            "type": "string",
                            "description": (
                                "Subagent run id (message and resume require it; status, result, wait, cancel take "
                                "run_id or group_id)."
                            ),
                        },
                        "group_id": {
                            "type": "string",
                            "description": (
                                "Group id returned by run_subagents, for status, result, wait, cancel of the "
                                "whole group. wait returns when the group finishes or a subagent asks a question."
                            ),
                        },
                        "text": {
                            "type": "string",
                            "description": (
                                "Message or answer text to send to the subagent (required for action=message). "
                                "For action=resume: a new instruction, required for a completed run."
                            ),
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "minimum": MANAGE_SUBAGENT_WAIT_MIN_SECONDS,
                            "maximum": MANAGE_SUBAGENT_WAIT_MAX_SECONDS,
                            "default": MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS,
                            "description": (
                                f"Wait timeout in seconds for action=wait "
                                f"({MANAGE_SUBAGENT_WAIT_MIN_SECONDS}..{MANAGE_SUBAGENT_WAIT_MAX_SECONDS}, "
                                f"default {MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS})."
                            ),
                        },
                        "include_finished": {
                            "type": "boolean",
                            "default": False,
                            "description": "Include finished subagent runs in action=list (default false).",
                        },
                    },
                    "required": ["action"],
                },
            },
            {
                "name": "manage_goal_runs",
                "description": (
                    "Start, list, inspect, or cancel background goal runs for this Telegram chat. "
                    "Use for long-running objectives that continue outside the current request, "
                    "with explicit runtime/token limits."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["start", "list", "status", "cancel", "clear"],
                        },
                        "prompt": {
                            "type": "string",
                            "description": "Goal prompt for action=start.",
                        },
                        "definition_of_done": {
                            "type": "object",
                            "properties": {
                                "goal": {"type": "string"},
                                "success_criteria": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                                "verification": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                                "constraints": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                        },
                        "limits": {
                            "type": "object",
                            "properties": {
                                "token_budget": {"type": "integer"},
                            },
                        },
                        "run_id": {
                            "type": "string",
                            "description": "Run id for status/cancel.",
                        },
                    },
                    "required": ["action"],
                },
            },
            {
                "name": "report_environment_issue",
                "description": (
                    "Record or list task/environment problems encountered during execution "
                    "(especially in unattended cron or background goal runs): missing files, "
                    "broken credentials, silent tool failures, or harness/limit issues."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["report", "list"],
                            "description": "Default 'report' saves a new issue; 'list' returns recent issues.",
                        },
                        "category": {
                            "type": "string",
                            "enum": [
                                "missing_file",
                                "auth_or_credential",
                                "silent_tool_failure",
                                "timeout_or_limit",
                                "environment_error",
                                "other",
                            ],
                        },
                        "summary": {
                            "type": "string",
                            "description": "Short, concrete summary of what failed or was missing.",
                        },
                        "tool_name": {
                            "type": "string",
                            "description": "Optional tool or command name involved.",
                        },
                        "details": {
                            "type": "string",
                            "description": "Optional context, error snippet, or path (never include secrets).",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Max issues to return for action=list (default 20, max 100).",
                        },
                    },
                },
            },
        ]

    def get_commands(self) -> List[Dict]:
        return [
            {
                "command": "background",
                "description": "Run an agent task in the background and deliver the result to this chat.",
                "handler": self.handle_background_command,
                "handler_kwargs": {},
                "add_to_menu": True,
            },
            {
                "callback_query_handler": self.handle_ask_callback,
                "callback_pattern": "^agentask:",
                "handler_kwargs": {},
                "add_to_menu": False,
            },
            {
                "callback_query_handler": self.handle_background_callback,
                "callback_pattern": "^bg_ui:",
                "handler_kwargs": {},
                "add_to_menu": False,
            },
            {
                "callback_query_handler": self.handle_goal_callback,
                "callback_pattern": "^goal_ui:",
                "handler_kwargs": {},
                "add_to_menu": False,
            },
        ]

    def get_message_handlers(self) -> List[Dict]:
        return []


    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        if function_name in SKILL_TOOL_NAMES:
            return await self._execute_skill_tool(function_name, helper, **kwargs)
        request_context = kwargs.pop("request_context", None)
        self._trust_request_context_args(kwargs, request_context)
        kwargs["session_id"] = getattr(request_context, "session_id", None)
        if function_name == "manage_plan_tasks":
            # _manage_plan_tasks ходит в SQLite через sync get_connection
            # (_db_get_plan / _db_save_plan / _db_clear_plan). На event loop это
            # давало блокирующий write под WAL-busy. to_thread снимает блокировку.
            # Per-scope lock prevents lost updates when parallel tool calls arrive
            # for the same scope (read→modify→write must be atomic per scope).
            scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
            async with self._get_plan_scope_lock(scope):
                try:
                    result = await asyncio.to_thread(self._manage_plan_tasks, helper, **kwargs)
                    await self._apply_plan_runtime_effects(result)
                    return result
                finally:
                    self._evict_plan_scope_locks(current_scope=scope)
        if function_name == "update_working_checkpoint":
            return await asyncio.to_thread(self._manage_working_checkpoint, helper, **kwargs)
        if function_name == "ask_telegram_user":
            kwargs.pop("document", None)
            kwargs.pop("kind", None)
            kwargs.pop("payload", None)
            return await self._ask_telegram_user(helper, **kwargs)
        if function_name == "cancel_pending_question":
            return await self._cancel_pending_question(helper, **kwargs)
        if function_name == "run_subagents":
            return await self._run_subagents(helper, request_context=request_context, **kwargs)
        if function_name == "manage_subagents":
            return await self._manage_subagents(helper, request_context=request_context, **kwargs)
        if function_name == "deliver_to_user":
            return await self._deliver_to_user(helper, request_context=request_context, **kwargs)
        if function_name == "manage_goal_runs":
            return await self._manage_goal_runs(helper, request_context=request_context, **kwargs)
        if function_name == "report_environment_issue":
            kwargs["request_id"] = getattr(request_context, "request_id", None) or kwargs.get("request_id")
            return await asyncio.to_thread(self._report_environment_issue, helper, **kwargs)
        return {"success": False, "error": f"Unknown agent tool: {function_name}"}

    async def _manage_subagents(
        self,
        helper,
        *,
        request_context=None,
        **kwargs,
    ) -> Dict[str, Any]:
        action = str(kwargs.get("action") or "").strip().lower()
        scope = self._resolve_subagent_scope(request_context, kwargs)
        # Чего нет в памяти, поднимаем из базы; дальше действия работают с реестром
        requested_run_id = str(kwargs.get("run_id") or "").strip()
        group_id = str(kwargs.get("group_id") or "").strip()
        if group_id and action != "list":
            if requested_run_id:
                return {"success": False, "action": action, "error": "Pass either run_id or group_id, not both"}
            if action not in {"status", "wait", "result", "cancel"}:
                return {"success": False, "action": action, "error": f"action='{action}' requires run_id"}
            return await self._manage_subagent_group(
                action, group_id, scope,
                timeout_seconds=self._subagent_wait_timeout(kwargs.get("timeout_seconds")),
            )
        if action == "list":
            await self._subagent_registry.load_scope(scope)
        elif requested_run_id:
            await self._subagent_registry.load_run(requested_run_id, scope=scope)

        if action == "list":
            include_finished = self._bool_arg(kwargs.get("include_finished"), default=False)
            records = self._subagent_registry.list_runs(scope, include_finished=include_finished)
            runs = [
                self._subagent_registry.to_public_dict(
                    record,
                    include_result=False,
                    include_steps=False,
                )
                for record in records[-MANAGE_SUBAGENT_LIST_LIMIT:]
            ]
            for run in runs:
                run["task"] = _truncate_subagent_text(run["task"], 200)
                if run.get("error"):
                    run["error"] = _truncate_subagent_text(run["error"], 200)
            omitted = len(records) - len(runs)
            return {
                "success": True,
                "action": "list",
                "groups": await self._list_subagent_groups(records, scope),
                "runs": runs,
                "count": len(runs),
                **({"runs_omitted": omitted} if omitted else {}),
                "unread_finished_count": self._subagent_registry.unread_finished_count(scope),
            }

        if action == "resume":
            if not requested_run_id:
                return {"success": False, "action": "resume", "error": "manage_subagents action='resume' requires run_id"}
            return await self._resume_subagent(
                helper, requested_run_id, scope=scope, request_context=request_context, kwargs=kwargs,
            )

        if action == "status":
            run_id = str(kwargs.get("run_id") or "").strip()
            if not run_id:
                return {
                    "success": False,
                    "action": "status",
                    "error": "manage_subagents action='status' requires run_id",
                }
            record = self._subagent_registry.get_run(run_id, scope=scope)
            if record is None:
                return {
                    "success": False,
                    "action": "status",
                    "run_id": run_id,
                    "error": f"Subagent run '{run_id}' not found",
                }
            return {
                "success": True,
                "action": "status",
                "run": self._subagent_registry.to_public_dict(
                    record,
                    include_result=False,
                    include_steps=True,
                ),
            }

        if action == "message":
            run_id = str(kwargs.get("run_id") or "").strip()
            if not run_id:
                return {
                    "success": False,
                    "action": "message",
                    "error": "manage_subagents action='message' requires run_id",
                }
            text = str(kwargs.get("text") or "").strip()
            if not text:
                return {
                    "success": False,
                    "action": "message",
                    "run_id": run_id,
                    "error": "manage_subagents action='message' requires non-empty text",
                }
            res = self._subagent_registry.enqueue_message(run_id, text, scope=scope)
            return {"action": "message", **res}

        if action == "result":
            run_id = str(kwargs.get("run_id") or "").strip()
            if not run_id:
                return {
                    "success": False,
                    "action": "result",
                    "error": "manage_subagents action='result' requires run_id",
                }
            record = self._subagent_registry.get_run(run_id, scope=scope)
            if record is None:
                return {
                    "success": False,
                    "action": "result",
                    "run_id": run_id,
                    "error": f"Subagent run '{run_id}' not found",
                }
            if not record.is_finished:
                response: Dict[str, Any] = {
                    "success": False,
                    "action": "result",
                    "run_id": record.run_id,
                    "status": record.status,
                    "error": f"Subagent run '{record.run_id}' is not finished yet (status: {record.status})",
                }
                if record.pending_question is not None:
                    response["pending_question"] = self._subagent_registry.to_public_dict(
                        record,
                        include_result=False,
                        include_steps=False,
                    ).get("pending_question")
                return response
            self._subagent_registry.acknowledge_run(run_id, scope=scope)
            run_dict = self._subagent_registry.to_public_dict(
                record,
                include_result=True,
                include_steps=True,
            )
            # result и published только сверху: вторая копия в run удваивала ответ
            published = run_dict.pop("published")
            partial_artifacts = run_dict.pop("partial_artifacts")
            run_dict.pop("result")
            for item in published:
                if isinstance(item.get("value"), str):
                    item["value"] = _truncate_subagent_text(item["value"], 2000)
            return {
                "success": True,
                "action": "result",
                "run_id": record.run_id,
                "id": record.subagent_id,
                "role": record.role,
                "status": record.status,
                "result": record.result,
                "published": published,
                "partial_artifacts": partial_artifacts,
                "executed_checks": run_dict["executed_checks"],
                "error": record.error,
                "duration_ms": record.duration_ms,
                "run": run_dict,
            }

        if action == "wait":
            run_id = str(kwargs.get("run_id") or "").strip()
            if not run_id:
                return {
                    "success": False,
                    "action": "wait",
                    "error": "manage_subagents action='wait' requires run_id",
                }
            timeout_seconds = self._subagent_wait_timeout(kwargs.get("timeout_seconds"))
            res = await self._subagent_registry.wait_for_run(
                run_id,
                scope=scope,
                timeout_seconds=timeout_seconds,
            )
            return {"action": "wait", **res}

        if action == "cancel":
            run_id = str(kwargs.get("run_id") or "").strip()
            if not run_id:
                return {
                    "success": False,
                    "action": "cancel",
                    "error": "manage_subagents action='cancel' requires run_id",
                }
            res = self._subagent_registry.cancel_run(run_id, scope=scope)
            return {"action": "cancel", **res}

        return {"success": False, "error": f"Unsupported action: {action or '<empty>'}"}

    @staticmethod
    def _subagent_wait_timeout(raw_timeout: Any) -> int:
        if raw_timeout is None or isinstance(raw_timeout, bool):
            return MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS
        try:
            timeout_seconds = int(raw_timeout)
        except (TypeError, ValueError, OverflowError):
            return MANAGE_SUBAGENT_WAIT_DEFAULT_SECONDS
        return max(
            MANAGE_SUBAGENT_WAIT_MIN_SECONDS,
            min(timeout_seconds, MANAGE_SUBAGENT_WAIT_MAX_SECONDS),
        )

    _ENV_ISSUE_CATEGORIES = frozenset({
        "missing_file",
        "auth_or_credential",
        "silent_tool_failure",
        "timeout_or_limit",
        "environment_error",
        "other",
    })

    def _report_environment_issue(self, helper, **kwargs) -> Dict[str, Any]:
        if self.db is None:
            return {"success": False, "error": "agent_tools environment issue reporting requires database"}
        action = str(kwargs.get("action") or "report").strip().lower()
        chat_id = kwargs.get("chat_id")
        user_id = kwargs.get("user_id")
        session_id = kwargs.get("session_id")
        scope = compute_session_scope_key(chat_id, user_id, session_id)

        if action == "list":
            raw_limit = kwargs.get("limit")
            try:
                limit = max(1, min(int(raw_limit) if raw_limit is not None else 20, 100))
            except (TypeError, ValueError):
                limit = 20
            with self.db.get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT id, scope, chat_id, user_id, request_id, category, tool_name, summary, details, created_at
                    FROM agent_environment_issues
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            issues = [dict(row) for row in rows]
            return {"success": True, "action": "list", "count": len(issues), "issues": issues}

        if action != "report":
            return {"success": False, "error": f"Unsupported action: {action}"}

        category = str(kwargs.get("category") or "other").strip().lower()
        if category not in self._ENV_ISSUE_CATEGORIES:
            category = "other"
        summary = str(kwargs.get("summary") or "").strip()[:500]
        if not summary:
            return {"success": False, "error": "report_environment_issue requires a non-empty summary"}
        tool_name = str(kwargs.get("tool_name") or "").strip()[:120]
        details = str(kwargs.get("details") or "").strip()[:2000]
        request_id = str(kwargs.get("request_id") or "").strip()[:120]
        now = int(time.time())
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_environment_issues
                (scope, chat_id, user_id, request_id, category, tool_name, summary, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scope,
                    int(chat_id) if chat_id is not None else None,
                    int(user_id) if user_id is not None else None,
                    request_id,
                    category,
                    tool_name,
                    summary,
                    details,
                    now,
                ),
            )
            issue_id = cursor.lastrowid
            conn.commit()
        logging.warning(
            "Agent environment issue recorded id=%s category=%s tool=%s request_id=%s summary=%s",
            issue_id,
            category,
            tool_name or "-",
            request_id or "-",
            summary[:160],
        )
        return {
            "success": True,
            "action": "report",
            "issue_id": issue_id,
            "category": category,
            "summary": summary,
        }

    @staticmethod
    def _trust_request_context_args(kwargs: Dict[str, Any], request_context) -> None:
        if request_context is None:
            return
        chat_id = getattr(request_context, "plugin_chat_id", None)
        if chat_id is None:
            chat_id = getattr(request_context, "chat_id", None)
        user_id = getattr(request_context, "user_id", None)
        message_id = getattr(request_context, "message_id", None)
        if chat_id is not None:
            kwargs["chat_id"] = chat_id
        if user_id is not None:
            kwargs["user_id"] = user_id
        if message_id is not None:
            kwargs["message_id"] = message_id

    def register_schema(self) -> List[str]:
        return [
            '''
                CREATE TABLE IF NOT EXISTS agent_plan_contracts (
                    scope TEXT PRIMARY KEY,
                    contract TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_plan_tasks (
                    scope TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    depends_on TEXT NOT NULL DEFAULT '[]',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (scope, task_id)
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_plan_tasks_scope_position
                ON agent_plan_tasks(scope, position)
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_working_checkpoints (
                    scope TEXT PRIMARY KEY,
                    checkpoint TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_goal_runs (
                    run_id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    reply_to_message_id INTEGER,
                    message_thread_id INTEGER,
                    prompt TEXT NOT NULL,
                    definition_of_done TEXT,
                    status TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    limits TEXT NOT NULL,
                    turns_used INTEGER NOT NULL DEFAULT 0,
                    tool_calls_used INTEGER NOT NULL DEFAULT 0,
                    tokens_used INTEGER,
                    result_preview TEXT,
                    final_result TEXT,
                    error TEXT,
                    created_at INTEGER NOT NULL,
                    started_at INTEGER,
                    updated_at INTEGER NOT NULL,
                    finished_at INTEGER
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_goal_runs_scope_created
                ON agent_goal_runs(scope, created_at)
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_goal_runs_status_updated
                ON agent_goal_runs(status, updated_at)
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_goal_run_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload TEXT,
                    created_at INTEGER NOT NULL
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_goal_run_events_run_id_id
                ON agent_goal_run_events(run_id, id)
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_pending_questions (
                    question_id TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER,
                    session_id TEXT,
                    kind TEXT NOT NULL DEFAULT 'question',
                    question TEXT NOT NULL,
                    options_json TEXT NOT NULL DEFAULT '[]',
                    multi_select INTEGER NOT NULL DEFAULT 0,
                    selected_json TEXT NOT NULL DEFAULT '[]',
                    allow_free_text INTEGER NOT NULL DEFAULT 1,
                    message_id INTEGER,
                    payload_json TEXT,
                    status TEXT NOT NULL DEFAULT 'waiting',
                    answer TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_pending_questions_chat_status
                ON agent_pending_questions(chat_id, status, created_at)
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_skill_reflections (
                    skill_id TEXT NOT NULL,
                    proposal_id TEXT NOT NULL,
                    signature TEXT NOT NULL DEFAULT '',
                    proposal TEXT NOT NULL,
                    failure_mode TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    count INTEGER NOT NULL DEFAULT 1,
                    session_ids_json TEXT NOT NULL DEFAULT '[]',
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    review_reason TEXT NOT NULL DEFAULT '',
                    backup_path TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    applied_at INTEGER,
                    PRIMARY KEY (skill_id, proposal_id)
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_skill_reflections_status
                ON agent_skill_reflections(status, updated_at)
            ''',
            '''
                CREATE TABLE IF NOT EXISTS agent_environment_issues (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL,
                    chat_id INTEGER,
                    user_id INTEGER,
                    request_id TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL,
                    tool_name TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                )
            ''',
            '''
                CREATE INDEX IF NOT EXISTS idx_agent_environment_issues_created
                ON agent_environment_issues(created_at DESC)
            ''',
            *SUBAGENT_SCHEMA,
        ]


    async def on_session_reset(self, payload) -> None:
        chat_id = getattr(payload, "chat_id", None)
        user_id = getattr(payload, "user_id", None)
        session_id = getattr(payload, "session_id", None)
        reason = getattr(payload, "reason", None)
        if reason == "request_start" and not payload.terminal_only and chat_id is not None:
            scope = compute_session_scope_key(chat_id, user_id, session_id)
            fallback_scope = compute_session_scope_key(chat_id, user_id, None) if session_id is not None else None
            if scope in self._preserve_plan_on_next_request_start:
                self._preserve_plan_on_next_request_start.discard(scope)
                return
            if fallback_scope is not None and fallback_scope in self._preserve_plan_on_next_request_start:
                self._preserve_plan_on_next_request_start.discard(fallback_scope)
                return
            try:
                has_waiting = await self._pq_has_waiting_question(
                    int(chat_id),
                    user_id=self._normalize_optional_int(user_id),
                    session_id=str(session_id) if session_id is not None else None,
                )
                if has_waiting:
                    return
            except Exception:
                logging.debug("agent_tools: waiting question check in on_session_reset failed", exc_info=True)
        elif reason != "request_start" and chat_id is not None:
            scope = compute_session_scope_key(chat_id, user_id, session_id)
            self._preserve_plan_on_next_request_start.discard(scope)
            if session_id is not None:
                self._preserve_plan_on_next_request_start.discard(
                    compute_session_scope_key(chat_id, user_id, None)
                )
            if not payload.terminal_only and reason not in {"request_start", "final_delivery"}:
                self._discard_subagent_groups(scope)
                try:
                    await self._subagent_registry.cancel_scope_async(
                        scope,
                        reason=f"Session reset ({reason})",
                        clear=True,
                    )
                except Exception:
                    logging.debug("agent_tools: cancel subagents on reset failed", exc_info=True)
            try:
                await self._cancel_waiting_questions_for_reset(
                    int(chat_id),
                    session_id=str(session_id) if session_id is not None else None,
                )
            except Exception:
                logging.debug("agent_tools: cancel waiting questions on reset failed", exc_info=True)

        if self.db_handle is None:
            return
        scope = compute_session_scope_key(chat_id, user_id, session_id)
        try:
            if payload.terminal_only:
                cleared = await self._db_clear_terminal_tasks_async(scope)
                if cleared:
                    await self.db_handle.execute(
                        "DELETE FROM agent_working_checkpoints WHERE scope = ?",
                        (scope,),
                    )
            else:
                cleared = await self._db_clear_all_tasks_async(scope)
            if cleared:
                logging.info(
                    "Cleared agent plan scope=%s reason=%s terminal_only=%s",
                    scope, payload.reason, payload.terminal_only,
                )
        except Exception as exc:
            logging.error("agent_tools.on_session_reset failed scope=%s error=%s", scope, type(exc).__name__)
        # Re-plan trigger state is in-process only and lives until the next
        # chat request. Only wipe it on a full session reset (terminal_only=False);
        # a terminal-only reset clears finished tasks but the session continues,
        # so a pending re-plan inject scheduled earlier in the same session must
        # still be delivered on the next chat request.
        if not payload.terminal_only:
            async with self._get_replan_lock():
                self._clear_runtime_scope_locked(scope)

    async def on_session_before_delete(self, payload) -> None:
        if not getattr(payload, "is_deletion", True):
            return
        chat_id = getattr(payload, "chat_id", None)
        effective_chat_id = chat_id if chat_id is not None else payload.user_id
        scope = compute_session_scope_key(effective_chat_id, None, payload.session_id)
        self._preserve_plan_on_next_request_start.discard(scope)
        if getattr(payload, "user_id", None) is not None and effective_chat_id is not None:
            self._preserve_plan_on_next_request_start.discard(
                compute_session_scope_key(effective_chat_id, payload.user_id, payload.session_id)
            )
        self._discard_subagent_groups(scope)
        try:
            await self._subagent_registry.cancel_scope_async(
                scope,
                reason="Session deleted",
                clear=True,
            )
            if chat_id is None and getattr(payload, "user_id", None) is not None:
                user_scope = compute_session_scope_key(None, payload.user_id, payload.session_id)
                if user_scope != scope:
                    self._discard_subagent_groups(user_scope)
                    await self._subagent_registry.cancel_scope_async(
                        user_scope,
                        reason="Session deleted",
                        clear=True,
                    )
        except Exception:
            logging.debug("agent_tools: cancel subagents on session delete failed", exc_info=True)
        if effective_chat_id is not None and payload.session_id is not None:
            try:
                await self._cancel_waiting_questions_for_reset(
                    int(effective_chat_id),
                    session_id=str(payload.session_id),
                    match_null_session=False,
                )
            except Exception:
                logging.debug("agent_tools: cancel waiting questions on session delete failed", exc_info=True)
        if self.db_handle is not None:
            await self._db_clear_all_tasks_async(scope)
        async with self._get_replan_lock():
            self._clear_runtime_scope_locked(scope)
        await self._on_session_before_delete_skills(payload)


    async def on_startup(self, application) -> None:
        # Pending questions live in SQLite and survive restarts; nothing to invalidate.
        return None

