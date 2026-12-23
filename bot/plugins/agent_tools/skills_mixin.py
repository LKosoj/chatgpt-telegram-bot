from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List

import yaml

from ...chat_response_utils import late_system_message
from ...utils import compute_session_scope_key
from ...user_settings import USER_DISABLED_PLUGINS_SETTING, USER_DISABLED_SKILLS_SETTING, get_user_settings, normalize_string_list
from ..background import BackgroundTask
from .skills_registry import TRUE_VALUES
from .skills_storage import SKILLS_REFLECTION_RETRY_INTERVAL_SECONDS, SKILLS_WORKDIR_CLEANUP_INTERVAL_SECONDS


logger = logging.getLogger("bot.plugins.agent_tools")

SCRIPT_TOOL_NAMES = {"run_skill_script"}
CREATE_TOOL_NAMES = {"create_skill"}
SKILL_TOOL_NAMES = frozenset({
    "list_skills",
    "get_skill",
    "get_skill_reference",
    "get_skill_resource",
    "create_skill",
    "activate_skill",
    "get_skill_status",
    "list_active_skills",
    "update_skill_progress",
    "run_skill_script",
    "run_skill_agent",
    "record_skill_reflection",
    "deactivate_skill",
})


def _dynamic_insert_index(messages: List[Dict[str, Any]]) -> int:
    """Index for a per-turn dynamic system message: right before the trailing user
    message, or at the very end when something else (assistant/tool messages from an
    in-progress tool round) already follows the last user turn."""
    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
        return len(messages) - 1
    return len(messages)


class _SkillsMixin:
    """
    Mixin exposing local Codex-style skills as tools on AgentToolsPlugin.
    """

    # Предоставляют класс плагина и другие его части:
    _activate_skill: Any
    _ask_telegram_user: Any
    _audit: Any
    _cleanup_scope_workdirs: Any
    _deactivate_skill: Any
    _get_skill: Any
    _get_skill_reference: Any
    _get_skill_resource: Any
    _get_skill_status: Any
    _list_active_skills: Any
    _list_skills: Any
    _load_reflections: Any
    _load_state: Any
    _log_available_skills: Any
    _record_skill_reflection_async: Any
    _reflection_retry_tick: Any
    _resolve_skill_id: Any
    _run_skill_agent: Any
    _run_skill_script: Any
    _save_state: Any
    _scan_skills: Any
    _update_skill_progress: Any
    _workdir_cleanup_tick: Any
    initialize: Any
    plugin_id: Any

    SKILLS_AGENT_MODE_KEY = "skills_agent"

    def _init_skills_fields(self) -> None:
        self.skills_dir: Path | None = None
        self.state_file: Path | None = None
        self.reflections_file: Path | None = None
        self.workdir_root: Path | None = None
        self.audit_file: Path | None = None
        self.available_skills: Dict[str, Dict[str, Any]] = {}
        self.active_skills: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.skill_reflections: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.allow_scripts = False
        self.allow_installs = False
        self.script_admin_ids: set[int] = set()
        self.script_admin_all = False
        self.install_admin_ids: set[int] = set()
        self.install_admin_all = False
        self.output_max_chars = 12000
        self.interim_after_seconds = 20
        self.workdir_ttl_days = 7
        self.audit_max_bytes = 5_000_000
        self.audit_backup_count = 2
        self._skills_initialized = False
        self._state_lock = threading.RLock()
        self._reflection_lock = threading.RLock()
        self._reflections_db_loaded: bool = False
        self._reflections_load_lock: asyncio.Lock | None = None
        self._reviewing_reflections: set[tuple[str, str]] = set()
        self._audit_lock = threading.Lock()
        self._scan_cache: tuple[tuple, Dict[str, Dict[str, Any]]] | None = None

    def _initialize_skills(self, storage_root: str | None = None) -> None:
        storage_path = Path(storage_root).resolve() if storage_root else Path.cwd().resolve()
        skills_dir = os.getenv("SKILLS_DIR")
        self.skills_dir = Path(skills_dir).expanduser().resolve() if skills_dir else storage_path / "skills"
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        self.state_file = storage_path / "skills_state.json"
        self.reflections_file = storage_path / "skill_reflections.json"
        workdir_env = os.getenv("SKILLS_WORKDIR")
        self.workdir_root = (
            Path(workdir_env).expanduser().resolve()
            if workdir_env
            else storage_path / "skill_workdir"
        )
        self.workdir_root.mkdir(parents=True, exist_ok=True)
        self.audit_file = storage_path / "skills_audit.jsonl"
        self.allow_scripts = self._env_flag("SKILLS_ALLOW_SCRIPTS", default=False)
        self.output_max_chars = self._env_int("SKILLS_SCRIPT_OUTPUT_MAX_CHARS", default=12000, minimum=1000)
        self.interim_after_seconds = self._env_int(
            "SKILLS_SCRIPT_INTERIM_AFTER_SECONDS", default=20, minimum=5
        )
        self.workdir_ttl_days = self._env_int("SKILLS_WORKDIR_TTL_DAYS", default=7, minimum=1)
        self.audit_max_bytes = self._env_int("SKILLS_AUDIT_MAX_BYTES", default=5_000_000, minimum=1)
        self.audit_backup_count = self._env_int("SKILLS_AUDIT_BACKUP_COUNT", default=2, minimum=0)
        self.script_admin_ids, self.script_admin_all = self._parse_admin_ids(
            os.getenv("SKILLS_SCRIPT_ADMIN_USER_IDS", "*"),
            env_name="SKILLS_SCRIPT_ADMIN_USER_IDS",
        )
        self.allow_installs = self._env_flag("SKILLS_ALLOW_INSTALLS", default=True)
        self.install_admin_ids, self.install_admin_all = self._parse_admin_ids(
            os.getenv("SKILLS_INSTALL_ADMIN_USER_IDS", "*"),
            env_name="SKILLS_INSTALL_ADMIN_USER_IDS",
        )
        self._skills_initialized = True

        self.available_skills = self._scan_skills()
        self._log_available_skills()
        self._load_state()
        self._load_reflections()

    def _get_skill_background_tasks(self) -> List[BackgroundTask]:
        return [
            BackgroundTask(
                name="workdir_cleanup",
                interval_seconds=SKILLS_WORKDIR_CLEANUP_INTERVAL_SECONDS,
                coroutine_factory=self._workdir_cleanup_tick,
            ),
            BackgroundTask(
                name="reflection_retry",
                interval_seconds=SKILLS_REFLECTION_RETRY_INTERVAL_SECONDS,
                coroutine_factory=self._reflection_retry_tick,
            ),
        ]

    async def contribute_prompt_fragment(self, slot: str, payload: Any) -> Any | None:
        if slot != "auto_mode_priority":
            return None
        if not self.available_skills:
            return None
        disabled_skills = self._disabled_skills_for_user(
            getattr(self, "openai", None),
            getattr(payload, "user_id", None),
        )
        summary_lines: List[str] = []
        for skill_id, info in self.available_skills.items():
            if skill_id in disabled_skills:
                continue
            desc = (info.get("description") or "").strip().replace("\n", " ")
            if len(desc) > 120:
                desc = desc[:120].rstrip() + "..."
            summary_lines.append(f"{skill_id}: {desc}" if desc else skill_id)
        if not summary_lines:
            return None
        joined = "\n".join(f"- {line}" for line in summary_lines)
        direct_match_block = self._auto_mode_direct_match_block(
            getattr(payload, "query", ""),
            disabled_skills,
        )
        return (
            "ПРИОРИТЕТНОЕ ПРАВИЛО (применяется ПЕРВЫМ, до всех остальных правил):\n"
            "Выбирай skills_agent, когда пользователь явно просит применить skill или "
            "его инструкции существенно нужны для выполнения задачи. Одного совпадения "
            "темы или формата недостаточно: для простого запроса выбирай подходящий простой режим.\n\n"
            "Установленные локальные skills (id: description):\n"
            f"{joined}\n\n"
            f"{direct_match_block}"
            "Если ни один skill из списка по семантике не подходит к задаче — переходи к остальным правилам ниже."
        )

    async def _on_before_chat_request_skills(
        self,
        messages: List[Dict[str, Any]],
        payload: Any,
    ) -> List[Dict[str, Any]] | None:
        """Inject a skills catalog as a system message when the active chat mode is skills_agent.

        Catalog content:
        - All available local skills (id + short description), filtered by per-user disabled list.
        - For skills active in the current scope: their entrypoint scripts with absolute paths,
          so the model can call agent_tools.run_skill_script (or fall back to terminal) without guessing.
        """
        if not messages:
            return None
        first_system = next(
            (msg for msg in messages if isinstance(msg, dict) and msg.get("role") == "system"),
            None,
        )
        if first_system is None:
            return None
        if not self._is_skills_agent_mode(first_system):
            return None
        if not self.available_skills:
            return None

        chat_id = getattr(payload, "chat_id", None)
        user_id = getattr(payload, "user_id", None)
        if self._skills_disabled_by_legacy_plugin_id(getattr(self, "openai", None), user_id):
            return None
        disabled_skills = self._disabled_skills_for_user(getattr(self, "openai", None), user_id)
        scope = compute_session_scope_key(chat_id, user_id, getattr(payload, "session_id", None)) if chat_id is not None else None
        active_scope_state = self.active_skills.get(scope, {}) if scope is not None else {}

        static_text = self._build_static_skills_catalog(disabled_skills)
        active_text = self._build_active_skills_catalog(active_scope_state)
        if not static_text and not active_text:
            return None

        new_messages = list(messages)
        insert_at = 0
        for msg in new_messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                insert_at += 1
            else:
                break
        if static_text:
            new_messages.insert(insert_at, {"role": "system", "content": static_text})
        if active_text:
            new_messages.insert(_dynamic_insert_index(new_messages), late_system_message(active_text))
        return new_messages

    async def _on_session_before_delete_skills(self, payload) -> None:
        if not getattr(payload, "is_deletion", True):
            return
        chat_id = getattr(payload, "chat_id", None)
        scope = compute_session_scope_key(chat_id, getattr(payload, "user_id", None), payload.session_id)
        with self._state_lock:
            if self.active_skills.pop(scope, None) is not None:
                self._save_state()
        await asyncio.to_thread(self._cleanup_scope_workdirs, scope)

    def _is_skills_agent_mode(self, system_message: Dict[str, Any]) -> bool:
        mode_key = system_message.get("mode_key")
        if mode_key:
            return str(mode_key).strip().lower() == self.SKILLS_AGENT_MODE_KEY
        registry = getattr(getattr(self, "openai", None), "chat_modes_registry", None)
        if registry is None:
            return False
        get_by_key = getattr(registry, "get_mode_by_key", None)
        resolver = getattr(registry, "get_mode_by_system_prompt", None)
        if not callable(get_by_key) or not callable(resolver):
            return False
        try:
            target = get_by_key(self.SKILLS_AGENT_MODE_KEY)
            resolved = resolver(system_message.get("content", ""))
        except Exception:  # noqa: BLE001
            return False
        return target is not None and resolved is target

    def _build_static_skills_catalog(self, disabled_skills: set[str]) -> str:
        catalog_lines: List[str] = []
        for skill_id, info in self.available_skills.items():
            if skill_id in disabled_skills:
                continue
            desc = (info.get("description") or "").strip().replace("\n", " ")
            if len(desc) > 240:
                desc = desc[:240].rstrip() + "..."
            catalog_lines.append(f"- {skill_id}: {desc}" if desc else f"- {skill_id}")
        if not catalog_lines:
            return ""
        return "\n\n".join([
            "Доступные локальные skills (id: description). Читайте через "
            "agent_tools.get_skill, после создания плана активируйте через "
            "agent_tools.activate_skill:",
            "\n".join(catalog_lines),
        ])

    def _build_active_skills_catalog(self, active_scope_state: Dict[str, Any]) -> str:
        active_lines: List[str] = []
        for skill_id in sorted(active_scope_state.keys()):
            info = self.available_skills.get(skill_id)
            if not info:
                continue
            scripts = info.get("scripts") or []
            if not scripts:
                continue
            skill_root = Path(info.get("path") or "")
            scripts_dir = skill_root / "scripts"
            active_lines.append(f"{skill_id}:")
            for script_name in scripts:
                abs_path = (scripts_dir / script_name).as_posix()
                active_lines.append(f"  - {script_name}  →  {abs_path}")
        if not active_lines:
            return ""
        if self.allow_scripts:
            header = (
                "Активные skills в этой сессии и их scripts. Запускайте через "
                "agent_tools.run_skill_script(skill_name=..., script_name=...); абсолютные "
                "пути даны как fallback на случай, если требуется terminal.terminal:"
            )
        else:
            header = (
                "Активные skills в этой сессии и их scripts (инструмент "
                "agent_tools.run_skill_script отключён; при необходимости используйте "
                "terminal.terminal с указанными абсолютными путями):"
            )
        return "\n\n".join([
            header,
            "\n".join(active_lines),
        ])

    def _auto_mode_direct_match_block(self, query: Any, disabled_skills: set[str]) -> str:
        query_text = str(query or "").lower()
        query_terms = self._auto_mode_terms(query_text)
        if not query_terms:
            return ""

        matches: List[str] = []
        for skill_id, info in self.available_skills.items():
            if skill_id in disabled_skills:
                continue
            skill_text = " ".join(
                str(value or "")
                for value in (
                    skill_id,
                    info.get("name"),
                    info.get("description"),
                )
            ).lower()
            skill_terms = self._auto_mode_terms(skill_text)
            shared = sorted(query_terms & skill_terms)
            if not self._auto_mode_has_direct_match(skill_id, info, shared):
                continue
            matches.append(f"- {skill_id}: совпали термины {', '.join(shared[:5])}")
            if len(matches) >= 5:
                break

        if not matches:
            return ""
        return (
            "Возможные совпадения с локальными skills; оцени, нужны ли их инструкции:\n"
            f"{chr(10).join(matches)}\n\n"
        )

    @staticmethod
    def _auto_mode_has_direct_match(skill_id: str, info: Dict[str, Any], shared_terms: List[str]) -> bool:
        if len(shared_terms) >= 2:
            return True

        if not shared_terms:
            return False

        term = shared_terms[0]
        skill_name = str(info.get("name") or "").lower()
        explicit_terms = {str(skill_id or "").lower(), skill_name}
        file_format_terms = {"pptx", "docx", "xlsx", "csv", "pdf", "mpp", "mp3", "mp4", "json"}
        return term in explicit_terms or term in file_format_terms

    @staticmethod
    def _auto_mode_terms(text: str) -> set[str]:
        terms = set(re.findall(r"[a-zа-яё0-9][a-zа-яё0-9_.-]{2,}", text.lower()))
        stop_words = {
            "and", "the", "with", "for", "from", "into", "style", "create", "read", "edit",
            "use", "using", "any", "all", "или", "для", "как", "что", "мне", "это", "этот",
            "создай", "сделай", "отправь", "стиль",
        }
        return {term for term in terms if term not in stop_words}

    def _get_skill_specs(self) -> List[Dict]:
        specs = [
            {
                "name": "list_skills",
                "description": (
                    "List local skills installed in SKILLS_DIR with their ids, names, and short descriptions. "
                    "Use the short catalog already provided when it is current. Call when the user asks "
                    "for a list or an up-to-date list from disk is needed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "refresh": {
                            "type": "boolean",
                            "description": "Whether to rescan the skills directory before listing. Defaults to true.",
                            "default": True,
                        }
                    },
                },
            },
            {
                "name": "get_skill",
                "description": (
                    "Return the full SKILL.md instruction body and metadata (path, scripts, agents, "
                    "references, resources) for one local skill. Call before activating a skill or before "
                    "fetching its reference/resource files, to read the workflow and discover available paths."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        }
                    },
                    "required": ["skill_name"],
                },
            },
            {
                "name": "get_skill_reference",
                "description": (
                    "Return the contents of one markdown reference file belonging to a skill, such as "
                    "references/*.md or META-SKILLS/_shared/*.md. Call when the active skill workflow "
                    "instructs you to consult a specific reference path returned by get_skill."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "reference_path": {
                            "type": "string",
                            "description": "Reference path returned by agent_tools.get_skill.",
                        },
                    },
                    "required": ["skill_name", "reference_path"],
                },
            },
            {
                "name": "get_skill_resource",
                "description": (
                    "Return the contents of one non-markdown resource file belonging to a skill, such as "
                    "templates/*.txt or assets/*.png (binary payloads come back base64-encoded). Call when "
                    "the skill workflow requires a specific resource path returned by get_skill."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "resource_path": {
                            "type": "string",
                            "description": "Resource path returned by agent_tools.get_skill.",
                        },
                    },
                    "required": ["skill_name", "resource_path"],
                },
            },
            {
                "name": "create_skill",
                "description": (
                    "Create a new local skill directory under SKILLS_DIR with a generated SKILL.md. "
                    "Call when the user explicitly asks to author a fresh skill. Not for copying "
                    "third-party skills. Telegram requests approval. Gated by SKILLS_ALLOW_INSTALLS "
                    "and the SKILLS_INSTALL_ADMIN_USER_IDS allow-list."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Target skill path under SKILLS_DIR, for example writing/reviewer.",
                        },
                        "name": {
                            "type": "string",
                            "description": "Optional display name stored in SKILL.md frontmatter.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Optional short description stored in SKILL.md frontmatter.",
                        },
                        "instructions": {
                            "type": "string",
                            "description": "Markdown instruction body for SKILL.md.",
                        },
                        "confirmed": {
                            "type": "boolean",
                            "description": "Compatibility field; Telegram approval is still required.",
                        },
                    },
                    "required": ["skill_name", "instructions"],
                },
            },
            {
                "name": "activate_skill",
                "description": (
                    "Activate a skill for the current Telegram chat/user and persist its initial task "
                    "context so the workflow steps can be tracked. Call after get_skill has shown the "
                    "skill is appropriate for the user's task and you intend to follow its instructions."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "initial_context": {
                            "type": "string",
                            "description": "Task context as plain text or a JSON object string.",
                        },
                        "include_instructions": {
                            "type": "boolean",
                            "description": "Set to false only after get_skill returned this skill's instructions in the current context. Defaults to true.",
                            "default": True,
                        },
                    },
                    "required": ["skill_name"],
                },
            },
            {
                "name": "get_skill_status",
                "description": (
                    "Return the stored progress, current step, and context for an active skill in this "
                    "Telegram chat/user scope. Call to resume work mid-workflow or to inspect what an "
                    "active skill recorded last."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Optional skill directory id or metadata name.",
                        }
                    },
                },
            },
            {
                "name": "list_active_skills",
                "description": (
                    "List the skills currently active for this Telegram chat/user as a compact summary "
                    "without internal context payloads. Call to check whether a workflow is already "
                    "running before activating another or before deciding to deactivate one."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "update_skill_progress",
                "description": (
                    "Record the active skill's current step number and merge new JSON or plain-text "
                    "context into its stored state. Call after completing each step of the skill "
                    "workflow so progress is preserved across turns."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "step": {
                            "type": "integer",
                            "description": "Current step number from the skill workflow.",
                        },
                        "context_update": {
                            "type": "string",
                            "description": "Progress update as plain text or a JSON object string.",
                        },
                    },
                    "required": ["skill_name", "step"],
                },
            },
            {
                "name": "run_skill_script",
                "description": (
                    "Run one allowed entrypoint script from an active skill's scripts directory with "
                    "optional CLI arguments and return its stdout/stderr. Call when the skill's workflow "
                    "explicitly directs you to execute that script (path must come from get_skill). Gated "
                    "by SKILLS_ALLOW_SCRIPTS; SKILLS_SCRIPT_ADMIN_USER_IDS (default '*' — everyone) may "
                    "narrow execution to a user-id allow-list."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "script_name": {
                            "type": "string",
                            "description": "Script path returned by the skill metadata, relative to the skill scripts directory.",
                        },
                        "args_json": {
                            "type": "string",
                            "description": (
                                "Optional JSON array of CLI args, JSON object converted to --key value, "
                                "or plain text passed as one argument."
                            ),
                        },
                    },
                    "required": ["skill_name", "script_name"],
                },
            },
            {
                "name": "run_skill_agent",
                "description": (
                    "Run a tool-capable subagent declared by an active skill's agents/*.yaml profile, "
                    "using the skill's stored context as the subtask brief. Call when that specialist "
                    "profile fits the subtask better than inline work; store the brief first via "
                    "activate_skill or update_skill_progress. Fails if the subagent runtime is "
                    "unavailable in the current chat mode."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "agent_name": {
                            "type": "string",
                            "description": "Agent id from the skill's agents directory, for example openai.",
                        },
                        "context_ref": {
                            "type": "string",
                            "description": (
                                "Optional dot-separated key path inside the active skill context to use "
                                "as the subtask brief, for example planning or delegation.deck_generator."
                            ),
                        },
                        "max_rounds": {
                            "type": "integer",
                            "description": "Optional subagent tool-call rounds budget.",
                        },
                        "model": {
                            "type": "string",
                            "description": "Optional subagent model override. Validated against the active runtime.",
                        },
                        "temperature": {
                            "type": "number",
                            "description": "Optional subagent temperature.",
                        },
                        "expected_output": {
                            "type": "string",
                            "description": "Optional expected output format or required sections for the skill agent.",
                        },
                        "background": {
                            "type": "boolean",
                            "description": (
                                "When true, schedule the skill agent in the background and return immediately; "
                                "only for non-user-facing background work."
                            ),
                            "default": False,
                        },
                    },
                    "required": ["skill_name", "agent_name"],
                },
            },
            {
                "name": "record_skill_reflection",
                "description": (
                    "Log one concise reflection proposal after a skill run failed or produced wrong output. "
                    "Proposals are persisted in SQLite, grouped by failure signature, checked by safety "
                    "filters and an automated reviewer model, and promoted into SKILL.md's Learned "
                    "Clarifications when approved (with backup). Call only after a real failure where a "
                    "missing or unclear instruction would have prevented the mistake."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        },
                        "proposal": {
                            "type": "string",
                            "description": "One concise instruction that should be added to SKILL.md.",
                        },
                        "signature": {
                            "type": "string",
                            "description": "Optional short canonical failure signature for grouping (e.g. 'hardcoded-script-path' or 'subagent-limit-no-handoff').",
                        },
                        "failure_mode": {
                            "type": "string",
                            "description": "Optional short description of the failure that motivated this proposal.",
                        },
                        "evidence": {
                            "type": "string",
                            "description": "Optional short evidence from the failed run.",
                        },
                    },
                    "required": ["skill_name", "proposal"],
                },
            },
            {
                "name": "deactivate_skill",
                "description": (
                    "Mark an active skill as completed and free its stored chat/user state. Call mid-"
                    "conversation only when the workflow is finished and you want to stop tracking it; "
                    "active skills are released automatically when the agent loop ends, so explicit "
                    "deactivation is only needed before that."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Skill directory id or metadata name.",
                        }
                    },
                    "required": ["skill_name"],
                },
            },
        ]
        if not self._skills_initialized:
            return specs
        hidden: set[str] = set()
        if not self.allow_scripts:
            hidden.update(SCRIPT_TOOL_NAMES)
        if not self.allow_installs:
            hidden.update(CREATE_TOOL_NAMES)
        if not hidden:
            return specs
        return [spec for spec in specs if spec.get("name") not in hidden]

    async def _execute_skill_tool(self, function_name: str, helper, **kwargs) -> Dict:
        self._ensure_ready()
        request_context = kwargs.pop("request_context", None)
        kwargs["session_id"] = getattr(request_context, "session_id", None)
        user_id = kwargs.get("user_id")
        if self._skills_disabled_by_legacy_plugin_id(helper, user_id):
            return {"success": False, "error": "Skills are disabled in your user settings."}
        disabled_skills = self._disabled_skills_for_user(helper, user_id)
        if function_name == "list_skills":
            return self._list_skills(
                refresh=self._skill_bool_arg(kwargs.get("refresh"), default=True),
                disabled_skills=disabled_skills,
            )
        if function_name == "get_skill":
            skill_name = str(kwargs.get("skill_name") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            return self._get_skill(skill_name)
        if function_name == "get_skill_reference":
            skill_name = str(kwargs.get("skill_name") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            return self._get_skill_reference(skill_name, str(kwargs.get("reference_path") or ""))
        if function_name == "get_skill_resource":
            skill_name = str(kwargs.get("skill_name") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            return self._get_skill_resource(skill_name, str(kwargs.get("resource_path") or ""))
        if function_name == "create_skill":
            if not self.allow_installs:
                return {"success": False, "error": "Skill creation is disabled by SKILLS_ALLOW_INSTALLS=false."}
            if request_context is None or request_context.user_id is None or request_context.chat_id is None:
                return {"success": False, "error": "Telegram user confirmation is required."}
            if not self._is_install_admin(request_context.user_id):
                return {"success": False, "error": "Skill creation is restricted by the SKILLS_INSTALL_ADMIN_USER_IDS user allow-list."}
            target, error = self._normalize_skill_target_name(str(kwargs.get("skill_name") or ""))
            if error:
                return {"success": False, "error": error}
            body = str(kwargs.get("instructions") or "").strip()
            if not body:
                return {"success": False, "error": "instructions must be a non-empty markdown string"}
            target_path = (self._ensure_paths() / target).resolve()
            if target_path.exists():
                return {"success": False, "skill": target, "error": f"Skill '{target}' already exists in SKILLS_DIR.", "path": str(target_path)}
            display_name = str(kwargs.get("name") or "").strip() or target.rsplit("/", 1)[-1]
            description = str(kwargs.get("description") or "").strip()
            details = (f"skill_name: {target}\nname: {display_name}\n"
                       f"description: {description}\ninstructions: {body}")
            op_kwargs = {
                "skill_name": target,
                "name": kwargs.get("name"),
                "description": kwargs.get("description"),
                "instructions": body,
                "chat_id": request_context.plugin_chat_id,
                "user_id": request_context.user_id,
                "session_id": getattr(request_context, "session_id", None),
            }
            question = f"Подтвердите {function_name}:\n{details}"
            document = None
            if len(question.encode('utf-16-le')) // 2 > 4000:
                document = question.encode("utf-8")
                question = f"Подтвердите {function_name}. Полные параметры операции приложены файлом."
            return await self._ask_telegram_user(
                helper,
                chat_id=request_context.plugin_chat_id,
                user_id=request_context.user_id,
                session_id=getattr(request_context, "session_id", None),
                question=question,
                options=["Разрешить", "Отказать"],
                allow_free_text=False,
                document=document,
                kind="skill_confirm",
                payload={
                    "plugin": self.plugin_id,
                    "function_name": function_name,
                    "kwargs": op_kwargs,
                },
            )
        if function_name == "activate_skill":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            initial_context = call_kwargs.pop("initial_context", None)
            include_instructions = self._skill_bool_arg(call_kwargs.pop("include_instructions", None), default=True)
            return self._activate_skill(
                skill_name,
                initial_context,
                include_instructions=include_instructions,
                **call_kwargs,
            )
        if function_name == "get_skill_status":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills) if skill_name else None
            if disabled_error:
                return disabled_error
            return self._get_skill_status(skill_name, disabled_skills=disabled_skills, **call_kwargs)
        if function_name == "list_active_skills":
            return self._list_active_skills(disabled_skills=disabled_skills, **kwargs)
        if function_name == "update_skill_progress":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            step = int(call_kwargs.pop("step", 0) or 0)
            context_update = call_kwargs.pop("context_update", None)
            return self._update_skill_progress(
                skill_name,
                step,
                context_update,
                **call_kwargs,
            )
        if function_name == "deactivate_skill":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            return self._deactivate_skill(skill_name, **call_kwargs)
        if function_name == "run_skill_script":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            script_name = str(call_kwargs.pop("script_name", "") or "")
            args_json = call_kwargs.pop("args_json", None)
            return await self._run_skill_script(
                skill_name,
                script_name,
                args_json,
                **call_kwargs,
            )
        if function_name == "run_skill_agent":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            agent_name = str(call_kwargs.pop("agent_name", "") or "")
            if "task" in call_kwargs or "context" in call_kwargs:
                return {
                    "success": False,
                    "error": (
                        "run_skill_agent no longer accepts task/context payloads. "
                        "Store the detailed brief with agent_tools.activate_skill or "
                        "agent_tools.update_skill_progress, then call run_skill_agent with "
                        "skill_name, agent_name, and optional context_ref."
                    ),
                }
            context_ref = str(call_kwargs.pop("context_ref", "") or "")
            return await self._run_skill_agent(
                helper,
                skill_name,
                agent_name,
                context_ref=context_ref,
                request_context=request_context,
                **call_kwargs,
            )
        if function_name == "record_skill_reflection":
            call_kwargs = dict(kwargs)
            skill_name = str(call_kwargs.pop("skill_name", "") or "")
            disabled_error = self._disabled_skill_error(skill_name, disabled_skills)
            if disabled_error:
                return disabled_error
            proposal = str(call_kwargs.pop("proposal", "") or "")
            signature = call_kwargs.pop("signature", None)
            failure_mode = call_kwargs.pop("failure_mode", None)
            evidence = call_kwargs.pop("evidence", None)
            return await self._record_skill_reflection_async(
                skill_name,
                proposal,
                helper=helper,
                signature=signature,
                failure_mode=failure_mode,
                evidence=evidence,
                request_context=request_context,
                **call_kwargs,
            )
        return {"success": False, "error": f"Unknown skills tool: {function_name}"}

    async def execute_confirmed_operation(
        self,
        function_name: str,
        op_kwargs: Dict[str, Any],
        *,
        helper=None,
    ) -> Dict[str, Any]:
        # Старые вопросы об установке остались в SQLite: «Разрешить» под ними должно дать отказ.
        if function_name == "install_skill":
            return {
                "success": False,
                "error": "Установка скиллов отключена: администратор добавляет их вручную в каталог SKILLS_DIR.",
            }
        if function_name != "create_skill":
            return {"success": False, "error": f"Unsupported confirmed operation: {function_name}"}
        self._ensure_ready()
        call_kwargs = dict(op_kwargs or {})
        skill_name = str(call_kwargs.pop("skill_name", "") or "")
        name = call_kwargs.pop("name", None)
        description = call_kwargs.pop("description", None)
        instructions = str(call_kwargs.pop("instructions", "") or "")
        call_kwargs.pop("confirmed", None)
        return self._create_skill(
            skill_name,
            name=name,
            description=description,
            instructions=instructions,
            confirmed=True,
            **call_kwargs,
        )

    def _create_skill(
        self,
        skill_name: str,
        *,
        name: Any = None,
        description: Any = None,
        instructions: str,
        confirmed: bool,
        **kwargs,
    ) -> Dict[str, Any]:
        user_id = kwargs.get("user_id")
        if not self.allow_installs:
            return {
                "success": False,
                "error": "Skill creation is disabled by SKILLS_ALLOW_INSTALLS=false. Set it to true or unset it to enable skill creation.",
            }
        if not self._is_install_admin(user_id):
            return {
                "success": False,
                "error": "Skill creation is restricted by the SKILLS_INSTALL_ADMIN_USER_IDS user allow-list.",
            }
        if not confirmed:
            return {
                "success": False,
                "error": "confirmed must be true after explicit user approval for creating this skill.",
            }

        target_name, name_error = self._normalize_skill_target_name(skill_name)
        if name_error:
            return {"success": False, "error": name_error}
        body = str(instructions or "").strip()
        if not body:
            return {"success": False, "error": "instructions must be a non-empty markdown string"}

        skills_dir = self._ensure_paths()
        target_path = (skills_dir / target_name).resolve()
        resolved_skills_dir = skills_dir.resolve()
        if not self._is_relative_to(target_path, resolved_skills_dir):
            return {"success": False, "skill": target_name, "error": "Target skill path escapes SKILLS_DIR."}
        if target_path.exists():
            return {
                "success": False,
                "skill": target_name,
                "error": f"Skill '{target_name}' already exists in SKILLS_DIR.",
                "path": str(target_path),
            }

        display_name = str(name or "").strip() or target_name.rsplit("/", 1)[-1]
        metadata = {
            "name": display_name,
            "description": str(description or "").strip(),
        }
        frontmatter = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True).strip()
        content = f"---\n{frontmatter}\n---\n{body}\n"
        try:
            target_path.mkdir(parents=True, exist_ok=False)
            (target_path / "SKILL.md").write_text(content, encoding="utf-8")
        except OSError as exc:
            return {"success": False, "skill": target_name, "error": f"Failed to create skill: {exc}"}

        self._scan_cache = None
        self.available_skills = self._scan_skills()
        self._audit(
            "create_skill",
            skill=target_name,
            user_id=user_id,
            path=str(target_path),
        )
        return {
            "success": True,
            "skill": target_name,
            "path": str(target_path),
            "available": target_name in self.available_skills,
        }

    def _normalize_skill_target_name(self, value: str) -> tuple[str, str | None]:
        normalized = str(value or "").strip().replace("\\", "/")
        if not normalized:
            return "", "skill_name must be a non-empty directory name"
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            return "", "skill_name must be relative to SKILLS_DIR"
        if any(char.isspace() for char in normalized):
            return "", "skill_name must not contain whitespace"
        parts = normalized.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            return "", "skill_name must not contain empty, current, or parent path segments"
        if any(part.startswith(".") for part in parts):
            return "", "skill_name must not contain hidden path segments"
        return "/".join(parts), None

    def _ensure_ready(self) -> None:
        if self.skills_dir is None or self.state_file is None:
            self.initialize(
                openai=getattr(self, "openai", None),
                bot=getattr(self, "bot", None),
                storage_root=getattr(self, "storage_root", None),
                db=getattr(self, "db_handle", None),
            )

    def _ensure_paths(self) -> Path:
        if self.skills_dir is None:
            self.initialize(
                openai=getattr(self, "openai", None),
                bot=getattr(self, "bot", None),
                storage_root=getattr(self, "storage_root", None),
                db=getattr(self, "db_handle", None),
            )
        assert self.skills_dir is not None
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        return self.skills_dir

    def _skills_disabled_by_legacy_plugin_id(self, helper, user_id) -> bool:
        """Пользователь отключил плагин под старым именем `skills` -> навыки выключены целиком."""
        legacy_ids: Any = getattr(self, "legacy_plugin_ids", frozenset())
        if user_id is None or helper is None or not legacy_ids:
            return False
        plugin_manager = getattr(helper, "plugin_manager", None)
        disabled_plugins_for_user = getattr(plugin_manager, "disabled_plugins_for_user", None)
        if callable(disabled_plugins_for_user):
            disabled = set(disabled_plugins_for_user(user_id) or set())
        elif getattr(helper, "db", None):
            settings = get_user_settings(helper.db, user_id)
            disabled = set(normalize_string_list(settings.get(USER_DISABLED_PLUGINS_SETTING)))
        else:
            return False
        return bool(disabled & legacy_ids)

    def _disabled_skills_for_user(self, helper, user_id: int | None) -> set[str]:
        if user_id is None or helper is None:
            return set()
        if self._skills_disabled_by_legacy_plugin_id(helper, user_id):
            return set(self.available_skills or {})
        plugin_manager = getattr(helper, "plugin_manager", None)
        disabled_skills_for_user = getattr(plugin_manager, "disabled_skills_for_user", None)
        if callable(disabled_skills_for_user):
            return set(disabled_skills_for_user(user_id) or set())
        if not getattr(helper, "db", None):
            return set()
        settings = get_user_settings(helper.db, user_id)
        return set(normalize_string_list(settings.get(USER_DISABLED_SKILLS_SETTING)))

    def _disabled_skill_error(self, skill_name: str, disabled_skills: set[str]) -> Dict[str, Any] | None:
        skill_id = self._resolve_skill_id(skill_name)
        if skill_id and skill_id in disabled_skills:
            return {
                "success": False,
                "error": f"Skill '{skill_id}' is disabled in your user settings.",
            }
        return None

    def _skill_bool_arg(self, value: Any, *, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in TRUE_VALUES:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        return bool(value)

    def _env_flag(self, name: str, *, default: bool) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in TRUE_VALUES

    def _env_int(self, name: str, *, default: int, minimum: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except ValueError:
            return default
        return max(minimum, value)

    def _parse_admin_ids(self, raw: str, *, env_name: str = "SKILLS_SCRIPT_ADMIN_USER_IDS") -> tuple[set[int], bool]:
        value = (raw or "").strip()
        if value == "*":
            return set(), True
        ids = set()
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                ids.add(int(item))
            except ValueError:
                logger.warning("Ignoring invalid %s entry: %s", env_name, item)
        return ids, False

    def _is_script_admin(self, user_id: Any) -> bool:
        if self.script_admin_all:
            return True
        try:
            return int(user_id) in self.script_admin_ids
        except (TypeError, ValueError):
            return False

    def _is_install_admin(self, user_id: Any) -> bool:
        if self.install_admin_all:
            return True
        try:
            return int(user_id) in self.install_admin_ids
        except (TypeError, ValueError):
            return False

    def _truncate(self, value: str) -> str:
        if len(value) <= self.output_max_chars:
            return value
        omitted = len(value) - self.output_max_chars
        return value[: self.output_max_chars] + f"\n...[truncated {omitted} chars]"

    def _is_relative_to(self, path: Path, parent: Path) -> bool:
        try:
            path.relative_to(parent)
            return True
        except ValueError:
            return False
