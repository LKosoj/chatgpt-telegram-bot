from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .. import net_safety
from ..utils import compute_session_scope_key, compute_scope_key
from ..user_settings import USER_DISABLED_SKILLS_SETTING, get_user_settings, normalize_string_list
from .plugin import Plugin


logger = logging.getLogger(__name__)

TRUE_VALUES = {"1", "true", "yes", "on"}
SCRIPT_SUFFIXES = {".py", ".js", ".mjs", ".cjs", ".sh"}
AGENT_SUFFIXES = {".yaml", ".yml"}
MARKDOWN_SUFFIX = ".md"
TEXT_RESOURCE_SUFFIXES = {
    ".cfg",
    ".cjs",
    ".css",
    ".csv",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".mjs",
    ".py",
    ".rst",
    ".sh",
    ".svg",
    ".toml",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
REFLECTION_REPEAT_THRESHOLD = 3
REFLECTION_MAX_TEXT_CHARS = 1200
SKILLS_CLI_TIMEOUT_SECONDS = 180
SKILLS_CLI_AGENT = "codex"
ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
RESOURCE_REFERENCE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])"
    r"((?:\.\./|[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"(?![A-Za-z0-9_./-])"
)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
ARCHIVE_SUFFIXES = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tbz2",
    ".tgz",
    ".txz",
    ".tar",
    ".zip",
)


def _dynamic_insert_index(messages: List[Dict[str, Any]]) -> int:
    """Index for a per-turn dynamic system message: right before the trailing user
    message, or at the very end when something else (assistant/tool messages from an
    in-progress tool round) already follows the last user turn."""
    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
        return len(messages) - 1
    return len(messages)


class SkillsPlugin(Plugin):
    """
    Exposes local Codex-style skills as tools for the existing function-calling loop.
    """

    plugin_id = "skills"
    function_prefix = "skills"

    def __init__(self):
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
        self.script_timeout = 120
        self.install_timeout = SKILLS_CLI_TIMEOUT_SECONDS
        self.install_max_bytes = 50_000_000
        self.output_max_chars = 12000
        self.interim_after_seconds = 20
        self._state_lock = threading.RLock()
        self._reflection_lock = threading.RLock()
        self._audit_lock = threading.Lock()
        self._scan_cache: tuple[tuple, Dict[str, Dict[str, Any]]] | None = None

    def initialize(self, openai=None, bot=None, storage_root: str | None = None) -> None:
        super().initialize(openai=openai, bot=bot, storage_root=storage_root)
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
        self.script_timeout = self._env_int("SKILLS_SCRIPT_TIMEOUT", default=120, minimum=1)
        self.install_timeout = self._env_int(
            "SKILLS_INSTALL_TIMEOUT",
            default=SKILLS_CLI_TIMEOUT_SECONDS,
            minimum=10,
        )
        self.install_max_bytes = self._env_int(
            "SKILLS_INSTALL_MAX_BYTES", default=50_000_000, minimum=1_000_000,
        )
        self.output_max_chars = self._env_int("SKILLS_SCRIPT_OUTPUT_MAX_CHARS", default=12000, minimum=1000)
        self.interim_after_seconds = self._env_int(
            "SKILLS_SCRIPT_INTERIM_AFTER_SECONDS", default=20, minimum=5
        )
        self.script_admin_ids, self.script_admin_all = self._parse_admin_ids(
            os.getenv("SKILLS_SCRIPT_ADMIN_USER_IDS", "*"),
            env_name="SKILLS_SCRIPT_ADMIN_USER_IDS",
        )
        self.allow_installs = self._env_flag("SKILLS_ALLOW_INSTALLS", default=True)
        self.install_admin_ids, self.install_admin_all = self._parse_admin_ids(
            os.getenv("SKILLS_INSTALL_ADMIN_USER_IDS", "*"),
            env_name="SKILLS_INSTALL_ADMIN_USER_IDS",
        )

        self.available_skills = self._scan_skills()
        self._log_available_skills()
        self._load_state()
        self._load_reflections()

    def get_source_name(self) -> str:
        return "Skills"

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

    SKILLS_AGENT_MODE_KEY = "skills_agent"

    async def on_before_chat_request(
        self,
        messages: List[Dict[str, Any]],
        payload: Any,
    ) -> List[Dict[str, Any]] | None:
        """Inject a skills catalog as a system message when the active chat mode is skills_agent.

        Catalog content:
        - All available local skills (id + short description), filtered by per-user disabled list.
        - For skills active in the current scope: their entrypoint scripts with absolute paths,
          so the model can call skills.run_skill_script (or fall back to terminal) without guessing.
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
            new_messages.insert(_dynamic_insert_index(new_messages), {
                "role": "system",
                "content": active_text,
            })
        return new_messages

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
            "Доступные локальные skills (id: description). Активируйте через "
            "skills.activate_skill, читайте через skills.get_skill:",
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
        return "\n\n".join([
            "Активные skills в этой сессии и их scripts. Запускайте через "
            "skills.run_skill_script(skill_name=..., script_name=...); абсолютные "
            "пути даны как fallback на случай, если требуется terminal.terminal:",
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

    def get_spec(self) -> List[Dict]:
        return [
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
                            "description": "Reference path returned by skills.get_skill.",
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
                            "description": "Resource path returned by skills.get_skill.",
                        },
                    },
                    "required": ["skill_name", "resource_path"],
                },
            },
            {
                "name": "find_installable_skills",
                "description": (
                    "Search the skills.sh catalog through the `skills` CLI for packages that can be "
                    "installed locally and return package ids like owner/repo@skill. Call when the user "
                    "asks for a capability that no currently installed skill (see list_skills) provides."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query, for example 'testing', 'pptx', or 'github review'.",
                        }
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "install_skill",
                "description": (
                    "Install a skill into SKILLS_DIR from a source given in package, then refresh "
                    "the local skill registry. Telegram requests approval for this "
                    "exact source. Gated by SKILLS_ALLOW_INSTALLS and the "
                    "SKILLS_INSTALL_ADMIN_USER_IDS allow-list."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "package": {
                            "type": "string",
                            "description": (
                                "Source to install: owner/repo@skill, GitHub/git repo URL, http(s) URL, "
                                "file:// URL, local skill directory, local SKILL.md/markdown file, "
                                "or .zip/.tar* archive."
                            ),
                        },
                        "skill_name": {
                            "type": "string",
                            "description": (
                                "Optional target skill path under SKILLS_DIR, for example "
                                "webapp-testing or META-SKILLS/webapp-testing. Required when "
                                "package does not include @skill."
                            ),
                        },
                        "confirmed": {
                            "type": "boolean",
                            "description": "Compatibility field; Telegram approval is still required.",
                        },
                        "install_all": {
                            "type": "boolean",
                            "description": (
                                "For URL/local/archive/git sources containing multiple SKILL.md files, "
                                "install all discovered skills. Defaults to false."
                            ),
                            "default": False,
                        },
                    },
                    "required": ["package"],
                },
            },
            {
                "name": "create_skill",
                "description": (
                    "Create a new local skill directory under SKILLS_DIR with a generated SKILL.md. "
                    "Call when the user explicitly asks to author a fresh skill instead of installing "
                    "an existing one. Telegram requests approval. Same gating as install_skill."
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
                    },
                    "required": ["skill_name", "agent_name"],
                },
            },
            {
                "name": "record_skill_reflection",
                "description": (
                    "Log one concise reflection proposal after a skill run failed or produced wrong output, "
                    "so the proposal can be deduplicated and eventually promoted into SKILL.md. Call only "
                    "after a real failure where a missing instruction would have prevented the mistake; "
                    "duplicates accumulate and proposals repeated more than three times are appended to "
                    "that skill's SKILL.md as a learned clarification."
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
                            "description": "One concise instruction that should be added to SKILL.md if it repeats.",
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

    async def execute(self, function_name: str, helper, **kwargs) -> Dict:
        self._ensure_ready()
        request_context = kwargs.pop("request_context", None)
        kwargs["session_id"] = getattr(request_context, "session_id", None)
        user_id = kwargs.get("user_id")
        disabled_skills = self._disabled_skills_for_user(helper, user_id)
        if function_name == "list_skills":
            return self._list_skills(
                refresh=self._bool_arg(kwargs.get("refresh"), default=True),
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
        if function_name == "find_installable_skills":
            return await self._find_installable_skills(str(kwargs.get("query") or ""))
        if function_name in {"install_skill", "create_skill"}:
            operation = "installation" if function_name == "install_skill" else "creation"
            if not self.allow_installs:
                return {"success": False, "error": f"Skill {operation} is disabled by SKILLS_ALLOW_INSTALLS=false."}
            if request_context is None or request_context.user_id is None or request_context.chat_id is None:
                return {"success": False, "error": "Telegram user confirmation is required."}
            kwargs["chat_id"] = request_context.plugin_chat_id
            kwargs["user_id"] = request_context.user_id
            if not self._is_install_admin(request_context.user_id):
                return {"success": False, "error": f"Skill {operation} is restricted by the SKILLS_INSTALL_ADMIN_USER_IDS user allow-list."}
            if function_name == "install_skill":
                package = str(kwargs.get("package") or "").strip()
                if not package:
                    return {"success": False, "error": "package must be a non-empty source string"}
                if self._skill_install_source_kind(package) not in {"git", "url", "local"} and any(c.isspace() for c in package):
                    return {"success": False, "error": "skills package id must not contain whitespace"}
                selected = str(kwargs.get("skill_name") or "").strip()
                install_all = self._bool_arg(kwargs.get("install_all"), default=False)
                details = f"package: {package}\nskill_name: {selected}\ninstall_all: {install_all}"
                op_kwargs: Dict[str, Any] = {
                    "package": package,
                    "skill_name": selected if kwargs.get("skill_name") is not None else None,
                    "install_all": install_all,
                    "chat_id": request_context.plugin_chat_id,
                    "user_id": request_context.user_id,
                    "session_id": getattr(request_context, "session_id", None),
                }
            else:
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
            manager = getattr(helper, "plugin_manager", None)
            agent = manager.get_plugin("agent_tools") if manager else None
            if agent is None:
                return {"success": False, "error": "Telegram user confirmation is unavailable."}
            return await agent._ask_telegram_user(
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
            include_instructions = self._bool_arg(call_kwargs.pop("include_instructions", None), default=True)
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
                        "Store the detailed brief with skills.activate_skill or "
                        "skills.update_skill_progress, then call run_skill_agent with "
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
            proposal = str(call_kwargs.pop("proposal", "") or "")
            failure_mode = call_kwargs.pop("failure_mode", None)
            evidence = call_kwargs.pop("evidence", None)
            return self._record_skill_reflection(
                skill_name,
                proposal,
                failure_mode=failure_mode,
                evidence=evidence,
                **call_kwargs,
            )
        return {"success": False, "error": f"Unknown skills tool: {function_name}"}

    def _ensure_ready(self) -> None:
        if self.skills_dir is None or self.state_file is None:
            self.initialize(
                openai=getattr(self, "openai", None),
                bot=getattr(self, "bot", None),
                storage_root=getattr(self, "storage_root", None),
            )

    def _disabled_skills_for_user(self, helper, user_id: int | None) -> set[str]:
        if user_id is None or helper is None:
            return set()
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

    def _scan_skills(self) -> Dict[str, Dict[str, Any]]:
        self._ensure_paths()
        signature = self._scan_signature()
        if self._scan_cache is not None and self._scan_cache[0] == signature:
            return self._scan_cache[1]

        skills: Dict[str, Dict[str, Any]] = {}
        for skill_path in self._iter_skill_paths():
            md_file = skill_path / "SKILL.md"

            try:
                content = md_file.read_text(encoding="utf-8")
                metadata, body = self._parse_skill_markdown(content)
                scripts = self._list_skill_scripts(skill_path, metadata)
                agents = self._list_skill_agents(skill_path)
                references, resources = self._list_skill_files(skill_path, body)
                skill_id = self._skill_id_for_path(skill_path)
                skills[skill_id] = {
                    "id": skill_id,
                    "name": str(metadata.get("name") or skill_id),
                    "description": str(metadata.get("description") or ""),
                    "metadata": metadata,
                    "body": body,
                    "scripts": scripts,
                    "agents": agents,
                    "references": references,
                    "resources": resources,
                    "path": str(skill_path),
                }
            except Exception as exc:
                logger.warning("Failed to parse skill %s: %s", md_file, exc)
        self._scan_cache = (signature, skills)
        return skills

    def _scan_signature(self) -> tuple:
        if self.skills_dir is None or not self.skills_dir.exists():
            return ()
        entries: List[tuple] = []
        file_entries: List[tuple] = []
        try:
            for skill_path in self._iter_skill_paths():
                md_file = skill_path / "SKILL.md"
                try:
                    md_mtime = md_file.stat().st_mtime_ns
                except OSError:
                    continue
                scripts_dir = skill_path / "scripts"
                script_entries: List[tuple] = []
                if scripts_dir.exists() and scripts_dir.is_dir():
                    for path in sorted(scripts_dir.rglob("*")):
                        try:
                            if not path.is_file() or not self._is_script_entrypoint(path, scripts_dir):
                                continue
                        except OSError:
                            continue
                        try:
                            script_entries.append((str(path.relative_to(scripts_dir)), path.stat().st_mtime_ns))
                        except OSError:
                            continue
                agents_dir = skill_path / "agents"
                agent_entries: List[tuple] = []
                if agents_dir.exists() and agents_dir.is_dir():
                    for path in sorted(agents_dir.rglob("*")):
                        try:
                            if not path.is_file() or path.suffix.lower() not in AGENT_SUFFIXES:
                                continue
                        except OSError:
                            continue
                        try:
                            agent_entries.append((str(path.relative_to(agents_dir)), path.stat().st_mtime_ns))
                        except OSError:
                            continue
                entries.append((
                    self._skill_id_for_path(skill_path),
                    md_mtime,
                    tuple(script_entries),
                    tuple(agent_entries),
                ))
            for path in sorted(self.skills_dir.rglob("*")):
                try:
                    if not path.is_file():
                        continue
                    relative_path = path.relative_to(self.skills_dir)
                    if any(part.startswith(".") or part == "__pycache__" for part in relative_path.parts):
                        continue
                    file_entries.append((relative_path.as_posix(), path.stat().st_mtime_ns))
                except OSError:
                    continue
        except OSError:
            return ()
        return tuple(entries), tuple(file_entries)

    def _iter_skill_paths(self) -> List[Path]:
        if self.skills_dir is None or not self.skills_dir.exists():
            return []
        paths: List[Path] = []
        for md_file in self.skills_dir.rglob("SKILL.md"):
            skill_path = md_file.parent
            try:
                relative = skill_path.relative_to(self.skills_dir)
            except ValueError:
                continue
            if not relative.parts:
                continue
            if any(
                part.startswith(".") or part in {"__pycache__", "_shared", "scripts", "agents"}
                for part in relative.parts
            ):
                continue
            paths.append(skill_path)
        skills_dir = self.skills_dir
        return sorted(
            paths,
            key=lambda path: (
                len(path.relative_to(skills_dir).parts),
                path.relative_to(skills_dir).as_posix().lower(),
            ),
        )

    def _skill_id_for_path(self, skill_path: Path) -> str:
        if self.skills_dir is None:
            return skill_path.name
        try:
            return skill_path.relative_to(self.skills_dir).as_posix()
        except ValueError:
            return skill_path.name

    def _parse_skill_markdown(self, content: str) -> tuple[Dict[str, Any], str]:
        if content.startswith("﻿"):
            content = content[1:]
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) == 3 and not parts[0].strip():
                frontmatter = parts[1].strip()
                try:
                    metadata = yaml.safe_load(frontmatter) or {}
                except yaml.YAMLError:
                    metadata = self._parse_flat_frontmatter(frontmatter)
                if not isinstance(metadata, dict):
                    metadata = {}
                return metadata, parts[2].strip()
        return {}, content.strip()

    def _parse_flat_frontmatter(self, frontmatter: str) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        current_key = None
        for raw_line in frontmatter.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if raw_line[0].isspace() and current_key:
                metadata[current_key] = f"{metadata[current_key]} {line}".strip()
                continue

            key, separator, value = raw_line.partition(":")
            if not separator:
                continue
            key = key.strip()
            if not key:
                continue
            metadata[key] = self._parse_flat_scalar(value.strip())
            current_key = key
        return metadata

    def _parse_flat_scalar(self, value: str) -> Any:
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1]
        lowered = value.lower()
        if lowered in TRUE_VALUES:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        return value

    def _list_skill_scripts(
        self, skill_path: Path, metadata: Dict[str, Any] | None = None
    ) -> List[str]:
        scripts_dir = skill_path / "scripts"
        if not scripts_dir.exists() or not scripts_dir.is_dir():
            return []

        explicit = self._resolve_explicit_entrypoints(metadata or {}, scripts_dir)
        if explicit is not None:
            return explicit

        scripts: List[str] = []
        for path in scripts_dir.rglob("*"):
            if not path.is_file():
                continue
            if not self._is_script_entrypoint(path, scripts_dir):
                continue
            scripts.append(path.relative_to(scripts_dir).as_posix())
        return sorted(scripts)

    def _list_skill_agents(self, skill_path: Path) -> List[Dict[str, Any]]:
        agents_dir = skill_path / "agents"
        if not agents_dir.exists() or not agents_dir.is_dir():
            return []

        agents: List[Dict[str, Any]] = []
        try:
            paths = sorted(
                agents_dir.rglob("*"),
                key=lambda path: path.relative_to(agents_dir).as_posix().lower(),
            )
        except OSError:
            return []
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in AGENT_SUFFIXES:
                continue
            try:
                payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                logger.warning("Failed to parse skill agent %s: %s", path, exc)
                continue
            if not isinstance(payload, dict):
                payload = {}
            interface = payload.get("interface")
            if not isinstance(interface, dict):
                interface = {}
            agent_id = path.relative_to(agents_dir).with_suffix("").as_posix()
            display_name = str(
                interface.get("display_name")
                or payload.get("display_name")
                or payload.get("name")
                or agent_id
            )
            agents.append({
                "id": agent_id,
                "file": path.relative_to(skill_path).as_posix(),
                "display_name": display_name,
                "short_description": str(
                    interface.get("short_description")
                    or payload.get("short_description")
                    or payload.get("description")
                    or ""
                ),
                "default_prompt": str(
                    interface.get("default_prompt")
                    or payload.get("default_prompt")
                    or payload.get("prompt")
                    or ""
                ),
            })
        return agents

    def _list_skill_files(self, skill_path: Path, body: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        references: List[Dict[str, Any]] = []
        resources: List[Dict[str, Any]] = []
        seen_references: set[str] = set()
        seen_resources: set[str] = set()
        markdown_queue: List[Path] = []
        scanned_markdown: set[str] = set()

        self._collect_skill_file_references(
            skill_path,
            body,
            references,
            resources,
            seen_references,
            seen_resources,
            markdown_queue,
        )

        while markdown_queue:
            markdown_path = markdown_queue.pop(0)
            if self.skills_dir is None:
                continue
            try:
                relative_markdown = markdown_path.relative_to(self.skills_dir).as_posix()
            except (TypeError, ValueError):
                continue
            if relative_markdown in scanned_markdown:
                continue
            scanned_markdown.add(relative_markdown)
            try:
                reference_body = markdown_path.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("Failed to read skill reference %s: %s", markdown_path, exc)
                continue
            self._collect_skill_file_references(
                markdown_path.parent,
                reference_body,
                references,
                resources,
                seen_references,
                seen_resources,
                markdown_queue,
            )
        return references, resources

    def _collect_skill_file_references(
        self,
        base_path: Path,
        content: str,
        references: List[Dict[str, Any]],
        resources: List[Dict[str, Any]],
        seen_references: set[str],
        seen_resources: set[str],
        markdown_queue: List[Path],
    ) -> None:
        for file_path in self._referenced_file_paths(content):
            path, relative_path, error = self._resolve_skill_file_path(base_path, file_path)
            if error or path is None or relative_path is None:
                continue
            if path.suffix.lower() == MARKDOWN_SUFFIX:
                if relative_path in seen_references:
                    continue
                seen_references.add(relative_path)
                references.append({
                    "reference_path": file_path,
                    "path": relative_path,
                })
                markdown_queue.append(path)
                continue

            if relative_path in seen_resources:
                continue
            seen_resources.add(relative_path)
            resources.append(self._resource_metadata(file_path, path, relative_path))

    def _referenced_file_paths(self, content: str) -> List[str]:
        paths: List[str] = []
        seen: set[str] = set()
        for file_path in self._markdown_link_paths(content):
            if file_path in seen:
                continue
            seen.add(file_path)
            paths.append(file_path)
        for match in RESOURCE_REFERENCE_RE.finditer(content or ""):
            file_path = self._normalize_referenced_file_path(match.group(1))
            if not file_path or file_path in seen:
                continue
            seen.add(file_path)
            paths.append(file_path)
        return paths

    def _markdown_link_paths(self, content: str) -> List[str]:
        paths: List[str] = []
        for match in MARKDOWN_LINK_RE.finditer(content or ""):
            file_path = self._normalize_referenced_file_path(match.group(1))
            if file_path:
                paths.append(file_path)
        return paths

    def _normalize_referenced_file_path(self, file_path: str) -> str:
        normalized = str(file_path or "").strip().strip("<>").split("#", 1)[0].split("?", 1)[0]
        if not normalized or normalized.startswith("#") or "://" in normalized or ":" in normalized:
            return ""
        return normalized

    def _resolve_skill_reference_path(
        self,
        skill_path: Path,
        reference_path: str,
    ) -> tuple[Path | None, str | None, str | None]:
        return self._resolve_skill_file_path(skill_path, reference_path, required_suffix=MARKDOWN_SUFFIX)

    def _resolve_skill_resource_path(
        self,
        skill_path: Path,
        resource_path: str,
    ) -> tuple[Path | None, str | None, str | None]:
        path, relative_path, error = self._resolve_skill_file_path(skill_path, resource_path)
        if error or path is None or relative_path is None:
            return path, relative_path, error
        if path.suffix.lower() == MARKDOWN_SUFFIX:
            return None, None, "resource_path must point to a non-markdown file; use get_skill_reference for .md"
        return path, relative_path, None

    def _resolve_skill_file_path(
        self,
        base_path: Path,
        file_path: str,
        *,
        required_suffix: str | None = None,
    ) -> tuple[Path | None, str | None, str | None]:
        self._ensure_paths()
        normalized = str(file_path or "").strip().strip("`").replace("\\", "/")
        if not normalized:
            return None, None, "file path must be non-empty"
        if re.match(r"^[A-Za-z]:", normalized):
            return None, None, "file path must be relative"
        raw_path = Path(normalized)
        if raw_path.is_absolute():
            return None, None, "file path must be relative"
        if required_suffix is not None and raw_path.suffix.lower() != required_suffix:
            if required_suffix == MARKDOWN_SUFFIX:
                return None, None, "reference_path must point to a markdown file"
            return None, None, f"file path must end with {required_suffix}"

        try:
            skills_dir = self.skills_dir.resolve() if self.skills_dir is not None else base_path.resolve()
        except OSError:
            return None, None, f"File '{file_path}' not found"

        base_paths = [base_path]
        if self.skills_dir is not None:
            base_paths.append(self.skills_dir)
        for search_base_path in base_paths:
            try:
                candidate = (search_base_path / raw_path).resolve()
            except OSError:
                continue
            if not self._is_relative_to(candidate, skills_dir):
                continue
            try:
                relative_candidate = candidate.relative_to(skills_dir)
            except ValueError:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in relative_candidate.parts):
                continue
            if candidate.is_file():
                return candidate, relative_candidate.as_posix(), None
        return None, None, f"File '{file_path}' not found"

    def _resource_metadata(self, resource_path: str, path: Path, relative_path: str) -> Dict[str, Any]:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return {
            "resource_path": resource_path,
            "path": relative_path,
            "size": size,
            "encoding": self._resource_encoding(path),
        }

    def _resource_encoding(self, path: Path) -> str:
        if path.suffix.lower() in TEXT_RESOURCE_SUFFIXES:
            return "utf-8"
        return "base64"

    def _resolve_explicit_entrypoints(
        self, metadata: Dict[str, Any], scripts_dir: Path
    ) -> List[str] | None:
        """
        If SKILL.md frontmatter declares `entrypoints`, treat it as the
        authoritative list of runnable scripts. Returns ``None`` when no
        explicit declaration is present, so the caller falls back to the
        suffix/executable heuristic.
        """
        if "entrypoints" not in metadata:
            return None

        raw = metadata["entrypoints"]
        if raw is None:
            return []
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            logger.warning(
                "Skill %s has invalid 'entrypoints' (expected list, got %s); "
                "falling back to heuristic",
                scripts_dir.parent.name,
                type(raw).__name__,
            )
            return None

        try:
            scripts_dir_resolved = scripts_dir.resolve()
        except OSError:
            return []

        resolved: List[str] = []
        seen: set[str] = set()
        for entry in raw:
            if not isinstance(entry, str):
                logger.warning(
                    "Skill %s entrypoint must be a string, skipping %r",
                    scripts_dir.parent.name, entry,
                )
                continue
            normalized = entry.strip().lstrip("/")
            if not normalized or ".." in Path(normalized).parts:
                logger.warning(
                    "Skill %s entrypoint %r is invalid (empty or traversal), skipping",
                    scripts_dir.parent.name, entry,
                )
                continue
            candidate = (scripts_dir / normalized).resolve()
            if not self._is_relative_to(candidate, scripts_dir_resolved):
                logger.warning(
                    "Skill %s entrypoint %r escapes scripts/, skipping",
                    scripts_dir.parent.name, entry,
                )
                continue
            if not candidate.is_file():
                logger.warning(
                    "Skill %s entrypoint %r does not exist under scripts/, skipping",
                    scripts_dir.parent.name, entry,
                )
                continue
            posix = candidate.relative_to(scripts_dir_resolved).as_posix()
            if posix in seen:
                continue
            seen.add(posix)
            resolved.append(posix)
        return resolved

    def _is_script_entrypoint(self, path: Path, scripts_dir: Path) -> bool:
        relative_path = path.relative_to(scripts_dir)
        if "__pycache__" in relative_path.parts:
            return False
        if any(part.startswith(".") for part in relative_path.parts):
            return False
        if path.name == "__init__.py" or path.suffix == ".pyc":
            return False
        if path.suffix.lower() in SCRIPT_SUFFIXES:
            return True
        return os.access(path, os.X_OK)

    def _list_skills(self, *, refresh: bool = False, disabled_skills: set[str] | None = None) -> Dict[str, Any]:
        if refresh:
            self.available_skills = self._scan_skills()
        disabled_skills = disabled_skills or set()
        return {
            "success": True,
            "skills": [
                {
                    "id": skill_id,
                    "name": info["name"],
                    "description": info["description"],
                    "scripts": info["scripts"],
                    "agents": [agent["id"] for agent in info.get("agents", [])],
                    "references": info.get("references", []),
                    "resources": info.get("resources", []),
                    "allow_scripts": self._skill_scripts_allowed(info),
                }
                for skill_id, info in self.available_skills.items()
                if skill_id not in disabled_skills
            ],
            "scripts_enabled": self.allow_scripts,
            "scripts_admin_restricted": not self.script_admin_all,
        }

    async def _find_installable_skills(self, query: str) -> Dict[str, Any]:
        search_query = " ".join((query or "").split())
        if not search_query:
            return {"success": False, "error": "query must be a non-empty string"}

        result = await self._run_skills_cli(
            ["find", search_query],
            timeout=self.install_timeout,
        )
        stdout = self._strip_ansi(result.get("stdout", ""))
        stderr = self._strip_ansi(result.get("stderr", ""))
        return {
            "success": bool(result.get("success")),
            "query": search_query,
            "results": self._parse_installable_skill_results(stdout),
            "stdout": self._truncate(stdout),
            "stderr": self._truncate(stderr),
            "returncode": result.get("returncode"),
        }

    async def execute_confirmed_operation(
        self,
        function_name: str,
        op_kwargs: Dict[str, Any],
        *,
        helper=None,
    ) -> Dict[str, Any]:
        self._ensure_ready()
        if function_name not in {"install_skill", "create_skill"}:
            return {"success": False, "error": f"Unsupported confirmed operation: {function_name}"}
        operation = "installation" if function_name == "install_skill" else "creation"
        if not self.allow_installs:
            return {"success": False, "error": f"Skill {operation} is disabled by SKILLS_ALLOW_INSTALLS=false."}
        call_kwargs = dict(op_kwargs or {})
        user_id = call_kwargs.get("user_id")
        if not self._is_install_admin(user_id):
            return {"success": False, "error": f"Skill {operation} is restricted by the SKILLS_INSTALL_ADMIN_USER_IDS user allow-list."}
        if function_name == "install_skill":
            package = str(call_kwargs.pop("package", "") or "")
            skill_name = call_kwargs.pop("skill_name", None)
            install_all = self._bool_arg(call_kwargs.pop("install_all", False), default=False)
            call_kwargs.pop("confirmed", None)
            return await self._install_skill(
                package,
                skill_name=str(skill_name or "") if skill_name is not None else None,
                confirmed=True,
                install_all=install_all,
                **call_kwargs,
            )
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

    async def _install_skill(
        self,
        package: str,
        *,
        skill_name: str | None,
        confirmed: bool,
        install_all: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        user_id = kwargs.get("user_id")
        if not self.allow_installs:
            return {
                "success": False,
                "error": "Skill installation is disabled by SKILLS_ALLOW_INSTALLS=false. Set it to true or unset it to enable installs.",
            }
        if not self._is_install_admin(user_id):
            return {
                "success": False,
                "error": "Skill installation is restricted by the SKILLS_INSTALL_ADMIN_USER_IDS user allow-list.",
            }
        if not confirmed:
            return {
                "success": False,
                "error": "confirmed must be true after explicit user approval for this package.",
            }

        package_id = (package or "").strip()
        if not package_id:
            return {"success": False, "error": "package must be a non-empty source string"}

        source_kind = self._skill_install_source_kind(package_id)
        if source_kind in {"git", "url", "local"}:
            return await asyncio.to_thread(
                self._install_skill_from_external_source,
                package_id,
                source_kind,
                requested_skill_name=(skill_name or "").strip(),
                install_all=install_all,
                user_id=user_id,
            )
        if any(char.isspace() for char in package_id):
            return {"success": False, "error": "skills package id must not contain whitespace"}

        return await self._install_skill_from_cli_package(
            package_id,
            skill_name=(skill_name or "").strip(),
            user_id=user_id,
        )

    async def _install_skill_from_cli_package(
        self,
        package_id: str,
        *,
        skill_name: str,
        user_id: int | None,
    ) -> Dict[str, Any]:
        raw_target_name = skill_name or self._infer_skill_name_from_package(package_id)
        if not raw_target_name:
            return {
                "success": False,
                "error": "skill_name is required when package does not include an @skill suffix.",
            }
        target_name, name_error = self._normalize_skill_target_name(raw_target_name)
        if name_error:
            return {"success": False, "error": name_error}
        source_skill_name = self._infer_skill_name_from_package(package_id) or target_name.rsplit("/", 1)[-1]

        skills_dir = self._ensure_paths()
        target_path = (skills_dir / target_name).resolve()
        if target_path.exists():
            return {
                "success": False,
                "error": f"Skill '{target_name}' already exists in SKILLS_DIR.",
                "path": str(target_path),
            }

        install_result = await self._run_skills_cli(
            ["add", package_id, "-g", "--agent", SKILLS_CLI_AGENT, "--copy", "-y"],
            timeout=self.install_timeout,
        )
        install_stdout = self._strip_ansi(install_result.get("stdout", ""))
        install_stderr = self._strip_ansi(install_result.get("stderr", ""))
        if not install_result.get("success"):
            source_path, list_result = await self._find_cli_installed_skill_path(source_skill_name)
            if source_path is not None:
                sync_mode, sync_error = self._sync_installed_skill(source_path, target_path)
                if sync_error is None:
                    self._scan_cache = None
                    self.available_skills = self._scan_skills()
                    self._audit(
                        "install_skill",
                        skill=target_name,
                        source_skill=source_skill_name,
                        package=package_id,
                        user_id=user_id,
                        source_path=str(source_path),
                        path=str(target_path),
                        reused_existing=True,
                    )
                    return {
                        "success": True,
                        "package": package_id,
                        "skill": target_name,
                        "source_skill": source_skill_name,
                        "source_path": str(source_path),
                        "path": str(target_path),
                        "sync": sync_mode,
                        "warning": "skills CLI did not install a new copy, but an existing CLI install was synced into SKILLS_DIR.",
                        "stdout": self._truncate(install_stdout),
                        "stderr": self._truncate(install_stderr),
                        "available": target_name in self.available_skills,
                    }
            return {
                "success": False,
                "package": package_id,
                "skill": target_name,
                "source_skill": source_skill_name,
                "returncode": install_result.get("returncode"),
                "stdout": self._truncate(install_stdout),
                "stderr": self._truncate(install_stderr),
                "error": "skills CLI failed to install the package.",
                "list_result": list_result,
            }

        source_path, list_result = await self._find_cli_installed_skill_path(source_skill_name)
        if source_path is None:
            return {
                "success": False,
                "package": package_id,
                "skill": target_name,
                "source_skill": source_skill_name,
                "stdout": self._truncate(install_stdout),
                "stderr": self._truncate(install_stderr),
                "error": "skills CLI reported success, but the installed skill path was not found.",
                "list_result": list_result,
            }

        sync_mode, sync_error = self._sync_installed_skill(source_path, target_path)
        if sync_error is not None:
            return {
                "success": False,
                "package": package_id,
                "skill": target_name,
                "source_skill": source_skill_name,
                "source_path": str(source_path),
                "path": str(target_path),
                "error": sync_error,
            }

        self._scan_cache = None
        self.available_skills = self._scan_skills()
        self._audit(
            "install_skill",
            skill=target_name,
            source_skill=source_skill_name,
            package=package_id,
            user_id=user_id,
            source_path=str(source_path),
            path=str(target_path),
        )
        return {
            "success": True,
            "package": package_id,
            "skill": target_name,
            "source_skill": source_skill_name,
            "source_path": str(source_path),
            "path": str(target_path),
            "sync": sync_mode,
            "stdout": self._truncate(install_stdout),
            "stderr": self._truncate(install_stderr),
            "available": target_name in self.available_skills,
        }

    def _install_skill_from_external_source(
        self,
        source: str,
        source_kind: str,
        *,
        requested_skill_name: str,
        install_all: bool,
        user_id: int | None,
    ) -> Dict[str, Any]:
        skills_dir = self._ensure_paths()
        with tempfile.TemporaryDirectory(prefix="skills-install-") as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            source_path, materialize_error = self._materialize_skill_source(source, source_kind, temp_dir)
            if materialize_error or source_path is None:
                return {
                    "success": False,
                    "package": source,
                    "source_kind": source_kind,
                    "error": materialize_error or "Failed to prepare skill source.",
                }

            if install_all and requested_skill_name:
                return {
                    "success": False,
                    "package": source,
                    "source_kind": source_kind,
                    "error": "install_all cannot be combined with skill_name",
                }
            if install_all:
                return self._install_all_skill_sources(source, source_kind, source_path, user_id=user_id)

            skill_source_path, inferred_name, source_error = self._find_skill_source_dir(
                source_path,
                preferred_name=requested_skill_name,
            )
            if source_error or skill_source_path is None:
                candidates = self._list_skill_source_candidates(source_path)
                return {
                    "success": False,
                    "package": source,
                    "source_kind": source_kind,
                    "error": source_error or "No SKILL.md found in source.",
                    "available_skills": candidates,
                }

            raw_target_name = requested_skill_name or inferred_name
            if not raw_target_name:
                return {
                    "success": False,
                    "package": source,
                    "source_kind": source_kind,
                    "error": "skill_name is required when the source does not imply a skill name.",
                }
            target_name, name_error = self._normalize_skill_target_name(raw_target_name)
            if name_error:
                return {"success": False, "package": source, "source_kind": source_kind, "error": name_error}

            target_path = (skills_dir / target_name).resolve()
            resolved_skills_dir = skills_dir.resolve()
            if not self._is_relative_to(target_path, resolved_skills_dir):
                return {
                    "success": False,
                    "package": source,
                    "skill": target_name,
                    "error": "Target skill path escapes SKILLS_DIR.",
                }
            if target_path.exists():
                return {
                    "success": False,
                    "package": source,
                    "skill": target_name,
                    "error": f"Skill '{target_name}' already exists in SKILLS_DIR.",
                    "path": str(target_path),
                }

            sync_mode, sync_error = self._sync_installed_skill(skill_source_path, target_path)
            if sync_error is not None:
                return {
                    "success": False,
                    "package": source,
                    "source_kind": source_kind,
                    "skill": target_name,
                    "source_path": str(skill_source_path),
                    "path": str(target_path),
                    "error": sync_error,
                }

            self._scan_cache = None
            self.available_skills = self._scan_skills()
            self._audit(
                "install_skill",
                skill=target_name,
                source_kind=source_kind,
                package=source,
                user_id=user_id,
                source_path=str(skill_source_path),
                path=str(target_path),
            )
            return {
                "success": True,
                "package": source,
                "source_kind": source_kind,
                "skill": target_name,
                "source_path": str(skill_source_path),
                "path": str(target_path),
                "sync": sync_mode,
                "available": target_name in self.available_skills,
            }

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

    def _skill_install_source_kind(self, source: str) -> str:
        parsed = urllib.parse.urlparse(source)
        if self._is_git_repo_url(source):
            return "git"
        blob_info = self._github_blob_info(source)
        if blob_info is not None:
            return "git" if blob_info[3] and blob_info[3][-1] == "SKILL.md" else "url"
        if parsed.scheme in {"http", "https", "file"}:
            return "url"

        expanded = Path(source).expanduser()
        if expanded.exists():
            return "local"
        if source.startswith(("/", "./", "../", "~")) or re.match(r"^[A-Za-z]:[\\/]", source):
            return "local"
        lowered = source.lower()
        if lowered.endswith(".md") or self._is_archive_name(lowered):
            return "local"
        return "cli"

    def _materialize_skill_source(
        self,
        source: str,
        source_kind: str,
        temp_dir: Path,
    ) -> tuple[Path | None, str | None]:
        if source_kind == "git":
            blob_info = self._github_blob_info(source)
            if blob_info is not None and blob_info[3] and blob_info[3][-1] == "SKILL.md":
                blob_owner, blob_repo, blob_branch, blob_parts = blob_info
                source = self._make_github_tree_url(
                    blob_owner, blob_repo, blob_branch, blob_parts[:-1]
                )
            repo_info = self._github_repo_info(source)
            tree_branch = ""
            tree_subpath = ""
            clone_url = source
            if repo_info is not None:
                owner, repo, tree_branch, tree_subpath = repo_info
                if tree_branch or tree_subpath:
                    clone_url = f"https://github.com/{owner}/{repo}"

            if shutil.which("git"):
                path, err = self._clone_git_source(clone_url, temp_dir, branch=tree_branch)
                if err is not None or path is None:
                    return None, err
                if tree_subpath:
                    return self._enter_repo_subpath(path, tree_subpath)
                return path, None
            if repo_info is not None:
                return self._download_github_repo_source(source, temp_dir)
            return None, "git executable not found; use an archive URL instead"
        if source_kind == "url":
            parsed = urllib.parse.urlparse(source)
            if parsed.scheme not in {"http", "https"}:
                # file://, ftp:// и любые другие схемы — потенциальный LFI/SSRF
                # вектор: модель в prompt-injection-сценарии могла бы подсунуть
                # file:///etc/passwd. Локальные источники доступны через
                # source_kind="path" из CLI и от админа явно.
                return None, f"URL scheme '{parsed.scheme}' is not allowed; use http(s)://"
            blob_info = self._github_blob_info(source)
            if blob_info is not None:
                rewritten, blob_error = self._rewrite_github_blob_to_raw(blob_info)
                if blob_error is not None or rewritten is None:
                    return None, blob_error
                source = rewritten
            downloaded_path, download_error = self._download_url_to_path(source, temp_dir)
            if download_error or downloaded_path is None:
                return None, download_error
            return self._materialize_local_skill_source(downloaded_path, temp_dir)

        return self._materialize_local_skill_source(Path(source).expanduser(), temp_dir)

    def _materialize_local_skill_source(self, source_path: Path, temp_dir: Path) -> tuple[Path | None, str | None]:
        try:
            path = source_path.resolve()
        except OSError as exc:
            return None, f"Source path '{source_path}' is invalid: {exc}"
        if not path.exists():
            return None, f"Source path '{source_path}' does not exist"
        if path.is_dir():
            return path, None
        if self._is_archive_path(path):
            extract_dir = temp_dir / "extracted"
            try:
                self._extract_skill_archive(path, extract_dir)
            except (OSError, tarfile.TarError, zipfile.BadZipFile, ValueError) as exc:
                return None, f"Failed to extract archive '{path}': {exc}"
            return self._archive_content_root(extract_dir), None
        if path.suffix.lower() == MARKDOWN_SUFFIX:
            html_error = self._reject_html_markdown(path)
            if html_error is not None:
                return None, html_error
            if path.name == "SKILL.md":
                return path.parent, None
            skill_dir = temp_dir / self._archive_stem(path.name)
            skill_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, skill_dir / "SKILL.md")
            return skill_dir, None
        return None, "Source must be a skill directory, markdown file, or .zip/.tar* archive"

    def _reject_html_markdown(self, path: Path) -> str | None:
        try:
            with path.open("rb") as fh:
                head = fh.read(512)
        except OSError as exc:
            return f"Failed to inspect markdown source: {exc}"
        sniff = head.lstrip().lower()
        if sniff.startswith(b"<!doctype html") or sniff.startswith(b"<html"):
            return (
                "Downloaded file looks like an HTML page, not markdown. "
                "GitHub blob URLs render HTML; use the raw URL or a tree URL instead."
            )
        return None

    def _clone_git_source(
        self, source: str, temp_dir: Path, branch: str | None = None
    ) -> tuple[Path | None, str | None]:
        git_path = shutil.which("git")
        if not git_path:
            return None, "git executable not found; use an archive URL instead"
        clone_dir = temp_dir / "git-source"
        command = [git_path, "clone", "--depth", "1"]
        if branch:
            command += ["-b", branch]
        command += [source, str(clone_dir)]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.install_timeout,
                check=False,
            )
        except Exception as exc:
            return None, f"Failed to clone git source: {exc}"
        if result.returncode != 0:
            stderr = self._truncate(self._strip_ansi(result.stderr or ""))
            return None, f"git clone failed with code {result.returncode}: {stderr}"
        return clone_dir, None

    def _enter_repo_subpath(self, root: Path, subpath: str) -> tuple[Path | None, str | None]:
        try:
            root_resolved = root.resolve()
            nested = (root / subpath).resolve()
        except OSError as exc:
            return None, f"Subpath '{subpath}' is invalid: {exc}"
        if not self._is_relative_to(nested, root_resolved):
            return None, f"Subpath '{subpath}' escapes repository root"
        if not nested.is_dir():
            return None, f"Subpath '{subpath}' not found in repository"
        return nested, None

    def _download_github_repo_source(self, source: str, temp_dir: Path) -> tuple[Path | None, str | None]:
        repo_info = self._github_repo_info(source)
        if repo_info is None:
            return None, "Invalid GitHub repository URL"
        owner, repo, branch, subpath = repo_info
        branches: List[str] = []
        if branch:
            branches.append(branch)
        else:
            default_branch = self._github_default_branch(owner, repo)
            if default_branch:
                branches.append(default_branch)
            branches.extend(branch for branch in ("main", "master") if branch not in branches)

        last_error = ""
        for branch_name in branches:
            quoted_branch = urllib.parse.quote(branch_name, safe="/")
            archive_url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{quoted_branch}"
            archive_path, download_error = self._download_url_to_path(archive_url, temp_dir)
            if download_error or archive_path is None:
                last_error = download_error or "download failed"
                continue
            extracted, extract_error = self._materialize_local_skill_source(archive_path, temp_dir)
            if extract_error is not None or extracted is None:
                return None, extract_error
            if subpath:
                return self._enter_repo_subpath(extracted, subpath)
            return extracted, None
        return None, f"Failed to download GitHub repository archive: {last_error}"

    def _github_default_branch(self, owner: str, repo: str) -> str:
        api_url = f"https://api.github.com/repos/{owner}/{repo}"
        if self._validate_external_url(api_url) is not None:
            return ""
        request = urllib.request.Request(api_url, headers={"User-Agent": "chatgpt-telegram-bot-skills"})
        try:
            with self._safe_open(request, timeout=self.install_timeout) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except Exception:
            return ""
        if isinstance(payload, dict):
            return str(payload.get("default_branch") or "").strip()
        return ""

    def _resolve_safe_ip(self, host: str) -> Optional[str]:
        """Возвращает первый IP с is_global==True для host, иначе None."""
        return net_safety.resolve_public_ip(host)

    def _safe_open(self, url, timeout):
        # SSRF-защита (пин IP, ре-валидация редиректов, схема/приватные адреса) живёт
        # в net_safety.safe_urlopen — см. bot/net_safety.py.
        return net_safety.safe_urlopen(url, timeout=timeout, max_bytes=self.install_max_bytes)

    def _validate_external_url(self, url: str) -> Optional[str]:
        """Возвращает None если URL безопасен, иначе строку с причиной отказа."""
        return net_safety.validate_public_url(url)

    def _github_blob_info(
        self, source: str
    ) -> tuple[str, str, str, list[str]] | None:
        parsed = urllib.parse.urlparse(source)
        if parsed.scheme not in {"http", "https"}:
            return None
        if (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
            return None
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 5 or parts[2] != "blob":
            return None
        owner = parts[0]
        repo = parts[1].removesuffix(".git")
        branch = urllib.parse.unquote(parts[3])
        path_parts = [urllib.parse.unquote(part) for part in parts[4:]]
        if not owner or not repo or not branch or not path_parts:
            return None
        return owner, repo, branch, path_parts

    def _make_github_tree_url(
        self, owner: str, repo: str, branch: str, subpath_parts: list[str]
    ) -> str:
        quoted_branch = urllib.parse.quote(branch, safe="")
        base = f"https://github.com/{owner}/{repo}"
        if not subpath_parts:
            return f"{base}/tree/{quoted_branch}"
        quoted_subpath = "/".join(urllib.parse.quote(part, safe="") for part in subpath_parts)
        return f"{base}/tree/{quoted_branch}/{quoted_subpath}"

    def _rewrite_github_blob_to_raw(
        self, blob_info: tuple[str, str, str, list[str]]
    ) -> tuple[str | None, str | None]:
        owner, repo, branch, path_parts = blob_info
        filename = path_parts[-1].lower()
        if not (filename.endswith(MARKDOWN_SUFFIX) or self._is_archive_name(filename)):
            return None, (
                "GitHub blob URL must point to a SKILL.md, a markdown file, or a .zip/.tar* archive"
            )
        quoted_branch = urllib.parse.quote(branch, safe="")
        quoted_path = "/".join(urllib.parse.quote(part, safe="") for part in path_parts)
        raw_url = (
            f"https://raw.githubusercontent.com/{owner}/{repo}/{quoted_branch}/{quoted_path}"
        )
        return raw_url, None

    def _github_repo_info(self, source: str) -> tuple[str, str, str, str] | None:
        parsed = urllib.parse.urlparse(source)
        if (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
            return None
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            return None
        owner = parts[0]
        repo = parts[1].removesuffix(".git")
        branch = ""
        subpath = ""
        if len(parts) > 3 and parts[2] == "tree":
            tail = [urllib.parse.unquote(part) for part in parts[3:]]
            branch = tail[0]
            subpath = "/".join(tail[1:])
        if not owner or not repo:
            return None
        return owner, repo, branch, subpath

    def _download_url_to_path(self, url: str, temp_dir: Path) -> tuple[Path | None, str | None]:
        validation_error = self._validate_external_url(url)
        if validation_error is not None:
            return None, f"Refused to download skill source URL: {validation_error}"
        parsed = urllib.parse.urlparse(url)
        filename = Path(urllib.parse.unquote(parsed.path)).name or "skill-source"
        target_path = temp_dir / filename
        try:
            with self._safe_open(url, timeout=self.install_timeout) as response:
                with target_path.open("wb") as target:
                    shutil.copyfileobj(response, target)
        except Exception as exc:
            return None, f"Failed to download skill source URL: {exc}"
        return target_path, None

    def _find_skill_source_dir(
        self,
        source_path: Path,
        *,
        preferred_name: str,
    ) -> tuple[Path | None, str, str | None]:
        if (source_path / "SKILL.md").is_file():
            return source_path, source_path.name, None

        try:
            candidates = self._skill_source_candidates(source_path)
        except OSError as exc:
            return None, "", f"Failed to inspect skill source: {exc}"

        if preferred_name:
            exact = [candidate for candidate in candidates
                     if candidate.relative_to(source_path).as_posix() == preferred_name]
            if len(exact) == 1:
                return exact[0], exact[0].name, None
            basename = preferred_name.rsplit("/", 1)[-1]
            matches = [
                candidate
                for candidate in candidates
                if candidate.name == basename
            ]
            if len(matches) == 1:
                return matches[0], matches[0].name, None
        if len(candidates) == 1:
            return candidates[0], candidates[0].name, None
        if not candidates:
            return None, "", "No SKILL.md found in source"
        return None, "", "Source contains multiple skills; pass skill_name to select the target skill"

    def _install_all_skill_sources(
        self,
        source: str,
        source_kind: str,
        source_path: Path,
        *,
        user_id: int | None,
    ) -> Dict[str, Any]:
        skills_dir = self._ensure_paths()
        try:
            candidates = self._skill_source_candidates(source_path)
        except OSError as exc:
            return {
                "success": False,
                "package": source,
                "source_kind": source_kind,
                "error": f"Failed to inspect skill source: {exc}",
            }
        if not candidates and (source_path / "SKILL.md").is_file():
            candidates = [source_path]
        if not candidates:
            return {
                "success": False,
                "package": source,
                "source_kind": source_kind,
                "error": "No SKILL.md found in source",
            }

        installed: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        seen_targets: set[str] = set()
        for candidate in candidates:
            raw_target_name = self._target_name_for_source_candidate(source_path, candidate)
            target_name, name_error = self._normalize_skill_target_name(raw_target_name)
            if name_error or target_name in seen_targets:
                skipped.append({
                    "skill": raw_target_name,
                    "error": name_error or "duplicate target skill name",
                })
                continue
            seen_targets.add(target_name)
            target_path = (skills_dir / target_name).resolve()
            if target_path.exists():
                skipped.append({
                    "skill": target_name,
                    "error": f"Skill '{target_name}' already exists in SKILLS_DIR.",
                    "path": str(target_path),
                })
                continue
            sync_mode, sync_error = self._sync_installed_skill(candidate, target_path)
            if sync_error is not None:
                skipped.append({
                    "skill": target_name,
                    "error": sync_error,
                    "source_path": str(candidate),
                    "path": str(target_path),
                })
                continue
            self._audit(
                "install_skill",
                skill=target_name,
                source_kind=source_kind,
                package=source,
                user_id=user_id,
                source_path=str(candidate),
                path=str(target_path),
                install_all=True,
            )
            installed.append({
                "skill": target_name,
                "source_path": str(candidate),
                "path": str(target_path),
                "sync": sync_mode,
            })

        self._scan_cache = None
        self.available_skills = self._scan_skills()
        return {
            "success": bool(installed),
            "package": source,
            "source_kind": source_kind,
            "install_all": True,
            "installed": installed,
            "skipped": skipped,
            "count": len(installed),
        }

    def _skill_source_candidates(self, source_path: Path) -> List[Path]:
        candidates: List[Path] = []
        for md_file in sorted(source_path.rglob("SKILL.md")):
            skill_dir = md_file.parent
            try:
                relative = skill_dir.relative_to(source_path)
            except ValueError:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            candidates.append(skill_dir)
        return candidates

    def _list_skill_source_candidates(self, source_path: Path) -> List[Dict[str, str]]:
        try:
            candidates = self._skill_source_candidates(source_path)
        except OSError:
            return []
        return [
            {
                "skill_name": self._target_name_for_source_candidate(source_path, candidate),
                "path": candidate.relative_to(source_path).as_posix(),
            }
            for candidate in candidates
        ]

    def _target_name_for_source_candidate(self, source_path: Path, candidate: Path) -> str:
        if candidate == source_path:
            return source_path.name
        return candidate.relative_to(source_path).as_posix()

    def _archive_content_root(self, extract_dir: Path) -> Path:
        entries = [path for path in extract_dir.iterdir() if not path.name.startswith(".")]
        if len(entries) == 1 and entries[0].is_dir() and not (extract_dir / "SKILL.md").exists():
            return entries[0]
        return extract_dir

    def _extract_skill_archive(self, archive_path: Path, extract_dir: Path) -> None:
        extract_dir.mkdir(parents=True, exist_ok=True)
        if zipfile.is_zipfile(archive_path):
            self._extract_zip_archive(archive_path, extract_dir)
            return
        if tarfile.is_tarfile(archive_path):
            self._extract_tar_archive(archive_path, extract_dir)
            return
        raise ValueError("unsupported archive format")

    def _extract_zip_archive(self, archive_path: Path, extract_dir: Path) -> None:
        extract_root = extract_dir.resolve()
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                target_path = (extract_dir / info.filename).resolve()
                if not self._is_relative_to(target_path, extract_root):
                    raise ValueError(f"archive entry escapes target directory: {info.filename}")
                mode = (info.external_attr >> 16) & 0o777777
                if stat.S_ISLNK(mode):
                    raise ValueError(f"archive symlink entries are not supported: {info.filename}")
                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if mode:
                    target_path.chmod(mode & 0o777)

    def _extract_tar_archive(self, archive_path: Path, extract_dir: Path) -> None:
        extract_root = extract_dir.resolve()
        with tarfile.open(archive_path) as archive:
            for member in archive.getmembers():
                target_path = (extract_dir / member.name).resolve()
                if not self._is_relative_to(target_path, extract_root):
                    raise ValueError(f"archive entry escapes target directory: {member.name}")
                if member.issym() or member.islnk():
                    raise ValueError(f"archive link entries are not supported: {member.name}")
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with source, target_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                target_path.chmod(member.mode & 0o777)

    def _is_archive_path(self, path: Path) -> bool:
        return self._is_archive_name(path.name) or zipfile.is_zipfile(path) or tarfile.is_tarfile(path)

    def _is_archive_name(self, name: str) -> bool:
        lowered = name.lower()
        return any(lowered.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)

    def _is_git_repo_url(self, source: str) -> bool:
        parsed = urllib.parse.urlparse(source)
        if parsed.scheme in {"git", "ssh"}:
            return True
        if source.startswith("git@") or source.endswith(".git"):
            return True
        if parsed.scheme not in {"http", "https"}:
            return False
        hostname = (parsed.hostname or "").lower()
        if hostname not in {"github.com", "www.github.com"}:
            return False
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            return False
        if len(parts) > 2 and parts[2] in {"archive", "blob", "raw", "releases"}:
            return False
        return True

    def _archive_stem(self, name: str) -> str:
        lowered = name.lower()
        for suffix in ARCHIVE_SUFFIXES:
            if lowered.endswith(suffix):
                return name[: -len(suffix)] or "skill"
        return Path(name).stem or "skill"

    def _sync_installed_skill(self, source_path: Path, target_path: Path) -> tuple[str, str | None]:
        try:
            if source_path.resolve() == target_path:
                return "already_in_skills_dir", None
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_path, target_path, symlinks=True)
            return "copied_to_skills_dir", None
        except OSError as exc:
            return "", f"Failed to sync installed skill into SKILLS_DIR: {exc}"

    async def _run_skills_cli(self, args: List[str], *, timeout: int) -> Dict[str, Any]:
        npx_path = shutil.which("npx")
        if not npx_path:
            return {"success": False, "returncode": None, "stdout": "", "stderr": "npx executable not found"}

        self._ensure_paths()
        command = [npx_path, "-y", "skills", *args]
        env = os.environ.copy()
        env["NO_COLOR"] = "1"
        env["FORCE_COLOR"] = "0"
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(self.skills_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
        except Exception as exc:
            return {"success": False, "returncode": None, "stdout": "", "stderr": f"Failed to start skills CLI: {exc}"}

        assert process.stdout is not None
        assert process.stderr is not None
        byte_limit = self.output_max_chars * 4
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                asyncio.gather(
                    self._read_capped(process.stdout, byte_limit),
                    self._read_capped(process.stderr, byte_limit),
                ),
                timeout=timeout,
            )
            await process.wait()
        except asyncio.TimeoutError:
            self._kill_process_group(process)
            try:
                await asyncio.wait_for(process.wait(), 5.0)
            except Exception:
                pass
            return {
                "success": False,
                "returncode": None,
                "stdout": "",
                "stderr": f"skills CLI timed out after {timeout}s",
            }

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        return {
            "success": process.returncode == 0,
            "returncode": process.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    def _parse_installable_skill_results(self, stdout: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        lines = [line.strip() for line in stdout.splitlines()]
        for index, line in enumerate(lines):
            match = re.match(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+)(?:\s+(.*))?$", line)
            if not match:
                continue
            package = match.group(1)
            url = ""
            for next_line in lines[index + 1:index + 4]:
                if "http://" in next_line or "https://" in next_line:
                    url = next_line.lstrip("└- ").strip()
                    break
            results.append({
                "package": package,
                "skill_name": self._infer_skill_name_from_package(package),
                "summary": (match.group(2) or "").strip(),
                "url": url,
            })
        return results

    async def _find_cli_installed_skill_path(self, skill_name: str) -> tuple[Path | None, Dict[str, Any]]:
        list_result = await self._run_skills_cli(["ls", "-g", "--json"], timeout=self.install_timeout)
        stdout = self._strip_ansi(list_result.get("stdout", ""))
        if list_result.get("success"):
            try:
                entries = json.loads(stdout or "[]")
            except json.JSONDecodeError:
                entries = []
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict) or entry.get("name") != skill_name:
                        continue
                    path_text = entry.get("path")
                    if not path_text:
                        continue
                    path = Path(str(path_text)).expanduser().resolve()
                    if path.exists():
                        return path, {
                            "success": True,
                            "returncode": list_result.get("returncode"),
                        }

        for path in self._installed_skill_path_candidates(skill_name):
            if path.exists():
                return path, {
                    "success": bool(list_result.get("success")),
                    "returncode": list_result.get("returncode"),
                    "fallback": True,
                }

        return None, {
            "success": bool(list_result.get("success")),
            "returncode": list_result.get("returncode"),
            "stdout": self._truncate(stdout),
            "stderr": self._truncate(self._strip_ansi(list_result.get("stderr", ""))),
        }

    def _installed_skill_path_candidates(self, skill_name: str) -> List[Path]:
        candidates: List[Path] = []
        codex_home = os.getenv("CODEX_HOME")
        if codex_home:
            candidates.append(Path(codex_home).expanduser() / "skills" / skill_name)
        candidates.append(Path.home() / ".codex" / "skills" / skill_name)
        candidates.append(Path.home() / ".agents" / "skills" / skill_name)
        return [candidate.resolve() for candidate in candidates]

    def _infer_skill_name_from_package(self, package: str) -> str:
        if "@" not in package:
            return ""
        return package.rsplit("@", 1)[-1].strip()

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

    def _strip_ansi(self, value: str) -> str:
        return ANSI_ESCAPE_RE.sub("", value or "")

    def _skill_scripts_allowed(self, info: Dict[str, Any]) -> bool:
        if not self.allow_scripts:
            return False
        if not info.get("scripts"):
            return False
        return info.get("metadata", {}).get("allow_scripts") is not False

    def _script_tool_calls(self, skill_id: str) -> List[Dict[str, Any]]:
        info = self.available_skills.get(skill_id)
        if not info:
            return []
        return [
            {
                "tool_name": "skills.run_skill_script",
                "arguments": {
                    "skill_name": skill_id,
                    "script_name": script_name,
                },
            }
            for script_name in info["scripts"]
        ]

    def _active_script_tool_calls(
        self,
        scope_state: Dict[str, Dict[str, Any]],
        disabled_skills: set[str] | None = None,
    ) -> List[Dict[str, Any]]:
        disabled_skills = disabled_skills or set()
        calls: List[Dict[str, Any]] = []
        for skill_id in sorted(scope_state):
            if skill_id in disabled_skills:
                continue
            calls.extend(self._script_tool_calls(skill_id))
        return calls

    def _log_available_skills(self) -> None:
        if not self.available_skills:
            logger.info("No skills found in %s", self.skills_dir)
            return
        skills_summary = ", ".join(
            f"{skill_id} ({info['name']})" if info["name"] != skill_id else skill_id
            for skill_id, info in self.available_skills.items()
        )
        logger.info("Available skills in %s (%s): %s", self.skills_dir, len(self.available_skills), skills_summary)

    def _bool_arg(self, value: Any, *, default: bool) -> bool:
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

    def _get_skill(self, skill_name: str) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        info = self.available_skills[skill_id]
        return {
            "success": True,
            "skill": {
                "id": skill_id,
                "name": info["name"],
                "description": info["description"],
                "metadata": info["metadata"],
                "body": info["body"],
                "path": info["path"],
                "scripts": info["scripts"],
                "agents": info.get("agents", []),
                "references": info.get("references", []),
                "resources": info.get("resources", []),
            },
        }

    def _get_skill_reference(self, skill_name: str, reference_path: str) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        info = self.available_skills[skill_id]
        normalized_reference_path = str(reference_path or "").strip().strip("`")
        listed_reference = self._listed_skill_file(
            info.get("references", []),
            normalized_reference_path,
            original_key="reference_path",
        )
        if listed_reference is None:
            return {
                "success": False,
                "error": f"Reference '{normalized_reference_path}' is not listed by skill '{skill_id}'",
            }
        skill_path = Path(info["path"]).resolve()
        lookup_path = str(listed_reference.get("path") or normalized_reference_path)
        path, relative_path, error = self._resolve_skill_reference_path(skill_path, lookup_path)
        if error or path is None or relative_path is None:
            return {"success": False, "error": error or f"Reference '{normalized_reference_path}' not found"}
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            return {"success": False, "error": f"Failed to read reference '{normalized_reference_path}': {exc}"}
        return {
            "success": True,
            "skill": skill_id,
            "reference_path": normalized_reference_path,
            "path": relative_path,
            "content": content,
        }

    def _get_skill_resource(self, skill_name: str, resource_path: str) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        info = self.available_skills[skill_id]
        normalized_resource_path = str(resource_path or "").strip().strip("`")
        listed_resource = self._listed_skill_file(
            info.get("resources", []),
            normalized_resource_path,
            original_key="resource_path",
        )
        if listed_resource is None:
            return {
                "success": False,
                "error": f"Resource '{normalized_resource_path}' is not listed by skill '{skill_id}'",
            }
        skill_path = Path(info["path"]).resolve()
        lookup_path = str(listed_resource.get("path") or normalized_resource_path)
        path, relative_path, error = self._resolve_skill_resource_path(skill_path, lookup_path)
        if error or path is None or relative_path is None:
            return {"success": False, "error": error or f"Resource '{normalized_resource_path}' not found"}

        encoding = self._resource_encoding(path)
        try:
            if encoding == "utf-8":
                content = path.read_text(encoding="utf-8", errors="replace")
            else:
                content = base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError as exc:
            return {"success": False, "error": f"Failed to read resource '{normalized_resource_path}': {exc}"}
        return {
            "success": True,
            "skill": skill_id,
            "resource_path": normalized_resource_path,
            "path": relative_path,
            "encoding": encoding,
            "content": content,
        }

    @staticmethod
    def _listed_skill_file(
        files: List[Dict[str, Any]],
        requested_path: str,
        *,
        original_key: str,
    ) -> Dict[str, Any] | None:
        for file_info in files:
            if requested_path in {
                str(file_info.get(original_key) or ""),
                str(file_info.get("path") or ""),
            }:
                return file_info
        return None

    def _activate_skill(self, skill_name: str, initial_context: Any = None, include_instructions: bool = True, **kwargs) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}

        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        now = int(time.time())
        with self._state_lock:
            scope_state = self.active_skills.setdefault(scope, {})
            scope_state[skill_id] = {
                "current_step": 0,
                "context": self._decode_context(initial_context),
                "activated_at": now,
                "updated_at": now,
            }
            self._save_state()

        info = self.available_skills[skill_id]
        self._audit("activate_skill", skill=skill_id, scope=scope, user_id=kwargs.get("user_id"))
        result: Dict[str, Any] = {
            "success": True,
            "skill": {
                "id": skill_id,
                "name": info["name"],
                "description": info["description"],
                "body": info["body"],
                "scripts": info["scripts"],
                "agents": info.get("agents", []),
                "references": info.get("references", []),
                "resources": info.get("resources", []),
                "script_tool_calls": self._script_tool_calls(skill_id),
            },
            "scope": scope,
        }
        if not include_instructions:
            del result["skill"]["body"]
        return result

    def _list_active_skills(self, disabled_skills: set[str] | None = None, **kwargs) -> Dict[str, Any]:
        disabled_skills = disabled_skills or set()
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        with self._state_lock:
            scope_state = self.active_skills.get(scope, {})
            entries = []
            for skill_id, state in scope_state.items():
                if skill_id in disabled_skills:
                    continue
                info = self.available_skills.get(skill_id, {})
                entries.append({
                    "id": skill_id,
                    "name": info.get("name", skill_id),
                    "current_step": state.get("current_step", 0),
                    "activated_at": state.get("activated_at"),
                    "updated_at": state.get("updated_at"),
                })
        return {
            "success": True,
            "scope": scope,
            "active_skills": entries,
            "count": len(entries),
        }

    def _get_skill_status(self, skill_name: str = "", disabled_skills: set[str] | None = None, **kwargs) -> Dict[str, Any]:
        disabled_skills = disabled_skills or set()
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        with self._state_lock:
            scope_state = self.active_skills.get(scope, {})
            if not skill_name:
                visible_scope_state = {
                    skill_id: state
                    for skill_id, state in scope_state.items()
                    if skill_id not in disabled_skills
                }
                return {
                    "success": True,
                    "scope": scope,
                    "active_skills": visible_scope_state,
                    "active_script_tool_calls": self._active_script_tool_calls(scope_state, disabled_skills),
                }

            skill_id = self._resolve_skill_id(skill_name)
            if not skill_id or skill_id not in scope_state:
                return {"success": False, "error": f"Skill '{skill_name}' is not active", "scope": scope}
            return {
                "success": True,
                "scope": scope,
                "skill": skill_id,
                "state": scope_state[skill_id],
                "script_tool_calls": self._script_tool_calls(skill_id),
            }

    async def _run_skill_agent(
        self,
        helper,
        skill_name: str,
        agent_name: str,
        *,
        context_ref: str = "",
        request_context=None,
        **kwargs,
    ) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}

        info = self.available_skills[skill_id]
        agent = self._resolve_skill_agent(info, agent_name)
        if not agent:
            return {
                "success": False,
                "error": f"Agent '{agent_name}' not found in skill '{skill_id}'",
                "available_agents": [item["id"] for item in info.get("agents", [])],
            }

        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        with self._state_lock:
            active_state = dict(self.active_skills.get(scope, {}).get(skill_id) or {})
            active_context = active_state.get("context") or {}
        if not active_state:
            return {
                "success": False,
                "error": (
                    f"Skill '{skill_name}' is not active in this scope. "
                    "Call skills.activate_skill first and store the task context there."
                ),
                "scope": scope,
            }
        selected_context = active_context
        if context_ref.strip():
            found, selected_context = self._select_context_ref(active_context, context_ref)
            if not found:
                return {
                    "success": False,
                    "error": f"context_ref '{context_ref}' was not found in active skill context",
                    "scope": scope,
                    "available_context_keys": sorted(active_context.keys()) if isinstance(active_context, dict) else [],
                }
        if selected_context in ({}, [], "", None):
            return {
                "success": False,
                "error": (
                    "run_skill_agent needs stored active skill context. "
                    "Call skills.update_skill_progress with the detailed brief first, "
                    "then call run_skill_agent with optional context_ref."
                ),
                "scope": scope,
            }

        plugin_manager = getattr(helper, "plugin_manager", None) if helper is not None else None
        agent_tools = None
        if plugin_manager is not None:
            resolver = getattr(helper, "resolve_allowed_plugins", None)
            is_function_allowed = getattr(plugin_manager, "is_function_allowed", None)
            if callable(resolver) and callable(is_function_allowed):
                chat_id = getattr(request_context, "chat_id", None) if request_context is not None else kwargs.get("chat_id")
                session_id = getattr(request_context, "session_id", None) if request_context is not None else None
                user_id = getattr(request_context, "user_id", None) if request_context is not None else kwargs.get("user_id")
                allowed_plugins = await resolver(chat_id, session_id, user_id) if chat_id is not None else ["All"]
                if not is_function_allowed("agent_tools.run_subagents", allowed_plugins):
                    return {
                        "success": False,
                        "error": "agent_tools.run_subagents is not available in the current chat mode or user settings.",
                    }
            try:
                agent_tools = plugin_manager.get_plugin("agent_tools")
            except Exception:
                agent_tools = None
        if agent_tools is None or not hasattr(agent_tools, "execute"):
            return {
                "success": False,
                "error": "agent_tools plugin is required for skills.run_skill_agent.",
            }

        subagent = self._skill_agent_subagent_spec(
            skill_id,
            info,
            agent,
            selected_context,
            context_ref.strip(),
            kwargs,
        )
        result = await agent_tools.execute(
            "run_subagents",
            helper,
            subagents=[subagent],
            max_rounds=kwargs.get("max_rounds"),
            request_context=request_context,
            chat_id=kwargs.get("chat_id"),
            user_id=kwargs.get("user_id"),
        )
        if not result.get("success"):
            return {
                "success": False,
                "skill": skill_id,
                "agent": agent["id"],
                "error": result.get("error") or "skill agent failed to start",
                "subagent_result": result,
            }
        subagents = result.get("subagents") or []
        return {
            "success": True,
            "skill": skill_id,
            "agent": agent["id"],
            "subagent": subagents[0] if subagents else None,
        }

    @staticmethod
    def _resolve_skill_agent(info: Dict[str, Any], agent_name: str) -> Dict[str, Any] | None:
        wanted = str(agent_name or "").strip().lower()
        if not wanted:
            return None
        for agent in info.get("agents", []):
            if wanted in {
                str(agent.get("id") or "").lower(),
                str(agent.get("display_name") or "").lower(),
            }:
                return agent
        return None

    def _skill_agent_subagent_spec(
        self,
        skill_id: str,
        info: Dict[str, Any],
        agent: Dict[str, Any],
        selected_context: Any,
        context_ref: str,
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        agent_id = str(agent.get("id") or "agent")
        display_name = str(agent.get("display_name") or agent_id)
        default_prompt = str(agent.get("default_prompt") or "").strip()
        short_description = str(agent.get("short_description") or "").strip()
        task_parts = [
            f"Use the skill `{skill_id}` as the governing instruction set.",
            f"Skill name: {info.get('name') or skill_id}",
        ]
        if short_description:
            task_parts.append(f"Skill agent purpose: {short_description}")
        if default_prompt:
            task_parts.append(f"Agent default prompt:\n{default_prompt}")
        task_parts.extend([
            "Parent task:\nComplete the delegated subtask described by the active skill context.",
            f"Skill instructions:\n{self._truncate(str(info.get('body') or ''))}",
        ])
        references = info.get("references") or []
        if references:
            task_parts.append(
                "Available skill references:\n"
                + "\n".join(
                    f"- {reference.get('reference_path')}"
                    for reference in references
                    if reference.get("reference_path")
                )
            )
        resources = info.get("resources") or []
        if resources:
            task_parts.append(
                "Available skill resources:\n"
                + "\n".join(
                    f"- {resource.get('resource_path')}"
                    for resource in resources
                    if resource.get("resource_path")
                )
            )

        context_parts = [
            f"Skill path: {info.get('path')}",
            f"Agent definition: {agent.get('file')}",
        ]
        if context_ref:
            context_parts.append(f"Active skill context ref: {context_ref}")
        context_parts.append(
            "Active skill context:\n"
            + self._truncate(json.dumps(selected_context, ensure_ascii=False, indent=2, default=str))
        )

        subagent: Dict[str, Any] = {
            "id": self._safe_subagent_id(f"{skill_id}_{agent_id}"),
            "role": display_name,
            "task": "\n\n".join(task_parts),
            "context": "\n\n".join(context_parts),
        }
        for optional in ("max_rounds", "model", "temperature"):
            if kwargs.get(optional) is not None:
                subagent[optional] = kwargs[optional]
        return subagent

    @staticmethod
    def _select_context_ref(context: Any, context_ref: str) -> tuple[bool, Any]:
        current = context
        for part in [item for item in str(context_ref or "").split(".") if item]:
            if isinstance(current, dict) and part in current:
                current = current[part]
                continue
            if isinstance(current, list) and part.isdigit():
                index = int(part)
                if 0 <= index < len(current):
                    current = current[index]
                    continue
            return False, None
        return True, current

    @staticmethod
    def _safe_subagent_id(value: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
        normalized = normalized.strip("._-")
        return (normalized or "skill_agent")[:80]

    def _update_skill_progress(
        self,
        skill_name: str,
        step: int,
        context_update: Any = None,
        **kwargs,
    ) -> Dict[str, Any]:
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        with self._state_lock:
            if skill_id not in self.active_skills.get(scope, {}):
                return {"success": False, "error": f"Skill '{skill_name}' is not active", "scope": scope}

            state = self.active_skills[scope][skill_id]
            prev_context = dict(state.get("context") or {})
            state["current_step"] = step
            update = self._decode_context(context_update)
            if isinstance(update, dict):
                state.setdefault("context", {}).update(update)
            else:
                state.setdefault("context", {})["last_update"] = str(update)
            state["updated_at"] = int(time.time())
            self._save_state()

            response: Dict[str, Any] = {
                "success": True,
                "scope": scope,
                "skill": skill_id,
                "state": state,
            }
            warning = self._planning_warning(step, prev_context, update)
            if warning:
                response["warning"] = warning
            return response

    @staticmethod
    def _planning_warning(
        step: int,
        prev_context: Dict[str, Any],
        new_update: Any,
    ) -> Optional[str]:
        if step < 1:
            return None
        update_has_planning = isinstance(new_update, dict) and "planning" in new_update
        if "planning" in prev_context or update_has_planning:
            return None
        return (
            "No planning artifact found in skill context. "
            "Best practice: call update_skill_progress(step=0, "
            "context_update={\"planning\": {...}}) BEFORE moving to drafting/execution steps, "
            "so the plan is observable to the user."
        )

    def _deactivate_skill(self, skill_name: str, **kwargs) -> Dict[str, Any]:
        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        with self._state_lock:
            scope_state = self.active_skills.get(scope, {})
            removed = scope_state.pop(skill_id, None)
            if removed is None:
                return {"success": False, "error": f"Skill '{skill_name}' is not active", "scope": scope}
            if not scope_state:
                self.active_skills.pop(scope, None)
            self._save_state()
        self._audit("deactivate_skill", skill=skill_id, scope=scope, user_id=kwargs.get("user_id"))
        return {"success": True, "scope": scope, "skill": skill_id, "deactivated": True}

    async def _run_skill_script(
        self,
        skill_name: str,
        script_name: str,
        args_json: Any = None,
        **kwargs,
    ) -> Dict[str, Any]:
        user_id = kwargs.get("user_id")
        if not self.allow_scripts:
            return {
                "success": False,
                "error": "Skill scripts are disabled. Set SKILLS_ALLOW_SCRIPTS=true to enable them.",
            }
        if not self._is_script_admin(user_id):
            return {
                "success": False,
                "error": "Skill script execution is restricted by SKILLS_SCRIPT_ADMIN_USER_IDS.",
            }

        scope = compute_session_scope_key(kwargs.get("chat_id"), kwargs.get("user_id"), kwargs.get("session_id"))
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}
        with self._state_lock:
            if skill_id not in self.active_skills.get(scope, {}):
                return {"success": False, "error": f"Skill '{skill_name}' is not active", "scope": scope}

        info = self.available_skills[skill_id]
        if info.get("metadata", {}).get("allow_scripts") is False:
            return {"success": False, "error": f"Skill '{skill_name}' does not allow scripts"}
        if script_name not in info["scripts"]:
            return {"success": False, "error": f"Script '{script_name}' not found in skill '{skill_id}'"}

        skill_path = Path(info["path"]).resolve()
        scripts_dir = (skill_path / "scripts").resolve()
        script_path = (scripts_dir / script_name).resolve()
        if not self._is_relative_to(script_path, scripts_dir):
            return {"success": False, "error": "Invalid script path"}
        try:
            mode = script_path.lstat().st_mode
        except OSError as exc:
            return {"success": False, "error": f"Cannot stat script '{script_name}': {exc}"}
        if not stat.S_ISREG(mode):
            return {"success": False, "error": f"Script '{script_name}' is not a regular file"}

        try:
            argv = self._parse_script_args(args_json)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        command, runtime, runtime_error = self._script_command(script_path)
        if runtime_error:
            return {
                "success": False,
                "error": runtime_error,
                "skill": skill_id,
                "script": script_name,
            }
        assert command is not None

        started = time.monotonic()
        logger.info(
            "Running skill script skill=%s script=%s runtime=%s user_id=%s scope=%s",
            skill_id,
            script_name,
            runtime,
            user_id,
            scope,
        )
        workdir = self._ensure_skill_workdir(skill_id, scope)
        chat_id = kwargs.get("chat_id")
        interim_task = self._spawn_interim_notice(chat_id, skill_id, script_name)
        byte_limit = self.output_max_chars * 4
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                *argv,
                cwd=str(skill_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._script_env(skill_id=skill_id, scope=scope, workdir=workdir),
                start_new_session=True,
            )
            assert process.stdout is not None
            assert process.stderr is not None
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                asyncio.gather(
                    self._read_capped(process.stdout, byte_limit),
                    self._read_capped(process.stderr, byte_limit),
                ),
                timeout=self.script_timeout,
            )
            await process.wait()
        except asyncio.TimeoutError:
            self._kill_process_group(process)
            try:
                await asyncio.wait_for(process.wait(), 5.0)
            except Exception:
                pass
            self._audit(
                "run_skill_script",
                skill=skill_id,
                script=script_name,
                runtime=runtime,
                scope=scope,
                user_id=user_id,
                returncode=None,
                error="timeout",
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return {"success": False, "error": f"Script '{script_name}' timed out"}
        except Exception as exc:
            self._audit(
                "run_skill_script",
                skill=skill_id,
                script=script_name,
                runtime=runtime,
                scope=scope,
                user_id=user_id,
                error=str(exc),
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return {"success": False, "error": f"Failed to run script '{script_name}': {exc}"}
        finally:
            if interim_task is not None:
                interim_task.cancel()

        duration_ms = int((time.monotonic() - started) * 1000)
        stdout = self._truncate(stdout_bytes.decode("utf-8", errors="replace"))
        stderr = self._truncate(stderr_bytes.decode("utf-8", errors="replace"))
        logger.info(
            "Skill script finished skill=%s script=%s runtime=%s returncode=%s duration_ms=%s",
            skill_id,
            script_name,
            runtime,
            process.returncode,
            duration_ms,
        )
        self._audit(
            "run_skill_script",
            skill=skill_id,
            script=script_name,
            runtime=runtime,
            scope=scope,
            user_id=user_id,
            returncode=process.returncode,
            duration_ms=duration_ms,
        )
        return {
            "success": process.returncode == 0,
            "skill": skill_id,
            "script": script_name,
            "runtime": runtime,
            "returncode": process.returncode,
            "duration_ms": duration_ms,
            "stdout": stdout,
            "stderr": stderr,
            "workdir": str(workdir) if workdir else None,
        }

    def _record_skill_reflection(
        self,
        skill_name: str,
        proposal: str,
        *,
        failure_mode: Any = None,
        evidence: Any = None,
        **kwargs,
    ) -> Dict[str, Any]:
        skill_id = self._resolve_skill_id(skill_name)
        if not skill_id:
            return {"success": False, "error": f"Skill '{skill_name}' not found"}

        proposal_text = self._normalize_reflection_text(proposal)
        if not proposal_text:
            return {"success": False, "error": "Reflection proposal must be non-empty"}

        now = int(time.time())
        proposal_id = self._reflection_id(proposal_text)
        edit_result = {"applied": False, "already_present": False}
        with self._reflection_lock:
            skill_entries = self.skill_reflections.setdefault(skill_id, {})
            entry = skill_entries.setdefault(proposal_id, {
                "proposal": proposal_text,
                "count": 0,
                "created_at": now,
                "examples": [],
            })
            entry["proposal"] = proposal_text
            entry["count"] = int(entry.get("count", 0)) + 1
            entry["updated_at"] = now
            failure_text = self._normalize_reflection_text(failure_mode)
            if failure_text:
                entry["failure_mode"] = failure_text
            evidence_text = self._normalize_reflection_text(evidence)
            if evidence_text:
                examples = entry.setdefault("examples", [])
                examples.append({
                    "ts": now,
                    "scope": compute_scope_key(kwargs.get("chat_id"), kwargs.get("user_id")),
                    "evidence": evidence_text,
                })
                del examples[:-3]

            if entry["count"] > REFLECTION_REPEAT_THRESHOLD and not entry.get("applied_at"):
                edit_result = self._append_skill_reflection(skill_id, proposal_text)
                if edit_result.get("error"):
                    entry["last_apply_error"] = edit_result["error"]
                else:
                    entry["applied_at"] = now
                    entry["applied"] = bool(edit_result.get("applied"))
                    if edit_result.get("already_present"):
                        entry["already_present"] = True
                    entry.pop("last_apply_error", None)
            self._save_reflections()

        self._audit(
            "record_skill_reflection",
            skill=skill_id,
            proposal_id=proposal_id,
            count=entry["count"],
            applied=edit_result.get("applied"),
            user_id=kwargs.get("user_id"),
        )
        result = {
            "success": not bool(edit_result.get("error")),
            "skill": skill_id,
            "proposal_id": proposal_id,
            "count": entry["count"],
            "threshold": REFLECTION_REPEAT_THRESHOLD,
            "threshold_reached": entry["count"] > REFLECTION_REPEAT_THRESHOLD,
            "applied": bool(edit_result.get("applied")),
            "already_present": bool(edit_result.get("already_present")),
        }
        if edit_result.get("error"):
            result["error"] = edit_result["error"]
        return result

    def _append_skill_reflection(self, skill_id: str, proposal_text: str) -> Dict[str, Any]:
        info = self.available_skills.get(skill_id)
        if not info:
            return {"applied": False, "error": f"Skill '{skill_id}' not found"}
        md_path = Path(info["path"]) / "SKILL.md"
        try:
            content = md_path.read_text(encoding="utf-8")
        except OSError as exc:
            return {"applied": False, "error": f"Cannot read {md_path}: {exc}"}
        if proposal_text in content:
            return {"applied": False, "already_present": True}

        updated = content.rstrip()
        if "## Learned Clarifications" not in updated:
            updated += "\n\n## Learned Clarifications\n"
        elif not updated.endswith("\n"):
            updated += "\n"
        updated += f"- {proposal_text}\n"
        try:
            tmp_path = md_path.with_suffix(md_path.suffix + ".tmp")
            tmp_path.write_text(updated, encoding="utf-8")
            os.replace(tmp_path, md_path)
        except OSError as exc:
            return {"applied": False, "error": f"Cannot update {md_path}: {exc}"}

        self._scan_cache = None
        self.available_skills = self._scan_skills()
        return {"applied": True, "already_present": False}

    def cleanup_after_delivery(self, cleanup: Dict[str, Any]) -> bool:
        if not isinstance(cleanup, dict):
            return False
        scope = cleanup.get("scope")
        skill_id = cleanup.get("skill_id")
        if not scope or not skill_id:
            return False
        with self._state_lock:
            scope_state = self.active_skills.get(scope, {})
            removed = scope_state.pop(skill_id, None)
            if removed is None:
                return False
            if not scope_state:
                self.active_skills.pop(scope, None)
            self._save_state()
        logger.info(
            "Skill state cleaned up after delivery skill=%s scope=%s",
            skill_id,
            scope,
        )
        self._audit("cleanup_after_delivery", skill=skill_id, scope=scope)
        return True

    def _script_command(self, script_path: Path) -> tuple[List[str] | None, str | None, str | None]:
        suffix = script_path.suffix.lower()
        if suffix == ".py":
            return [sys.executable, str(script_path)], "python", None
        if suffix in {".js", ".mjs", ".cjs"}:
            node_path = shutil.which("node")
            if not node_path:
                return None, "node", "Runtime 'node' is not available for this skill script"
            return [node_path, str(script_path)], "node", None
        if suffix == ".sh":
            shell_path = shutil.which("bash") or shutil.which("sh")
            if not shell_path:
                return None, "shell", "Runtime 'bash' or 'sh' is not available for this skill script"
            return [shell_path, str(script_path)], "shell", None
        if os.access(script_path, os.X_OK):
            return [str(script_path)], "executable", None
        return (
            None,
            None,
            (
                f"Unsupported script runtime for '{script_path.name}'. "
                "Supported scripts: .py, .js/.mjs/.cjs, .sh, or executable files."
            ),
        )

    def _resolve_skill_id(self, skill_name: str) -> str | None:
        normalized = (skill_name or "").strip()
        if not normalized:
            return None
        if normalized in self.available_skills:
            return normalized
        lowered = normalized.lower()
        for skill_id, info in self.available_skills.items():
            if str(info.get("name", "")).lower() == lowered:
                return skill_id
        return None

    def _decode_context(self, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        text = str(value).strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
            return {"value": data}
        except json.JSONDecodeError:
            return {"task": text}

    def _parse_script_args(self, args_json: Any) -> List[str]:
        if args_json is None:
            return []
        text = str(args_json).strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return [text]
        if isinstance(data, list):
            return [self._arg_to_string(item) for item in data]
        if isinstance(data, dict):
            args: List[str] = []
            for key, value in data.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Script args object keys must be non-empty strings")
                args.append(f"--{key.replace('_', '-')}")
                if isinstance(value, bool):
                    args.append("true" if value else "false")
                else:
                    args.append(self._arg_to_string(value))
            return args
        return [self._arg_to_string(data)]

    def _arg_to_string(self, value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _normalize_reflection_text(self, value: Any) -> str:
        text = " ".join(str(value or "").split())
        return text[:REFLECTION_MAX_TEXT_CHARS]

    def _reflection_id(self, proposal_text: str) -> str:
        normalized = proposal_text.casefold()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def _load_reflections(self) -> None:
        if not self.reflections_file or not self.reflections_file.exists():
            self.skill_reflections = {}
            return
        with self._reflection_lock:
            try:
                data = json.loads(self.reflections_file.read_text(encoding="utf-8"))
            except Exception as exc:
                broken_path = self.reflections_file.with_suffix(self.reflections_file.suffix + ".broken")
                logger.error(
                    "Failed to load skill reflections from %s: %s. Quarantining to %s.",
                    self.reflections_file, exc, broken_path,
                )
                try:
                    os.replace(self.reflections_file, broken_path)
                except Exception:
                    logger.exception("Could not move corrupted skill reflections to %s", broken_path)
                self.skill_reflections = {}
                return
            self.skill_reflections = data if isinstance(data, dict) else {}

    def _save_reflections(self) -> None:
        if not self.reflections_file:
            return
        with self._reflection_lock:
            try:
                self.reflections_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.reflections_file.with_suffix(self.reflections_file.suffix + ".tmp")
                tmp_path.write_text(
                    json.dumps(self.skill_reflections, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp_path, self.reflections_file)
            except Exception as exc:
                logger.warning("Failed to save skill reflections: %s", exc)

    async def on_session_before_delete(self, payload) -> None:
        if not getattr(payload, "is_deletion", True):
            return
        chat_id = getattr(payload, "chat_id", None)
        scope = compute_session_scope_key(chat_id if chat_id is not None else payload.user_id, None, payload.session_id)
        with self._state_lock:
            if self.active_skills.pop(scope, None) is not None:
                self._save_state()

    def _load_state(self) -> None:
        if not self.state_file or not self.state_file.exists():
            self.active_skills = {}
            return
        with self._state_lock:
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception as exc:
                broken_path = self.state_file.with_suffix(self.state_file.suffix + ".broken")
                logger.error(
                    "Failed to load skills state from %s: %s. Quarantining to %s and refusing to overwrite.",
                    self.state_file, exc, broken_path,
                )
                try:
                    os.replace(self.state_file, broken_path)
                except Exception:
                    logger.exception("Could not move corrupted skills state to %s", broken_path)
                self.active_skills = {}
                return
            self.active_skills = data if isinstance(data, dict) else {}

    def _save_state(self) -> None:
        if not self.state_file:
            return
        with self._state_lock:
            try:
                self.state_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
                tmp_path.write_text(
                    json.dumps(self.active_skills, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp_path, self.state_file)
            except Exception as exc:
                logger.warning("Failed to save skills state: %s", exc)

    def _ensure_paths(self) -> Path:
        if self.skills_dir is None:
            self.initialize(
                openai=getattr(self, "openai", None),
                bot=getattr(self, "bot", None),
                storage_root=getattr(self, "storage_root", None),
            )
        assert self.skills_dir is not None
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        return self.skills_dir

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

    def _script_env(
        self,
        skill_id: str | None = None,
        scope: str | None = None,
        workdir: Path | None = None,
    ) -> Dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if workdir is not None:
            env["SKILL_WORKDIR"] = str(workdir)
        if skill_id:
            env["SKILL_ID"] = skill_id
        if scope:
            env["SKILL_SCOPE"] = scope
        return env

    def _ensure_skill_workdir(self, skill_id: str, scope: str) -> Path | None:
        if self.workdir_root is None:
            return None
        safe_scope = scope.replace(":", "_").replace("/", "_") or "global"
        workdir = (self.workdir_root / skill_id / safe_scope).resolve()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Failed to create skill workdir %s: %s", workdir, exc)
            return None
        return workdir

    def _spawn_interim_notice(
        self,
        chat_id: Any,
        skill_id: str,
        script_name: str,
    ) -> "asyncio.Task | None":
        bot = getattr(self, "bot", None) or getattr(getattr(self, "openai", None), "bot", None)
        if bot is None or chat_id is None or self.interim_after_seconds <= 0:
            return None
        try:
            chat_id_int = int(chat_id)
        except (TypeError, ValueError):
            return None
        first_delay = self.interim_after_seconds
        repeat_delay = max(first_delay, 60)
        typing_refresh_seconds = 4

        async def _watchdog():
            try:
                # Refresh the typing indicator every ~4s (Telegram clears it after 5s)
                # while the skill script runs. After the configured first delay, post
                # a textual interim notice and continue refreshing typing. Repeat the
                # textual notice every repeat_delay seconds for very long runs.
                elapsed = 0
                first_notice_sent = False
                last_notice_at = 0
                while True:
                    try:
                        await bot.send_chat_action(chat_id=chat_id_int, action="typing")
                    except Exception:
                        logger.debug("Failed to refresh typing indicator", exc_info=True)
                    await asyncio.sleep(typing_refresh_seconds)
                    elapsed += typing_refresh_seconds
                    if not first_notice_sent and elapsed >= first_delay:
                        try:
                            await bot.send_message(
                                chat_id=chat_id_int,
                                text=(
                                    f"⏳ Скрипт «{script_name}» скила «{skill_id}» всё ещё выполняется. "
                                    "Дождитесь завершения, не отправляя новых запросов."
                                ),
                            )
                        except Exception:
                            logger.debug("Failed to send interim skill script notice", exc_info=True)
                        first_notice_sent = True
                        last_notice_at = elapsed
                    elif first_notice_sent and elapsed - last_notice_at >= repeat_delay:
                        try:
                            await bot.send_message(
                                chat_id=chat_id_int,
                                text=(
                                    f"⏳ Скрипт «{script_name}» скила «{skill_id}» работает уже "
                                    f"{elapsed} с. Продолжаю ждать."
                                ),
                            )
                        except Exception:
                            logger.debug("Failed to send watchdog notice", exc_info=True)
                        last_notice_at = elapsed
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Skill script watchdog failed", exc_info=True)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        return loop.create_task(_watchdog())

    def _audit(self, action: str, **fields: Any) -> None:
        if self.audit_file is None:
            return
        record = {"ts": int(time.time()), "action": action}
        for key, value in fields.items():
            if value is None:
                continue
            record[key] = value
        try:
            with self._audit_lock:
                self.audit_file.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(record, ensure_ascii=False)
                with open(self.audit_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:
            logger.debug("Failed to append skills audit entry", exc_info=True)

    def _kill_process_group(self, process: asyncio.subprocess.Process) -> None:
        """Send SIGKILL to the entire process group; fall back to process.kill()."""
        try:
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                process.kill()
            except Exception:
                pass

    async def _read_capped(self, stream: asyncio.StreamReader, byte_limit: int) -> bytes:
        """Read up to byte_limit bytes from stream; drain (but discard) the rest."""
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                break
            if total < byte_limit:
                take = min(len(chunk), byte_limit - total)
                chunks.append(chunk[:take])
                total += take
            # Discard excess bytes to prevent subprocess blocking on full pipe
        return b"".join(chunks)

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
