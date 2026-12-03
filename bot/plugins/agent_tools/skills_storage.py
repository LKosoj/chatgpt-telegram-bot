from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...utils import compute_scope_key, compute_session_scope_key


logger = logging.getLogger("bot.plugins.agent_tools")

REFLECTION_REPEAT_THRESHOLD = 3
REFLECTION_MAX_TEXT_CHARS = 1200
SKILLS_WORKDIR_CLEANUP_INTERVAL_SECONDS = 3600.0
SCOPE_DIR_NAME_RE = re.compile(r"^(?:global(?:_session_.+)?|(?:chat|user)_-?\d+(?:_session_.+)?)$")


class _SkillsStorageMixin:
    async def _workdir_cleanup_tick(self, *, application=None) -> None:
        await asyncio.to_thread(self._cleanup_expired_workdirs)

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

    @staticmethod
    def _safe_scope_dir_name(scope: str) -> str:
        return scope.replace(":", "_").replace("/", "_") or "global"

    @staticmethod
    def _is_scope_dir_name(name: str) -> bool:
        return bool(SCOPE_DIR_NAME_RE.match(name))

    @staticmethod
    def _latest_tree_mtime(path: Path) -> float:
        latest = 0.0
        try:
            latest = path.lstat().st_mtime
        except OSError:
            return latest
        for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
            base = Path(dirpath)
            for entry in (*dirnames, *filenames):
                try:
                    mtime = (base / entry).lstat().st_mtime
                    if mtime > latest:
                        latest = mtime
                except OSError:
                    continue
        return latest

    def _prune_empty_workdir_parents(self, directory: Path, root: Path) -> None:
        try:
            root_resolved = root.resolve()
        except OSError:
            return
        current = directory
        while True:
            try:
                current_resolved = current.resolve()
            except OSError:
                break
            if current_resolved == root_resolved or not self._is_relative_to(current_resolved, root_resolved):
                break
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent

    def _cleanup_scope_workdirs(self, scope: str) -> int:
        root = self.workdir_root
        if root is None or not root.exists():
            return 0
        try:
            root_resolved = root.resolve()
        except OSError:
            return 0
        safe_scope = self._safe_scope_dir_name(scope)
        removed = 0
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
                        if not target.is_symlink() and self._is_relative_to(target.resolve(), root_resolved):
                            shutil.rmtree(target)
                            removed += 1
                            self._prune_empty_workdir_parents(current_dir, root)
                    except OSError as exc:
                        logger.warning("Failed to remove skill workdir %s: %s", target, exc)
                    continue
                if self._is_scope_dir_name(name):
                    continue
                kept.append(name)
            dirnames[:] = kept
        return removed

    def _cleanup_expired_workdirs(self, *, now: float | None = None) -> int:
        root = self.workdir_root
        if root is None or not root.exists():
            return 0
        try:
            root_resolved = root.resolve()
        except OSError:
            return 0
        with self._state_lock:
            active_scope_dirs = {
                self._safe_scope_dir_name(scope)
                for scope, skills in self.active_skills.items()
                if skills
            }
        cutoff = (now if now is not None else time.time()) - self.workdir_ttl_days * 86400
        removed = 0
        for dirpath, dirnames, _ in os.walk(root, topdown=True, followlinks=False):
            current_dir = Path(dirpath)
            rel = current_dir.relative_to(root)
            depth = 0 if rel == Path(".") else len(rel.parts)
            if depth < 1:
                continue
            kept: List[str] = []
            for name in dirnames:
                if not self._is_scope_dir_name(name):
                    kept.append(name)
                    continue
                if name in active_scope_dirs:
                    continue
                target = current_dir / name
                try:
                    if target.is_symlink():
                        continue
                    if not self._is_relative_to(target.resolve(), root_resolved):
                        continue
                    if self._latest_tree_mtime(target) < cutoff:
                        shutil.rmtree(target)
                        removed += 1
                        self._prune_empty_workdir_parents(current_dir, root)
                except OSError as exc:
                    logger.warning("Failed to remove expired skill workdir %s: %s", target, exc)
            dirnames[:] = kept
        return removed

    def _ensure_skill_workdir(self, skill_id: str, scope: str) -> Path | None:
        if self.workdir_root is None:
            return None
        safe_scope = self._safe_scope_dir_name(scope)
        workdir = (self.workdir_root / skill_id / safe_scope).resolve()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Failed to create skill workdir %s: %s", workdir, exc)
            return None
        return workdir

    def _rotate_audit_if_needed(self, next_entry_bytes: int) -> None:
        if self.audit_file is None:
            return
        try:
            if not self.audit_file.exists():
                return
            size = self.audit_file.stat().st_size
            if size <= 0 or size + next_entry_bytes <= self.audit_max_bytes:
                return
            if self.audit_backup_count <= 0:
                self.audit_file.unlink()
                return
            for i in range(self.audit_backup_count, 1, -1):
                src = Path(f"{self.audit_file}.{i - 1}")
                dst = Path(f"{self.audit_file}.{i}")
                if src.exists():
                    os.replace(src, dst)
            os.replace(self.audit_file, Path(f"{self.audit_file}.1"))
        except OSError as exc:
            logger.warning("Failed to rotate skills audit log %s: %s", self.audit_file, exc)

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
                self._rotate_audit_if_needed(len((line + "\n").encode("utf-8")))
                with open(self.audit_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:
            logger.debug("Failed to append skills audit entry", exc_info=True)
