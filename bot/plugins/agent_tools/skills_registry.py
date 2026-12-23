from __future__ import annotations

import base64
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import yaml


logger = logging.getLogger("bot.plugins.agent_tools")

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
RESOURCE_REFERENCE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])"
    r"((?:\.\./|[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"(?![A-Za-z0-9_./-])"
)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


class _SkillsRegistryMixin:
    # Предоставляют класс плагина и другие его части:
    _ensure_paths: Any
    _is_relative_to: Any
    _scan_cache: Any
    allow_scripts: Any
    script_admin_all: Any
    skills_dir: Any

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
                "tool_name": "agent_tools.run_skill_script",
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
        ) or self._unlisted_skill_reference(Path(info["path"]).resolve(), normalized_reference_path)
        if listed_reference is None:
            return {
                "success": False,
                "error": (
                    f"Reference '{normalized_reference_path}' is not listed by skill '{skill_id}'. "
                    + self._available_files_text(info.get("references", []))
                ),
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

    def _unlisted_skill_reference(self, skill_path: Path, reference_path: str) -> Dict[str, Any] | None:
        """Markdown-файл из папки этого же скилла, на который SKILL.md не ссылается по пути."""
        path, relative_path, error = self._resolve_skill_reference_path(skill_path, reference_path)
        if error or path is None or not self._is_relative_to(path, skill_path):
            return None
        return {"path": relative_path}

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
                "error": (
                    f"Resource '{normalized_resource_path}' is not listed by skill '{skill_id}'. "
                    + self._available_files_text(info.get("resources", []))
                ),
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
    def _available_files_text(files: List[Dict[str, Any]]) -> str:
        paths = [str(file_info.get("path")) for file_info in files[:30]]
        return f"Available: {', '.join(paths)}" if paths else "The skill lists no such files."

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
