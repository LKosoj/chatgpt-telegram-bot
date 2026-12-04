from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ... import net_safety
from ...env_utils import build_safe_subprocess_env
from .skills_registry import MARKDOWN_SUFFIX


SKILLS_CLI_TIMEOUT_SECONDS = 180
SKILLS_CLI_AGENT = "codex"
ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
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


class _SkillsInstallerMixin:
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
                env=build_safe_subprocess_env({"GIT_TERMINAL_PROMPT": "0"}),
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
        env = build_safe_subprocess_env({"NO_COLOR": "1", "FORCE_COLOR": "0"})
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
