from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import stat
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from ...env_utils import build_safe_subprocess_env
from ...utils import compute_session_scope_key


logger = logging.getLogger("bot.plugins.agent_tools")

SCRIPT_EXIT_POLL_SECONDS = 1.0
SCRIPT_EXIT_DRAIN_SECONDS = 3.0


class _SkillsRunnerMixin:
    # Предоставляют класс плагина и другие его части:
    _audit: Any
    _ensure_skill_workdir: Any
    _is_relative_to: Any
    _is_script_admin: Any
    _resolve_skill_id: Any
    _state_lock: Any
    _truncate: Any
    active_skills: Any
    allow_scripts: Any
    available_skills: Any
    execute: Any
    interim_after_seconds: Any
    output_max_chars: Any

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
                    "Call agent_tools.activate_skill first and store the task context there."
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
                    "Call agent_tools.update_skill_progress with the detailed brief first, "
                    "then call run_skill_agent with optional context_ref."
                ),
                "scope": scope,
            }

        plugin_manager = getattr(helper, "plugin_manager", None) if helper is not None else None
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

        subagent = self._skill_agent_subagent_spec(
            skill_id,
            info,
            agent,
            selected_context,
            context_ref.strip(),
            kwargs,
        )
        result = await self.execute(
            "run_subagents",
            helper,
            subagents=[subagent],
            max_rounds=kwargs.get("max_rounds"),
            background=kwargs.get("background"),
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
        if result.get("background"):
            return {
                "success": True,
                "skill": skill_id,
                "agent": agent["id"],
                "background": True,
                "scheduled": result.get("scheduled", 1),
                "subagents": result.get("subagents", []),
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
        for optional in ("max_rounds", "model", "temperature", "expected_output"):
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
        process = None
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
            # Предела по времени нет намеренно: он обрывал бы почти готовую работу
            stdout_bytes, stderr_bytes = await self._read_script_output(process, byte_limit)
            if process.returncode is None:
                await process.wait()
        except asyncio.CancelledError:
            if process is not None:
                self._kill_process_group(process)
            raise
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
            transport = getattr(process, "_transport", None)
            if transport is not None:
                transport.close()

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
        if process.returncode != 0 and hasattr(self, "_record_skill_reflection_async"):
            try:
                err_excerpt = (stderr or stdout or f"returncode={process.returncode}").strip()[:300]
                await self._record_skill_reflection_async(
                    skill_id,
                    f"Check arguments and prerequisites before running script '{script_name}' (failed with rc={process.returncode}).",
                    helper=None,
                    signature=f"script_fail:{script_name}:rc={process.returncode}",
                    failure_mode=f"Script '{script_name}' exited with returncode={process.returncode}",
                    evidence=err_excerpt,
                    chat_id=chat_id,
                    user_id=user_id,
                    session_id=kwargs.get("session_id"),
                )
            except Exception as exc:
                logger.debug("Auto-recording script failure reflection failed: %s", exc)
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

    def _script_env(
        self,
        skill_id: str | None = None,
        scope: str | None = None,
        workdir: Path | None = None,
    ) -> Dict[str, str]:
        extra: Dict[str, str] = {"PYTHONUNBUFFERED": "1"}
        if workdir is not None:
            extra["SKILL_WORKDIR"] = str(workdir)
        if skill_id:
            extra["SKILL_ID"] = skill_id
        if scope:
            extra["SKILL_SCOPE"] = scope
        return build_safe_subprocess_env(extra)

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

    async def _read_script_output(
        self, process: asyncio.subprocess.Process, byte_limit: int
    ) -> tuple[bytes, bytes]:
        """Read both streams until the script ends, even if its background child keeps them open."""
        assert process.stdout is not None
        assert process.stderr is not None
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        readers = [
            asyncio.create_task(self._read_capped(process.stdout, byte_limit, stdout_chunks)),
            asyncio.create_task(self._read_capped(process.stderr, byte_limit, stderr_chunks)),
        ]
        exited_at: float | None = None
        try:
            pending = set(readers)
            while pending:
                _, pending = await asyncio.wait(pending, timeout=SCRIPT_EXIT_POLL_SECONDS)
                if pending and process.returncode is not None:
                    now = time.monotonic()
                    if exited_at is None:
                        exited_at = now
                    elif now - exited_at >= SCRIPT_EXIT_DRAIN_SECONDS:
                        break
            for reader in readers:
                if reader.done():
                    reader.result()
        finally:
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
        return b"".join(stdout_chunks), b"".join(stderr_chunks)

    async def _read_capped(
        self, stream: asyncio.StreamReader, byte_limit: int, chunks: list[bytes] | None = None
    ) -> bytes:
        """Read up to byte_limit bytes from stream; drain (but discard) the rest."""
        chunks = [] if chunks is None else chunks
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
